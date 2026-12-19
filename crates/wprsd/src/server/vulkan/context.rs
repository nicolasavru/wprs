// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Headless `ash` Vulkan 1.2+ compute instance/device initialization for
//! hardware DRM render nodes (and Mesa Lavapipe with Khronos validation +
//! synchronization validation in tests).

use std::cell::Cell;
use std::collections::HashSet;
use std::ffi::CStr;
use std::ffi::CString;
use std::marker::PhantomData;
#[cfg(all(test, not(miri)))]
use std::os::raw::c_void;
#[cfg(all(test, not(miri)))]
use std::ptr::NonNull;
#[cfg(all(test, not(miri)))]
use std::sync::Arc;
#[cfg(all(test, not(miri)))]
use std::sync::Mutex;

use ash::vk;
use ash::vk::Handle as _;
use nix::libc;
use nix::sys::stat;
use static_assertions::assert_impl_all;
use static_assertions::assert_not_impl_any;
use wprs_protocol::prelude::*;

use crate::server::vulkan::abi::matches_drm_device;

/// PCI vendor ID for Intel GPUs (used to work around `drm/xe#4452` external
/// DMA-BUF compute-only queue regressions by selecting the universal
/// `GRAPHICS | COMPUTE` queue family).
pub(crate) const INTEL_VENDOR_ID: u32 = 0x8086;

const REQUIRED_HARDWARE_EXTENSIONS: &[&CStr] = &[
    ash::khr::external_memory_fd::NAME,
    ash::ext::external_memory_dma_buf::NAME,
    ash::ext::image_drm_format_modifier::NAME,
    ash::khr::external_semaphore_fd::NAME,
    ash::ext::physical_device_drm::NAME,
];

fn cstr_from_vk_name(raw: &[libc::c_char]) -> String {
    let nul_pos = raw.iter().position(|&c| c == 0).unwrap_or(raw.len());
    let bytes: Vec<u8> = raw[..nul_pos].iter().map(|&c| c.to_ne_bytes()[0]).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Selects the preferred compute queue family from `families` for `vendor_id`.
///
/// On Intel GPUs (`vendor_id == 0x8086`), prefers the universal
/// `GRAPHICS | COMPUTE` queue family to avoid Intel Xe compute-only external
/// DMA-BUF regressions (`drm/xe#4452`), falling back to compute-only if no
/// graphics+compute family exists. On all other vendors, prefers a dedicated
/// async compute-only family (`COMPUTE && !GRAPHICS`), falling back to
/// `GRAPHICS | COMPUTE`.
pub(crate) fn select_compute_queue_family(
    families: &[vk::QueueFamilyProperties],
    vendor_id: u32,
) -> Option<u32> {
    let prefer_general_queue = vendor_id == INTEL_VENDOR_ID;
    let mut fallback = None;
    for (idx, family) in families.iter().enumerate() {
        if family.queue_count == 0 {
            continue;
        }
        if !family.queue_flags.contains(vk::QueueFlags::COMPUTE) {
            continue;
        }
        let has_graphics = family.queue_flags.contains(vk::QueueFlags::GRAPHICS);
        let is_preferred = if prefer_general_queue {
            has_graphics
        } else {
            !has_graphics
        };
        if is_preferred {
            return Some(idx as u32);
        }
        if fallback.is_none() {
            fallback = Some(idx as u32);
        }
    }
    fallback
}

/// Returns whether a hardware Vulkan driver should be skipped under the current
/// backend policy (`DriverId::MESA_VENUS` is skipped in automatic mode so
/// virtualized guests stay on the tested EGL/GLES path unless forced with
/// `--dmabuf=vulkan`).
#[inline]
pub(crate) const fn should_skip_driver(driver_id: vk::DriverId, allow_mesa_venus: bool) -> bool {
    !allow_mesa_venus && driver_id.as_raw() == vk::DriverId::MESA_VENUS.as_raw()
}

/// Returns whether `props` advertises `VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR`.
pub(crate) fn supports_high_global_priority(
    props: &vk::QueueFamilyGlobalPriorityPropertiesKHR<'_>,
) -> bool {
    let count = (props.priority_count as usize).min(props.priorities.len());
    props.priorities[..count].contains(&vk::QueueGlobalPriorityKHR::HIGH)
}

fn find_compute_queue_family(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    vendor_id: u32,
) -> Option<u32> {
    // SAFETY:
    // Operation: `instance.get_physical_device_queue_family_properties(physical_device)`.
    // Contract from Vulkan `vkGetPhysicalDeviceQueueFamilyProperties`:
    // `physical_device` must be a valid handle enumerated from `instance`.
    // Evidence: `physical_device` was enumerated from this live `instance`.
    let families = unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
    select_compute_queue_family(&families, vendor_id)
}

fn query_queue_family_supports_high_priority(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    queue_family: u32,
) -> bool {
    // SAFETY: `physical_device` is a valid Vulkan 1.2+ handle from `instance`.
    let count =
        unsafe { instance.get_physical_device_queue_family_properties2_len(physical_device) };
    let idx = queue_family as usize;
    if idx >= count {
        return false;
    }
    let mut prio_props = vec![vk::QueueFamilyGlobalPriorityPropertiesKHR::default(); count];
    let mut family_props2: Vec<vk::QueueFamilyProperties2<'_>> = prio_props
        .iter_mut()
        .map(|prio| vk::QueueFamilyProperties2::default().push_next(prio))
        .collect();
    // SAFETY: `physical_device` advertises `VK_KHR_global_priority` and
    // `family_props2.len() == count` matches the prior length query.
    unsafe {
        instance.get_physical_device_queue_family_properties2(physical_device, &mut family_props2);
    }
    supports_high_global_priority(&prio_props[idx])
}

fn enumerate_device_extensions(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> Result<HashSet<CString>> {
    // SAFETY:
    // Operation: `instance.enumerate_device_extension_properties(physical_device)`.
    // Contract: `physical_device` must be a valid handle from `instance`.
    // Evidence: `physical_device` was enumerated from this live `instance`.
    let exts = unsafe { instance.enumerate_device_extension_properties(physical_device) }
        .context(loc!(), "Failed to enumerate Vulkan device extensions.")?;
    let mut set = HashSet::with_capacity(exts.len());
    for ext in exts {
        if let Ok(name) = ext.extension_name_as_c_str() {
            set.insert(name.to_owned());
        }
    }
    Ok(set)
}

/// Heap-allocated `Arc<Mutex<Vec<String>>>` passed as `pUserData` to
/// `VK_EXT_debug_utils`, stored as a raw pointer rather than `Box` so moving
/// ownership from `InstanceGuard` to `VulkanComputeContext` never retags the
/// allocation while the Vulkan debug messenger holds `pUserData`.
#[cfg(all(test, not(miri)))]
struct ValidationCallbackBox(Option<NonNull<Arc<Mutex<Vec<String>>>>>);

// SAFETY: `Arc<Mutex<Vec<String>>>` is `Send + Sync`, and `ValidationCallbackBox`
// owns the unique heap allocation until `free()` runs after both the Vulkan
// debug messenger and `VkInstance` are destroyed.
#[cfg(all(test, not(miri)))]
unsafe impl Send for ValidationCallbackBox {}

#[cfg(all(test, not(miri)))]
impl ValidationCallbackBox {
    fn new(errors: Arc<Mutex<Vec<String>>>) -> Self {
        let ptr = Box::into_raw(Box::new(errors));
        Self(NonNull::new(ptr))
    }

    fn as_user_data(&self) -> *mut c_void {
        self.0
            .map_or(std::ptr::null_mut(), |p| p.as_ptr().cast::<c_void>())
    }

    fn free(&mut self) {
        if let Some(ptr) = self.0.take() {
            // SAFETY: `ptr` came from `Box::into_raw` in `Self::new`, and both
            // the Vulkan debug messenger and `VkInstance` have already been
            // destroyed so `vulkan_debug_utils_callback` cannot run again.
            unsafe {
                drop(Box::from_raw(ptr.as_ptr()));
            }
        }
    }
}

#[cfg(all(test, not(miri)))]
struct TestValidationState {
    debug_utils: Option<ash::ext::debug_utils::Instance>,
    debug_messenger: vk::DebugUtilsMessengerEXT,
    callback_data: ValidationCallbackBox,
    errors: Arc<Mutex<Vec<String>>>,
    validation_enabled: bool,
    sync_validation_enabled: bool,
}

#[cfg(all(test, not(miri)))]
impl TestValidationState {
    fn empty() -> Self {
        Self {
            debug_utils: None,
            debug_messenger: vk::DebugUtilsMessengerEXT::null(),
            callback_data: ValidationCallbackBox(None),
            errors: Arc::new(Mutex::new(Vec::new())),
            validation_enabled: false,
            sync_validation_enabled: false,
        }
    }

    fn destroy_messenger(&mut self) {
        if let Some(debug_utils) = self.debug_utils.take()
            && !self.debug_messenger.is_null()
        {
            // SAFETY: `debug_messenger` was created from `debug_utils` on this
            // live instance and has not been destroyed yet.
            unsafe {
                debug_utils.destroy_debug_utils_messenger(self.debug_messenger, None);
            }
            self.debug_messenger = vk::DebugUtilsMessengerEXT::null();
        }
    }

    fn free_callback_data(&mut self) {
        self.callback_data.free();
    }
}

/// Callback registered with `VK_EXT_debug_utils` in unit tests to capture
/// Khronos validation and synchronization-validation errors.
///
/// # Safety
/// Must only be invoked by the Vulkan loader / validation layer with either a
/// null `p_callback_data` or a valid pointer to a `VkDebugUtilsMessengerCallbackDataEXT`
/// whose non-null string fields are NUL-terminated, and with `p_user_data`
/// either null or pointing to a live `Arc<Mutex<Vec<String>>>` created by
/// `create_test_instance_with_validation`.
#[cfg(all(test, not(miri)))]
unsafe extern "system" fn vulkan_debug_utils_callback(
    message_severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    message_type: vk::DebugUtilsMessageTypeFlagsEXT,
    p_callback_data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    p_user_data: *mut c_void,
) -> vk::Bool32 {
    if p_callback_data.is_null() || p_user_data.is_null() {
        return vk::FALSE;
    }
    // SAFETY: `p_callback_data` is non-null and valid for reads per this
    // callback's `# Safety` contract.
    let data = unsafe { &*p_callback_data };
    let id_name = if data.p_message_id_name.is_null() {
        "<unnamed>"
    } else {
        // SAFETY: non-null NUL-terminated string from Vulkan validation layer.
        unsafe { CStr::from_ptr(data.p_message_id_name) }
            .to_str()
            .unwrap_or("<non-utf8>")
    };
    let message = if data.p_message.is_null() {
        "<empty>"
    } else {
        // SAFETY: non-null NUL-terminated string from Vulkan validation layer.
        unsafe { CStr::from_ptr(data.p_message) }
            .to_str()
            .unwrap_or("<non-utf8>")
    };

    let is_error = message_severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
        || id_name.contains("SYNC-HAZARD");
    if is_error {
        let formatted = format!(
            "[sev={:#x}/type={:#x}] {id_name}: {message}",
            message_severity.as_raw(),
            message_type.as_raw(),
        );
        // SAFETY: `p_user_data` is a live `*const Arc<Mutex<Vec<String>>>` kept
        // alive until after both the debug messenger and `VkInstance` destroy.
        let errors = unsafe { &*p_user_data.cast::<Arc<Mutex<Vec<String>>>>() };
        if let Ok(mut guard) = errors.lock() {
            guard.push(formatted);
        }
    }
    vk::FALSE
}

/// RAII guard that destroys an in-construction `VkInstance` (and any test
/// validation messenger) if physical-device selection or `create_device` fails.
struct InstanceGuard {
    instance: Option<ash::Instance>,
    #[cfg(all(test, not(miri)))]
    validation: TestValidationState,
}

impl InstanceGuard {
    fn new(
        instance: ash::Instance,
        #[cfg(all(test, not(miri)))] validation: TestValidationState,
    ) -> Self {
        Self {
            instance: Some(instance),
            #[cfg(all(test, not(miri)))]
            validation,
        }
    }

    fn instance(&self) -> &ash::Instance {
        self.instance
            .as_ref()
            .expect("InstanceGuard accessed after release")
    }

    #[cfg(not(all(test, not(miri))))]
    fn release(mut self) -> ash::Instance {
        self.instance.take().expect("InstanceGuard released twice")
    }

    #[cfg(all(test, not(miri)))]
    fn release(mut self) -> (ash::Instance, TestValidationState) {
        let instance = self.instance.take().expect("InstanceGuard released twice");
        let validation = std::mem::replace(&mut self.validation, TestValidationState::empty());
        (instance, validation)
    }
}

impl Drop for InstanceGuard {
    fn drop(&mut self) {
        #[cfg(all(test, not(miri)))]
        self.validation.destroy_messenger();
        if let Some(instance) = self.instance.take() {
            // SAFETY: no live `VkDevice` exists when `InstanceGuard` drops on
            // an error path (once `create_device` succeeds, ownership moves
            // immediately into `VulkanComputeContext`).
            unsafe {
                instance.destroy_instance(None);
            }
        }
        #[cfg(all(test, not(miri)))]
        self.validation.free_callback_data();
    }
}

fn check_loader_version(entry: &ash::Entry) -> Result<()> {
    // SAFETY:
    // Operation: `entry.try_enumerate_instance_version()`.
    // Contract: `entry` must hold a valid loaded Vulkan loader.
    // Evidence: `entry` was just loaded via `ash::Entry::load()`.
    let loader_version = unsafe { entry.try_enumerate_instance_version() }
        .context(loc!(), "Failed to query Vulkan instance version.")?
        .unwrap_or(vk::API_VERSION_1_0);
    if loader_version < vk::API_VERSION_1_2 {
        bail!(
            "Vulkan loader API version {}.{}.{} is below required 1.2.0.",
            vk::api_version_major(loader_version),
            vk::api_version_minor(loader_version),
            vk::api_version_patch(loader_version)
        );
    }
    Ok(())
}

fn create_headless_instance(entry: &ash::Entry) -> Result<InstanceGuard> {
    check_loader_version(entry)?;
    let app_info = vk::ApplicationInfo::default()
        .application_name(c"wprsd")
        .application_version(vk::make_api_version(0, 0, 1, 0))
        .engine_name(c"wprsd-vulkan")
        .engine_version(vk::make_api_version(0, 0, 1, 0))
        .api_version(vk::API_VERSION_1_2);
    let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);

    // SAFETY:
    // Operation: `entry.create_instance(&create_info, None)`.
    // Contract: `create_info` and its chained `app_info` must remain valid and
    // properly formatted for the duration of the call.
    // Evidence: `app_info` uses static `'static` C-string literals and borrows
    // remain valid across the synchronous `create_instance` call.
    // Postcondition: returns an owned `ash::Instance` handle guarded by
    // `InstanceGuard` until transferred into `VulkanComputeContext`.
    let instance = unsafe { entry.create_instance(&create_info, None) }
        .context(loc!(), "Failed to create headless Vulkan 1.2 instance.")?;
    Ok(InstanceGuard::new(
        instance,
        #[cfg(all(test, not(miri)))]
        TestValidationState::empty(),
    ))
}

#[cfg(all(test, not(miri)))]
fn create_test_instance_with_validation(entry: &ash::Entry) -> Result<InstanceGuard> {
    const VALIDATION_LAYER: &CStr = c"VK_LAYER_KHRONOS_validation";

    check_loader_version(entry)?;

    // SAFETY: `entry` is a valid loaded Vulkan loader.
    let available_layers = unsafe { entry.enumerate_instance_layer_properties() }
        .context(loc!(), "Failed to enumerate Vulkan instance layers.")?;
    let has_validation_layer = available_layers.iter().any(|layer| {
        layer
            .layer_name_as_c_str()
            .is_ok_and(|name| name == VALIDATION_LAYER)
    });

    let ci_mode = std::env::var_os("CI").is_some();
    if !has_validation_layer && ci_mode {
        bail!(
            "VK_LAYER_KHRONOS_validation is required in CI (install `vulkan-validationlayers` or set VK_ADD_LAYER_PATH)."
        );
    }

    let mut available_exts = HashSet::new();
    // SAFETY: `entry` is a valid loaded Vulkan loader.
    if let Ok(global_exts) = unsafe { entry.enumerate_instance_extension_properties(None) } {
        for ext in global_exts {
            if let Ok(name) = ext.extension_name_as_c_str() {
                available_exts.insert(name.to_owned());
            }
        }
    }
    if has_validation_layer {
        // SAFETY: `entry` is live and `VALIDATION_LAYER` is a valid static C string.
        if let Ok(layer_exts) =
            unsafe { entry.enumerate_instance_extension_properties(Some(VALIDATION_LAYER)) }
        {
            for ext in layer_exts {
                if let Ok(name) = ext.extension_name_as_c_str() {
                    available_exts.insert(name.to_owned());
                }
            }
        }
    }

    let enable_debug_utils =
        has_validation_layer && available_exts.contains(ash::ext::debug_utils::NAME);
    let enable_sync_val =
        has_validation_layer && available_exts.contains(ash::ext::validation_features::NAME);

    if ci_mode && (!enable_debug_utils || !enable_sync_val) {
        bail!(
            "CI requires VK_EXT_debug_utils ({enable_debug_utils}) and VK_EXT_validation_features ({enable_sync_val}) alongside VK_LAYER_KHRONOS_validation."
        );
    }

    let mut enabled_layers = Vec::new();
    let mut enabled_exts = Vec::new();
    if has_validation_layer {
        enabled_layers.push(VALIDATION_LAYER.as_ptr());
    }
    if enable_debug_utils {
        enabled_exts.push(ash::ext::debug_utils::NAME.as_ptr());
    }
    if enable_sync_val {
        enabled_exts.push(ash::ext::validation_features::NAME.as_ptr());
    }

    let errors = Arc::new(Mutex::new(Vec::new()));
    let mut callback_data = if enable_debug_utils {
        ValidationCallbackBox::new(Arc::clone(&errors))
    } else {
        ValidationCallbackBox(None)
    };

    let mut debug_ci = vk::DebugUtilsMessengerCreateInfoEXT::default()
        .message_severity(
            vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
        )
        .message_type(
            vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
        )
        .pfn_user_callback(Some(vulkan_debug_utils_callback))
        .user_data(callback_data.as_user_data());

    let sync_val_enables = [vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION];
    let mut val_features =
        vk::ValidationFeaturesEXT::default().enabled_validation_features(&sync_val_enables);

    let app_info = vk::ApplicationInfo::default()
        .application_name(c"wprsd-test")
        .application_version(vk::make_api_version(0, 0, 1, 0))
        .engine_name(c"wprsd-vulkan")
        .engine_version(vk::make_api_version(0, 0, 1, 0))
        .api_version(vk::API_VERSION_1_2);

    let mut create_info = vk::InstanceCreateInfo::default()
        .application_info(&app_info)
        .enabled_layer_names(&enabled_layers)
        .enabled_extension_names(&enabled_exts);
    if enable_debug_utils {
        create_info = create_info.push_next(&mut debug_ci);
    }
    if enable_sync_val {
        create_info = create_info.push_next(&mut val_features);
    }

    // SAFETY: `create_info` and all chained structs (`app_info`, `debug_ci`,
    // `val_features`) and `callback_data` remain live across `create_instance`.
    let instance = match unsafe { entry.create_instance(&create_info, None) } {
        Ok(inst) => inst,
        Err(err) => {
            callback_data.free();
            return Err(anyhow!(
                "Failed to create validated test Vulkan 1.2 instance: {err}"
            ));
        },
    };

    let mut validation = TestValidationState {
        debug_utils: None,
        debug_messenger: vk::DebugUtilsMessengerEXT::null(),
        callback_data,
        errors,
        validation_enabled: has_validation_layer,
        sync_validation_enabled: enable_sync_val,
    };

    if enable_debug_utils {
        let debug_utils = ash::ext::debug_utils::Instance::new(entry, &instance);
        // SAFETY: `instance` has `VK_EXT_debug_utils` enabled and
        // `callback_data` remains alive until after both the messenger and
        // `instance` are destroyed.
        match unsafe { debug_utils.create_debug_utils_messenger(&debug_ci, None) } {
            Ok(messenger) => {
                validation.debug_utils = Some(debug_utils);
                validation.debug_messenger = messenger;
            },
            Err(err) => {
                // SAFETY: destroys `instance` before freeing `callback_data`.
                unsafe { instance.destroy_instance(None) };
                validation.free_callback_data();
                return Err(anyhow!(
                    "Failed to register VK_EXT_debug_utils validation messenger: {err}"
                ));
            },
        }
    }

    Ok(InstanceGuard::new(instance, validation))
}

/// Headless Vulkan 1.2+ compute context owning loader, instance, logical
/// device, compute queue, reusable command buffer, fence, sampler, and
/// external-memory/semaphore function tables.
///
/// Drop-order invariant: all child pipelines, images, buffers, and descriptor
/// pools MUST be destroyed before this context is dropped.
///
/// Thread-safety invariant: `VulkanComputeContext` is `Send` (can move onto a
/// dedicated worker thread) but `!Sync` because `VkQueue` submission and
/// `VkCommandPool` recording require external synchronization.
pub(crate) struct VulkanComputeContext {
    pub(crate) instance: ash::Instance,
    pub(crate) physical_device: vk::PhysicalDevice,
    pub(crate) device: ash::Device,
    pub(crate) compute_queue: vk::Queue,
    pub(crate) compute_queue_family: u32,
    pub(crate) command_pool: vk::CommandPool,
    pub(crate) command_buffer: vk::CommandBuffer,
    pub(crate) fence: vk::Fence,
    pub(crate) src_sampler: vk::Sampler,
    pub(crate) acquire_wait_semaphore: vk::Semaphore,
    pub(crate) memory_properties: vk::PhysicalDeviceMemoryProperties,
    pub(crate) external_memory_fd: Option<ash::khr::external_memory_fd::Device>,
    pub(crate) external_semaphore_fd: Option<ash::khr::external_semaphore_fd::Device>,
    pub(crate) external_queue_family: u32,
    pub(crate) device_name: String,
    pub(crate) supports_dmabuf_import: bool,
    pub(crate) high_priority_queue: bool,
    #[cfg(all(test, not(miri)))]
    validation: TestValidationState,
    // Marks `VulkanComputeContext` as `!Sync` while preserving `Send` (`SB31`).
    _not_sync: PhantomData<Cell<()>>,
    // Declared LAST so `libvulkan.so.1` remains loaded until after `Drop::drop`
    // destroys `device`, any test debug messenger, and `instance`.
    _entry: ash::Entry,
}

assert_impl_all!(VulkanComputeContext: Send);
assert_not_impl_any!(VulkanComputeContext: Sync);

impl VulkanComputeContext {
    #[allow(clippy::too_many_arguments)]
    fn from_selected_device(
        entry: ash::Entry,
        instance_guard: InstanceGuard,
        physical_device: vk::PhysicalDevice,
        compute_queue_family: u32,
        enabled_extensions: &[&CStr],
        request_high_priority: bool,
        external_queue_family: u32,
        device_name: String,
        supports_dmabuf_import: bool,
    ) -> Result<Self> {
        let queue_priorities = [1.0f32];
        let ext_ptrs: Vec<*const libc::c_char> =
            enabled_extensions.iter().map(|c| c.as_ptr()).collect();

        let (device, high_priority_queue) = {
            let try_create =
                |use_high_priority: bool| -> std::result::Result<ash::Device, vk::Result> {
                    let mut global_prio = vk::DeviceQueueGlobalPriorityCreateInfoKHR::default()
                        .global_priority(vk::QueueGlobalPriorityKHR::HIGH);
                    let mut queue_info = vk::DeviceQueueCreateInfo::default()
                        .queue_family_index(compute_queue_family)
                        .queue_priorities(&queue_priorities);
                    if use_high_priority {
                        queue_info = queue_info.push_next(&mut global_prio);
                    }
                    let queue_infos = [queue_info];
                    let mut vulkan12_features =
                        vk::PhysicalDeviceVulkan12Features::default().timeline_semaphore(true);
                    let device_info = vk::DeviceCreateInfo::default()
                        .queue_create_infos(&queue_infos)
                        .enabled_extension_names(&ext_ptrs)
                        .push_next(&mut vulkan12_features);

                    // SAFETY:
                    // Operation: `instance.create_device(physical_device, &device_info, None)`.
                    // Contract: `physical_device` belongs to `instance`, every
                    // extension in `enabled_extensions` is supported, and all
                    // borrowed descriptors/`pNext` structs stay live across the call.
                    // Evidence: caller verified Vulkan 1.2, `timeline_semaphore`,
                    // `compute_queue_family`, every extension, and (when
                    // `use_high_priority` is true) `VK_KHR_global_priority` `HIGH`.
                    unsafe {
                        instance_guard
                            .instance()
                            .create_device(physical_device, &device_info, None)
                    }
                };

            if request_high_priority {
                match try_create(true) {
                    Ok(dev) => (dev, true),
                    Err(vk::Result::ERROR_NOT_PERMITTED_KHR) => {
                        debug!(
                            device = %device_name,
                            "VK_KHR_global_priority HIGH returned VK_ERROR_NOT_PERMITTED_KHR; retrying with default MEDIUM priority."
                        );
                        let dev = try_create(false).map_err(|err| {
                            anyhow!(
                                "Failed to create Vulkan compute logical device on {device_name}: {err}"
                            )
                        })?;
                        (dev, false)
                    },
                    Err(err) => {
                        return Err(anyhow!(
                            "Failed to create Vulkan compute logical device on {device_name}: {err}"
                        ));
                    },
                }
            } else {
                let dev = try_create(false).map_err(|err| {
                    anyhow!(
                        "Failed to create Vulkan compute logical device on {device_name}: {err}"
                    )
                })?;
                (dev, false)
            }
        };

        // Transfer instance ownership into `Self` immediately with null child
        // handles so `Drop` cleans up every initialized handle cleanly on any
        // subsequent error (`VK8`).
        #[cfg(all(test, not(miri)))]
        let (instance, validation) = instance_guard.release();
        #[cfg(not(all(test, not(miri))))]
        let instance = instance_guard.release();

        // SAFETY:
        // Operation: `device.get_device_queue(compute_queue_family, 0)`.
        // Contract: `compute_queue_family` must have been requested with count >= 1.
        // Evidence: `queue_infos` created 1 queue in `compute_queue_family`.
        let compute_queue = unsafe { device.get_device_queue(compute_queue_family, 0) };
        // SAFETY: `physical_device` belongs to `instance`.
        let memory_properties =
            unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let external_memory_fd = supports_dmabuf_import
            .then(|| ash::khr::external_memory_fd::Device::new(&instance, &device));
        let external_semaphore_fd = supports_dmabuf_import
            .then(|| ash::khr::external_semaphore_fd::Device::new(&instance, &device));

        let mut ctx = Self {
            instance,
            physical_device,
            device,
            compute_queue,
            compute_queue_family,
            command_pool: vk::CommandPool::null(),
            command_buffer: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            src_sampler: vk::Sampler::null(),
            acquire_wait_semaphore: vk::Semaphore::null(),
            memory_properties,
            external_memory_fd,
            external_semaphore_fd,
            external_queue_family,
            device_name,
            supports_dmabuf_import,
            high_priority_queue,
            #[cfg(all(test, not(miri)))]
            validation,
            _not_sync: PhantomData,
            _entry: entry,
        };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(compute_queue_family);
        // SAFETY: `ctx.device` is live and `compute_queue_family` is valid.
        ctx.command_pool = unsafe { ctx.device.create_command_pool(&pool_info, None) }
            .context(loc!(), "Failed to create Vulkan command pool.")?;

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(ctx.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `ctx.command_pool` belongs to `ctx.device` and is externally synchronized.
        ctx.command_buffer = unsafe { ctx.device.allocate_command_buffers(&alloc_info) }
            .context(loc!(), "Failed to allocate Vulkan command buffer.")?[0];

        let fence_info = vk::FenceCreateInfo::default();
        // SAFETY: `ctx.device` is live and `fence_info` is a valid default create info.
        ctx.fence = unsafe { ctx.device.create_fence(&fence_info, None) }
            .context(loc!(), "Failed to create Vulkan fence.")?;

        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::NEAREST)
            .min_filter(vk::Filter::NEAREST)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .unnormalized_coordinates(false);
        // SAFETY: `ctx.device` is live and `sampler_info` is valid.
        ctx.src_sampler = unsafe { ctx.device.create_sampler(&sampler_info, None) }
            .context(loc!(), "Failed to create Vulkan sampler.")?;

        let sem_info = vk::SemaphoreCreateInfo::default();
        // SAFETY: `ctx.device` is live and `sem_info` creates a binary semaphore.
        ctx.acquire_wait_semaphore = unsafe { ctx.device.create_semaphore(&sem_info, None) }
            .context(loc!(), "Failed to create Vulkan wait semaphore.")?;

        Ok(ctx)
    }

    /// Initializes a hardware Vulkan 1.2+ compute context matched to the Linux
    /// DRM render node `drm_dev_id` via `VK_EXT_physical_device_drm`.
    ///
    /// Rejects software/CPU devices, skips virtualized `MESA_VENUS` unless
    /// `allow_mesa_venus` is `true`, prefers universal `GRAPHICS | COMPUTE` on
    /// Intel (`0x8086`), optionally requests `VK_KHR_global_priority` `HIGH`,
    /// and requires external DMA-BUF memory, DRM format modifier, external
    /// semaphore fd, and Vulkan 1.2 timeline semaphore support.
    pub(crate) fn new_hardware(drm_dev_id: libc::dev_t, allow_mesa_venus: bool) -> Result<Self> {
        let target_major = stat::major(drm_dev_id) as i64;
        let target_minor = stat::minor(drm_dev_id) as i64;

        // SAFETY:
        // Operation: `ash::Entry::load()`.
        // Contract from `ash::Entry::load`: dynamically opens the system
        // Vulkan loader (`libvulkan.so.1`) via `libloading`; the host loader's
        // ELF init/fini routines must preserve Rust soundness.
        // Evidence: loads only the standard system Vulkan loader library and
        // returns an error cleanly if absent.
        let entry = unsafe { ash::Entry::load() }.context(
            loc!(),
            "Failed to load libvulkan.so.1 via ash::Entry::load.",
        )?;
        let instance_guard = create_headless_instance(&entry)?;

        // SAFETY: `instance_guard.instance()` is a valid live `VkInstance`.
        let physical_devices = unsafe { instance_guard.instance().enumerate_physical_devices() }
            .context(loc!(), "Failed to enumerate Vulkan physical devices.")?;

        let mut selected = None;
        for phys in physical_devices {
            let instance = instance_guard.instance();
            // SAFETY: `phys` was enumerated from `instance`.
            let base_props = unsafe { instance.get_physical_device_properties(phys) };
            if base_props.api_version < vk::API_VERSION_1_2 {
                continue;
            }
            if base_props.device_type == vk::PhysicalDeviceType::CPU {
                continue;
            }
            let Ok(avail_exts) = enumerate_device_extensions(instance, phys) else {
                continue;
            };
            if !REQUIRED_HARDWARE_EXTENSIONS
                .iter()
                .all(|req| avail_exts.contains(*req))
            {
                continue;
            }

            let mut drm_props = vk::PhysicalDeviceDrmPropertiesEXT::default();
            let mut driver_props = vk::PhysicalDeviceDriverProperties::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default()
                .push_next(&mut drm_props)
                .push_next(&mut driver_props);
            // SAFETY: `phys` is Vulkan 1.2+ (`PhysicalDeviceDriverProperties`
            // is core in 1.2) and advertises `VK_EXT_physical_device_drm`.
            unsafe { instance.get_physical_device_properties2(phys, &mut props2) };
            if !matches_drm_device(
                drm_props.has_render == vk::TRUE,
                drm_props.render_major,
                drm_props.render_minor,
                drm_props.has_primary == vk::TRUE,
                drm_props.primary_major,
                drm_props.primary_minor,
                target_major,
                target_minor,
            ) {
                continue;
            }

            let name = cstr_from_vk_name(&base_props.device_name);
            if should_skip_driver(driver_props.driver_id, allow_mesa_venus) {
                info!(
                    device = %name,
                    driver_id = driver_props.driver_id.as_raw(),
                    "Skipping virtualized Vulkan driver in auto mode (pass --dmabuf=vulkan to force)."
                );
                continue;
            }

            let mut vk12_feats = vk::PhysicalDeviceVulkan12Features::default();
            let mut feats2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut vk12_feats);
            // SAFETY: `phys` is Vulkan 1.2+.
            unsafe { instance.get_physical_device_features2(phys, &mut feats2) };
            if vk12_feats.timeline_semaphore != vk::TRUE {
                continue;
            }

            let Some(queue_family) =
                find_compute_queue_family(instance, phys, base_props.vendor_id)
            else {
                continue;
            };

            let has_queue_family_foreign = avail_exts.contains(vk::EXT_QUEUE_FAMILY_FOREIGN_NAME);
            let has_khr_global_priority = avail_exts.contains(ash::khr::global_priority::NAME);
            let request_high_priority = has_khr_global_priority
                && query_queue_family_supports_high_priority(instance, phys, queue_family);

            selected = Some((
                phys,
                queue_family,
                has_queue_family_foreign,
                has_khr_global_priority && request_high_priority,
                name,
            ));
            break;
        }

        let Some((
            phys,
            queue_family,
            has_queue_family_foreign,
            request_high_priority,
            device_name,
        )) = selected
        else {
            bail!(
                "No hardware Vulkan 1.2+ compute device with DMA-BUF/syncobj extensions matches DRM node {target_major}:{target_minor}."
            );
        };

        let mut enabled_exts = REQUIRED_HARDWARE_EXTENSIONS.to_vec();
        let external_queue_family = if has_queue_family_foreign {
            enabled_exts.push(vk::EXT_QUEUE_FAMILY_FOREIGN_NAME);
            vk::QUEUE_FAMILY_FOREIGN_EXT
        } else {
            vk::QUEUE_FAMILY_EXTERNAL
        };
        if request_high_priority {
            enabled_exts.push(ash::khr::global_priority::NAME);
        }

        Self::from_selected_device(
            entry,
            instance_guard,
            phys,
            queue_family,
            &enabled_exts,
            request_high_priority,
            external_queue_family,
            device_name,
            true,
        )
    }

    /// Initializes a Vulkan 1.2+ compute context explicitly selecting a CPU /
    /// software Vulkan implementation (Mesa Lavapipe) with Khronos validation
    /// layers + synchronization validation enabled for unit tests.
    #[cfg(all(test, not(miri)))]
    pub(crate) fn new_software_lavapipe() -> Result<Self> {
        // SAFETY:
        // Operation: `ash::Entry::load()`.
        // Contract: dynamically opens the standard system Vulkan loader
        // (`libvulkan.so.1`); init/fini routines preserve Rust soundness.
        let entry = unsafe { ash::Entry::load() }
            .context(loc!(), "Failed to load libvulkan.so.1 for Lavapipe test.")?;
        let instance_guard = create_test_instance_with_validation(&entry)?;

        // SAFETY: `instance_guard.instance()` is a valid live `VkInstance`.
        let physical_devices = unsafe { instance_guard.instance().enumerate_physical_devices() }
            .context(loc!(), "Failed to enumerate Vulkan physical devices.")?;

        let mut selected = None;
        for phys in physical_devices {
            let instance = instance_guard.instance();
            // SAFETY: `phys` was enumerated from `instance`.
            let base_props = unsafe { instance.get_physical_device_properties(phys) };
            if base_props.api_version < vk::API_VERSION_1_2 {
                continue;
            }
            if base_props.device_type != vk::PhysicalDeviceType::CPU {
                continue;
            }
            let mut vk12_feats = vk::PhysicalDeviceVulkan12Features::default();
            let mut feats2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut vk12_feats);
            // SAFETY: `phys` is Vulkan 1.2+.
            unsafe { instance.get_physical_device_features2(phys, &mut feats2) };
            if vk12_feats.timeline_semaphore != vk::TRUE {
                continue;
            }
            let Some(queue_family) =
                find_compute_queue_family(instance, phys, base_props.vendor_id)
            else {
                continue;
            };
            let name = cstr_from_vk_name(&base_props.device_name);
            selected = Some((phys, queue_family, name));
            break;
        }

        let Some((phys, queue_family, device_name)) = selected else {
            bail!("No Vulkan 1.2+ CPU/software device (e.g., Mesa Lavapipe) available.");
        };

        Self::from_selected_device(
            entry,
            instance_guard,
            phys,
            queue_family,
            &[],
            false,
            vk::QUEUE_FAMILY_IGNORED,
            device_name,
            false,
        )
    }

    /// Returns the slice of valid memory types advertised by the selected
    /// physical device.
    #[inline]
    pub(crate) fn memory_types(&self) -> &[vk::MemoryType] {
        let count = (self.memory_properties.memory_type_count as usize)
            .min(self.memory_properties.memory_types.len());
        &self.memory_properties.memory_types[..count]
    }

    #[cfg(all(test, not(miri)))]
    #[inline]
    pub(crate) fn validation_enabled(&self) -> bool {
        self.validation.validation_enabled
    }

    #[cfg(all(test, not(miri)))]
    #[inline]
    pub(crate) fn sync_validation_enabled(&self) -> bool {
        self.validation.sync_validation_enabled
    }

    #[cfg(all(test, not(miri)))]
    pub(crate) fn assert_no_validation_errors(&self) {
        let errors = self.validation.errors.lock().unwrap();
        assert!(
            errors.is_empty(),
            "Vulkan validation layer reported {} error(s):\n{}",
            errors.len(),
            errors.join("\n")
        );
    }
}

impl Drop for VulkanComputeContext {
    fn drop(&mut self) {
        // SAFETY:
        // Operation: `device_wait_idle`, null-guarded child handle destruction,
        // `destroy_device`, test debug messenger teardown, and `destroy_instance`.
        // Contract: all child resources created externally by `VulkanComputeEngine`
        // have already been destroyed before `VulkanComputeContext::drop` runs
        // (enforced by struct field order and `VulkanComputeEngine::drop`), and
        // `device_wait_idle` ensures no GPU work still references these handles.
        // Postcondition: every non-null Vulkan handle owned by `self` is
        // destroyed once in strict reverse creation order before `self._entry`
        // unloads.
        unsafe {
            let _ = self.device.device_wait_idle();
            if !self.acquire_wait_semaphore.is_null() {
                self.device
                    .destroy_semaphore(self.acquire_wait_semaphore, None);
            }
            if !self.src_sampler.is_null() {
                self.device.destroy_sampler(self.src_sampler, None);
            }
            if !self.fence.is_null() {
                self.device.destroy_fence(self.fence, None);
            }
            if !self.command_pool.is_null() {
                self.device.destroy_command_pool(self.command_pool, None);
            }
            self.device.destroy_device(None);
        }

        // Destroy the test validation messenger AFTER `destroy_device` so
        // leaked-handle VUIDs (`VUID-vkDestroyDevice-device-05137`) are caught.
        #[cfg(all(test, not(miri)))]
        self.validation.destroy_messenger();

        // SAFETY: `self.device` and any child debug messenger are destroyed.
        unsafe {
            self.instance.destroy_instance(None);
        }

        #[cfg(all(test, not(miri)))]
        {
            self.validation.free_callback_data();
            if !std::thread::panicking() {
                let errors = self.validation.errors.lock().unwrap();
                assert!(
                    errors.is_empty(),
                    "Vulkan validation layer reported {} error(s) including teardown:\n{}",
                    errors.len(),
                    errors.join("\n")
                );
            }
        }
    }
}
