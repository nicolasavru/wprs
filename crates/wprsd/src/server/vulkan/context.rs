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
//! hardware DRM render nodes (and Mesa Lavapipe in tests).

use std::collections::HashSet;
use std::ffi::CStr;
use std::ffi::CString;

use ash::vk;
use nix::libc;
use nix::sys::stat;
use wprs_proto::prelude::*;

use crate::server::vulkan::abi::matches_drm_device;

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

fn find_compute_queue_family(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> Option<u32> {
    // SAFETY:
    // Operation: `instance.get_physical_device_queue_family_properties(physical_device)`.
    // Contract from Vulkan `vkGetPhysicalDeviceQueueFamilyProperties`:
    // `physical_device` must be a valid handle enumerated from `instance`.
    // Evidence: `physical_device` was enumerated from this live `instance`.
    let families = unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
    let mut fallback = None;
    for (idx, family) in families.iter().enumerate() {
        if family.queue_count == 0 {
            continue;
        }
        if family.queue_flags.contains(vk::QueueFlags::COMPUTE) {
            if !family.queue_flags.contains(vk::QueueFlags::GRAPHICS) {
                return Some(idx as u32);
            }
            if fallback.is_none() {
                fallback = Some(idx as u32);
            }
        }
    }
    fallback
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
        // SAFETY:
        // Operation: `CStr::from_ptr(ext.extension_name.as_ptr())`.
        // Contract: pointer must be non-null and NUL-terminated within a single
        // live allocation.
        // Evidence: Vulkan guarantees `VkExtensionProperties::extensionName` is
        // a NUL-terminated UTF-8 string inside the fixed 256-byte struct array.
        let name = unsafe { CStr::from_ptr(ext.extension_name.as_ptr()) };
        set.insert(name.to_owned());
    }
    Ok(set)
}

fn create_headless_instance(entry: &ash::Entry) -> Result<ash::Instance> {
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
    // Postcondition: returns an owned `ash::Instance` handle destroyed in `Drop`.
    unsafe { entry.create_instance(&create_info, None) }
        .context(loc!(), "Failed to create headless Vulkan 1.2 instance.")
}

/// Headless Vulkan 1.2+ compute context owning loader, instance, logical
/// device, compute queue, reusable command buffer, fence, sampler, and
/// external-memory/semaphore function tables.
///
/// Drop-order invariant: all child pipelines, images, buffers, and descriptor
/// pools MUST be destroyed before this context is dropped.
pub(crate) struct VulkanComputeContext {
    // Safety invariant: `entry` must outlive `instance`, which must outlive
    // `device` and all device-owned handles (`command_pool`, `fence`,
    // `src_sampler`, `acquire_wait_semaphore`). All handles are explicitly
    // destroyed in reverse creation order inside `Drop`.
    _entry: ash::Entry,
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
}

impl VulkanComputeContext {
    #[allow(clippy::too_many_arguments)]
    fn from_selected_device(
        entry: ash::Entry,
        instance: ash::Instance,
        physical_device: vk::PhysicalDevice,
        compute_queue_family: u32,
        enabled_extensions: &[&CStr],
        external_queue_family: u32,
        device_name: String,
        supports_dmabuf_import: bool,
    ) -> Result<Self> {
        let queue_priorities = [1.0f32];
        let queue_infos = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(compute_queue_family)
            .queue_priorities(&queue_priorities)];
        let ext_ptrs: Vec<*const libc::c_char> =
            enabled_extensions.iter().map(|c| c.as_ptr()).collect();
        let mut vulkan12_features =
            vk::PhysicalDeviceVulkan12Features::default().timeline_semaphore(true);
        let device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_extension_names(&ext_ptrs)
            .push_next(&mut vulkan12_features);

        // SAFETY:
        // Operation: `instance.create_device(physical_device, &device_info, None)`.
        // Contract: `physical_device` must belong to `instance`, every enabled
        // extension must be supported by `physical_device`, and all borrowed
        // descriptors/pNext structs must stay live across the call.
        // Evidence: caller verified Vulkan 1.2, `timeline_semaphore`,
        // `compute_queue_family`, and every extension in `enabled_extensions`.
        let device = match unsafe { instance.create_device(physical_device, &device_info, None) } {
            Ok(dev) => dev,
            Err(err) => {
                // SAFETY: `instance` has no live child `VkDevice`s yet.
                unsafe { instance.destroy_instance(None) };
                return Err(anyhow!(
                    "Failed to create Vulkan compute logical device on {device_name}: {err}"
                ));
            },
        };

        // SAFETY:
        // Operation: `device.get_device_queue(compute_queue_family, 0)`.
        // Contract: `compute_queue_family` must have been requested with count >= 1.
        // Evidence: `queue_infos` created 1 queue in `compute_queue_family`.
        let compute_queue = unsafe { device.get_device_queue(compute_queue_family, 0) };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(compute_queue_family);
        // SAFETY: `device` is live and `compute_queue_family` is a valid queue family.
        let command_pool = match unsafe { device.create_command_pool(&pool_info, None) } {
            Ok(pool) => pool,
            Err(err) => {
                // SAFETY: no child handles exist on `device`.
                unsafe {
                    device.destroy_device(None);
                    instance.destroy_instance(None);
                }
                return Err(anyhow!("Failed to create Vulkan command pool: {err}"));
            },
        };

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `command_pool` was created from `device` and is externally synchronized.
        let command_buffer = match unsafe { device.allocate_command_buffers(&alloc_info) } {
            Ok(bufs) => bufs[0],
            Err(err) => {
                // SAFETY: destroys only initialized handles in reverse creation order.
                unsafe {
                    device.destroy_command_pool(command_pool, None);
                    device.destroy_device(None);
                    instance.destroy_instance(None);
                }
                return Err(anyhow!("Failed to allocate Vulkan command buffer: {err}"));
            },
        };

        let fence_info = vk::FenceCreateInfo::default();
        // SAFETY: `device` is live and `fence_info` is a valid default create info.
        let fence = match unsafe { device.create_fence(&fence_info, None) } {
            Ok(f) => f,
            Err(err) => {
                // SAFETY: destroys only initialized handles in reverse creation order.
                unsafe {
                    device.destroy_command_pool(command_pool, None);
                    device.destroy_device(None);
                    instance.destroy_instance(None);
                }
                return Err(anyhow!("Failed to create Vulkan fence: {err}"));
            },
        };

        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::NEAREST)
            .min_filter(vk::Filter::NEAREST)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .unnormalized_coordinates(false);
        // SAFETY: `device` is live and `sampler_info` is valid.
        let src_sampler = match unsafe { device.create_sampler(&sampler_info, None) } {
            Ok(s) => s,
            Err(err) => {
                // SAFETY: destroys only initialized handles in reverse creation order.
                unsafe {
                    device.destroy_fence(fence, None);
                    device.destroy_command_pool(command_pool, None);
                    device.destroy_device(None);
                    instance.destroy_instance(None);
                }
                return Err(anyhow!("Failed to create Vulkan sampler: {err}"));
            },
        };

        let sem_info = vk::SemaphoreCreateInfo::default();
        // SAFETY: `device` is live and `sem_info` creates a binary semaphore.
        let acquire_wait_semaphore = match unsafe { device.create_semaphore(&sem_info, None) } {
            Ok(s) => s,
            Err(err) => {
                // SAFETY: destroys only initialized handles in reverse creation order.
                unsafe {
                    device.destroy_sampler(src_sampler, None);
                    device.destroy_fence(fence, None);
                    device.destroy_command_pool(command_pool, None);
                    device.destroy_device(None);
                    instance.destroy_instance(None);
                }
                return Err(anyhow!("Failed to create Vulkan wait semaphore: {err}"));
            },
        };

        // SAFETY: `physical_device` belongs to `instance`.
        let memory_properties =
            unsafe { instance.get_physical_device_memory_properties(physical_device) };

        let external_memory_fd = supports_dmabuf_import
            .then(|| ash::khr::external_memory_fd::Device::new(&instance, &device));
        let external_semaphore_fd = supports_dmabuf_import
            .then(|| ash::khr::external_semaphore_fd::Device::new(&instance, &device));

        Ok(Self {
            _entry: entry,
            instance,
            physical_device,
            device,
            compute_queue,
            compute_queue_family,
            command_pool,
            command_buffer,
            fence,
            src_sampler,
            acquire_wait_semaphore,
            memory_properties,
            external_memory_fd,
            external_semaphore_fd,
            external_queue_family,
            device_name,
            supports_dmabuf_import,
        })
    }

    /// Initializes a hardware Vulkan 1.2+ compute context matched to the Linux
    /// DRM render node `drm_dev_id` via `VK_EXT_physical_device_drm`.
    ///
    /// Rejects software/CPU devices and requires external DMA-BUF memory,
    /// DRM format modifier, external semaphore fd, and Vulkan 1.2 timeline
    /// semaphore support.
    pub(crate) fn new_hardware(drm_dev_id: libc::dev_t) -> Result<Self> {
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
        let instance = create_headless_instance(&entry)?;

        // SAFETY: `instance` is a valid live `VkInstance`.
        let physical_devices = match unsafe { instance.enumerate_physical_devices() } {
            Ok(devs) => devs,
            Err(err) => {
                // SAFETY: no devices exist on `instance`.
                unsafe { instance.destroy_instance(None) };
                return Err(anyhow!(
                    "Failed to enumerate Vulkan physical devices: {err}"
                ));
            },
        };

        let mut selected = None;
        for phys in physical_devices {
            // SAFETY: `phys` was enumerated from `instance`.
            let base_props = unsafe { instance.get_physical_device_properties(phys) };
            if base_props.api_version < vk::API_VERSION_1_2 {
                continue;
            }
            if base_props.device_type == vk::PhysicalDeviceType::CPU {
                continue;
            }
            let Ok(avail_exts) = enumerate_device_extensions(&instance, phys) else {
                continue;
            };
            if !REQUIRED_HARDWARE_EXTENSIONS
                .iter()
                .all(|req| avail_exts.contains(*req))
            {
                continue;
            }

            let mut drm_props = vk::PhysicalDeviceDrmPropertiesEXT::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut drm_props);
            // SAFETY: `phys` is Vulkan 1.2+ and advertises `VK_EXT_physical_device_drm`.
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

            let mut vk12_feats = vk::PhysicalDeviceVulkan12Features::default();
            let mut feats2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut vk12_feats);
            // SAFETY: `phys` is Vulkan 1.2+.
            unsafe { instance.get_physical_device_features2(phys, &mut feats2) };
            if vk12_feats.timeline_semaphore != vk::TRUE {
                continue;
            }

            let Some(queue_family) = find_compute_queue_family(&instance, phys) else {
                continue;
            };

            let has_queue_family_foreign = avail_exts.contains(vk::EXT_QUEUE_FAMILY_FOREIGN_NAME);
            let name = cstr_from_vk_name(&base_props.device_name);
            selected = Some((phys, queue_family, has_queue_family_foreign, name));
            break;
        }

        let Some((phys, queue_family, has_queue_family_foreign, device_name)) = selected else {
            // SAFETY: no logical device was created on `instance`.
            unsafe { instance.destroy_instance(None) };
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

        Self::from_selected_device(
            entry,
            instance,
            phys,
            queue_family,
            &enabled_exts,
            external_queue_family,
            device_name,
            true,
        )
    }

    /// Initializes a Vulkan 1.2+ compute context explicitly selecting a CPU /
    /// software Vulkan implementation (Mesa Lavapipe) for unit tests.
    #[cfg(all(test, not(miri)))]
    pub(crate) fn new_software_lavapipe() -> Result<Self> {
        // SAFETY:
        // Operation: `ash::Entry::load()`.
        // Contract: dynamically opens the standard system Vulkan loader
        // (`libvulkan.so.1`); init/fini routines preserve Rust soundness.
        let entry = unsafe { ash::Entry::load() }
            .context(loc!(), "Failed to load libvulkan.so.1 for Lavapipe test.")?;
        let instance = create_headless_instance(&entry)?;

        // SAFETY: `instance` is a valid live `VkInstance`.
        let physical_devices = match unsafe { instance.enumerate_physical_devices() } {
            Ok(devs) => devs,
            Err(err) => {
                // SAFETY: no devices exist on `instance`.
                unsafe { instance.destroy_instance(None) };
                return Err(anyhow!(
                    "Failed to enumerate Vulkan physical devices: {err}"
                ));
            },
        };

        let mut selected = None;
        for phys in physical_devices {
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
            let Some(queue_family) = find_compute_queue_family(&instance, phys) else {
                continue;
            };
            let name = cstr_from_vk_name(&base_props.device_name);
            selected = Some((phys, queue_family, name));
            break;
        }

        let Some((phys, queue_family, device_name)) = selected else {
            // SAFETY: no logical device was created on `instance`.
            unsafe { instance.destroy_instance(None) };
            bail!("No Vulkan 1.2+ CPU/software device (e.g., Mesa Lavapipe) available.");
        };

        Self::from_selected_device(
            entry,
            instance,
            phys,
            queue_family,
            &[],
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
}

impl Drop for VulkanComputeContext {
    fn drop(&mut self) {
        // SAFETY:
        // Operation: `device_wait_idle`, handle destruction, `destroy_device`,
        // `destroy_instance`.
        // Contract: all child resources created externally by `VulkanComputeEngine`
        // have already been destroyed before `VulkanComputeContext::drop` runs
        // (enforced by struct field order and `VulkanComputeEngine::drop`), and
        // `device_wait_idle` ensures no GPU work still references these handles.
        // Postcondition: every Vulkan handle owned by `self` is destroyed once
        // in strict reverse creation order before `self.entry` unloads.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device
                .destroy_semaphore(self.acquire_wait_semaphore, None);
            self.device.destroy_sampler(self.src_sampler, None);
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
