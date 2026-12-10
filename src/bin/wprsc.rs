// Copyright 2024 Google LLC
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

use std::fs;
use std::path::PathBuf;

use smithay::reexports::calloop::EventLoop;
use smithay::reexports::calloop::channel::Event;
use smithay_client_toolkit::reexports::calloop_wayland_source::WaylandSource;
use smithay_client_toolkit::reexports::client::ConnectError;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::globals::registry_queue_init;
use wprs::args;
use wprs::args::Config;
use wprs::client::ClientOptions;
use wprs::client::WprsClientState;
use wprs::control_server;
use wprs::prelude::*;
use wprs::serialization;
use wprs::serialization::Serializer;
use wprs::utils;

wprs::define_bin_config! {
    bin_name = "wprsc",
    config = pub struct WprscConfig,
    optional = pub struct OptionalWprscConfig,
    common_vis = pub,
    fields = {
        pub socket: PathBuf = args::default_socket_path() => args::socket(),
        pub control_socket: PathBuf = args::default_control_socket_path("wprsc") => args::control_socket(),
        pub title_prefix: String = String::new() => args::title_prefix(),
    }
}

fn main() -> Result<()> {
    let config = args::init_config::<WprscConfig, OptionalWprscConfig>().location(loc!())?;
    config.init_logging().location(loc!())?;
    utils::exit_on_thread_panic();

    let conn = Connection::connect_to_env().map_err(|e| match e {
        // give a more helpful/actionable message, since people who aren't familiar with wayland will run into this
        ConnectError::NoCompositor => {
            anyhow!("{e}, make sure you're running wprs from a wayland desktop environment")
        },
        _ => anyhow!(e),
    })?;

    let (globals, event_queue) = registry_queue_init(&conn)?;

    fs::create_dir_all(config.socket.parent().location(loc!())?).location(loc!())?;
    let mut serializer = Serializer::new_client(&config.socket).with_context(loc!(), || {
        format!(
            "Serializer unable to connect to socket {:?}.",
            config.socket
        )
    })?;
    let reader = serializer.reader().location(loc!())?;
    let writer = serializer.writer();
    writer.send(serialization::SendType::Object(
        serialization::Event::WprsClientConnect,
    ));

    let options = ClientOptions {
        title_prefix: config.title_prefix,
    };
    let mut state = WprsClientState::new(
        event_queue.handle(),
        globals,
        conn.clone(),
        serializer,
        options,
    )
    .location(loc!())?;

    let mut event_loop = EventLoop::try_new()?;

    event_loop.handle().insert_source(
        reader,
        |event, _metadata, state: &mut WprsClientState| {
            match event {
                Event::Msg(msg) => state.handle_request(msg),
                Event::Closed => {
                    unreachable!("serialization::client_loop terminates the process when the server disconnects.");
                },
            }
        },
    ).unwrap();

    {
        let capabilities = state.capabilities.clone();
        control_server::start(config.control_socket, move |input: &str| {
            Ok(match input {
                // TODO: make the input use json when we have more commands
                "caps" => serde_json::to_string(&capabilities.get())
                    .expect("a map with non-string keys was added to Capabilities"),
                _ => {
                    bail!("Unknown command: {input:?}")
                },
            })
        })
        .location(loc!())?;
    }

    WaylandSource::new(conn, event_queue)
        .insert(event_loop.handle())
        .location(loc!())?;

    event_loop.run(None, &mut state, |_| {}).location(loc!())?;

    Ok(())
}
