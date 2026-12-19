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

//! `BROWSER=` helper that forwards an `http://` or `https://` URL through
//! `wprsd`'s control socket to the connected `wprsc` local browser opener.

use std::env;
use std::ffi::OsStr;
use std::ffi::OsString;
use std::os::unix::ffi::OsStrExt;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use wprs_protocol::args;
use wprs_protocol::control_server;
use wprs_protocol::control_server::WprsdControlRequest;
use wprs_protocol::prelude::*;
use wprs_protocol::url_open;
use wprs_protocol::url_open::ValidatedOpenUrl;

const CONTROL_SOCKET_ENV: &str = "WPRS_CONTROL_SOCKET";

/// Slightly exceeds `wprsd`'s `OPEN_URL_REQUEST_TIMEOUT` (10s) so `wprs-open`
/// surfaces `wprsd`'s structured timeout reply instead of disconnecting early.
const OPEN_URL_CLIENT_TIMEOUT: Duration = Duration::from_secs(15);

const USAGE: &str = "\
Usage: wprs-open [--control-socket <PATH>] [--] <URL>

Forward an http:// or https:// URL to the local browser via wprsd.

Options:
  --control-socket <PATH>  Path to wprsd's control socket
                           (overrides WPRS_CONTROL_SOCKET and default wprsd-ctrl.sock)
  -h, --help               Print this help message and exit
";

#[derive(Debug, Eq, PartialEq)]
enum CliAction {
    Help,
    Open {
        control_socket: PathBuf,
        url: ValidatedOpenUrl,
    },
}

fn parse_cli_args<I, S>(args_iter: I, env_control_socket: Option<OsString>) -> Result<CliAction>
where
    I: IntoIterator<Item = S>,
    S: Into<OsString>,
{
    let mut iter = args_iter.into_iter().map(Into::into);
    let mut control_socket_override: Option<PathBuf> = None;
    let mut raw_url: Option<String> = None;
    let mut after_double_dash = false;

    while let Some(arg) = iter.next() {
        if !after_double_dash {
            let bytes = arg.as_bytes();
            if bytes == b"--" {
                after_double_dash = true;
                continue;
            }
            if bytes == b"-h" || bytes == b"--help" {
                return Ok(CliAction::Help);
            }
            if bytes == b"--control-socket" {
                let value = iter
                    .next()
                    .context(loc!(), "Missing path after --control-socket.")?;
                if value.is_empty() {
                    bail!("--control-socket path must not be empty.");
                }
                control_socket_override = Some(PathBuf::from(value));
                continue;
            }
            if let Some(rest) = bytes.strip_prefix(b"--control-socket=") {
                if rest.is_empty() {
                    bail!("--control-socket path must not be empty.");
                }
                control_socket_override = Some(PathBuf::from(OsStr::from_bytes(rest)));
                continue;
            }
            if bytes.starts_with(b"-") {
                bail!(
                    "Unknown option {:?}. Run 'wprs-open --help' for usage.",
                    arg.to_string_lossy(),
                );
            }
        }

        if raw_url.is_some() {
            bail!("Expected a single URL argument; got extra positional argument.");
        }
        let url_str = arg
            .into_string()
            .map_err(|_| anyhow!("URL must be valid UTF-8."))?;
        raw_url = Some(url_str);
    }

    let raw_url = raw_url.context(
        loc!(),
        "Missing URL argument. Run 'wprs-open --help' for usage.",
    )?;
    let url = url_open::validate_open_url(&raw_url)?;
    let control_socket = control_socket_override
        .or_else(|| {
            env_control_socket
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        })
        .unwrap_or_else(|| args::default_control_socket_path("wprsd"));

    Ok(CliAction::Open {
        control_socket,
        url,
    })
}

fn run() -> Result<()> {
    match parse_cli_args(env::args_os().skip(1), env::var_os(CONTROL_SOCKET_ENV))? {
        CliAction::Help => {
            print!("{USAGE}");
            Ok(())
        },
        CliAction::Open {
            control_socket,
            url,
        } => {
            let request = WprsdControlRequest::OpenUrl {
                url: url.into_string(),
            };
            let line = serde_json::to_string(&request)
                .context(loc!(), "Failed to serialize open-URL control request.")?;
            control_server::send_request(&control_socket, &line, OPEN_URL_CLIENT_TIMEOUT)?;
            Ok(())
        },
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("wprs-open: {err:#}");
            ExitCode::FAILURE
        },
    }
}

#[cfg(test)]
mod tests;
