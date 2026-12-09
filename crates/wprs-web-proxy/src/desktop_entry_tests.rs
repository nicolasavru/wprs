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

use super::*;

#[test]
fn desktop_environment_allowlist_accepts_presets_and_rejects_arbitrary_values() {
    for &de in ALLOWED_DESKTOP_ENVIRONMENTS {
        assert_eq!(validate_desktop_environment(de).unwrap(), de);
    }
    assert!(validate_desktop_environment("sway; id").is_err());
    assert!(validate_desktop_environment("SWAY").is_err());
    assert!(validate_desktop_environment("/bin/sh").is_err());
    assert!(validate_desktop_environment("").is_err());
}

#[test]
fn desktop_app_id_validation_rejects_path_traversal() {
    assert_eq!(
        validate_desktop_app_id("org.mozilla.firefox.desktop").unwrap(),
        "org.mozilla.firefox"
    );
    assert_eq!(validate_desktop_app_id("foot").unwrap(), "foot");
    assert!(validate_desktop_app_id("../evil").is_err());
    assert!(validate_desktop_app_id("sub/app").is_err());
    assert!(validate_desktop_app_id("app with space").is_err());
    assert!(validate_desktop_app_id("").is_err());
}

#[test]
fn parse_desktop_exec_handles_quotes_escapes_and_field_codes() {
    assert_eq!(
        parse_desktop_exec("/usr/bin/firefox --new-window %u").unwrap(),
        vec!["/usr/bin/firefox", "--new-window"]
    );
    assert_eq!(
        parse_desktop_exec(r#""/opt/My App/bin/app" --title="100%% Ready" --icon %i %F"#).unwrap(),
        vec!["/opt/My App/bin/app", "--title=100% Ready", "--icon"]
    );
    assert_eq!(
        parse_desktop_exec(r#"env FOO=bar "quoted \"arg\" \$x" %f %U %c %k"#).unwrap(),
        vec!["env", "FOO=bar", r#"quoted "arg" $x"#]
    );
    // Reject unterminated quote, unsupported field code, and empty exec.
    assert!(parse_desktop_exec(r#""/usr/bin/app --unclosed"#).is_err());
    assert!(parse_desktop_exec("/usr/bin/app %z").is_err());
    assert!(parse_desktop_exec("%U %f").is_err());
    assert!(parse_desktop_exec("   ").is_err());
}

#[test]
fn parse_desktop_entry_parses_application_and_rejects_hidden_or_terminal() {
    let valid = "\
# Comment
[Desktop Entry]
Type=Application
Name=Foot Terminal
Exec=/usr/bin/foot --app-id=foot %U
Terminal=false

[Desktop Action new-window]
Name=New Window
Exec=/usr/bin/evil
";
    let target = parse_desktop_entry("foot.desktop", valid).unwrap();
    assert_eq!(target.id, "foot");
    assert_eq!(target.name, "Foot Terminal");
    assert_eq!(target.program, "/usr/bin/foot");
    assert_eq!(target.args, vec!["--app-id=foot"]);

    let hidden = "[Desktop Entry]\nType=Application\nName=X\nExec=/bin/true\nHidden=true\n";
    assert!(parse_desktop_entry("x", hidden).is_err());

    let terminal = "[Desktop Entry]\nType=Application\nName=X\nExec=/usr/bin/vim\nTerminal=true\n";
    assert!(parse_desktop_entry("vim", terminal).is_err());

    let link = "[Desktop Entry]\nType=Link\nName=Docs\nURL=https://example.com\n";
    assert!(parse_desktop_entry("docs", link).is_err());
}

#[test]
fn parse_apps_config_json_and_registry_lookup() {
    let json = r#"{
      "apps": [
        { "id": "terminal", "name": "Foot", "program": "/usr/bin/foot", "args": ["--login-shell"] }
      ]
    }"#;
    let apps = parse_apps_config_json(json, &[]).unwrap();
    let mut reg = TargetRegistry::default();
    for app in apps {
        reg.insert(app).unwrap();
    }

    let target = reg.get("terminal").unwrap();
    assert_eq!(target.program, "/usr/bin/foot");
    assert_eq!(target.args, vec!["--login-shell"]);
    assert!(reg.get("/bin/sh").is_none());

    let public = reg.public_targets();
    assert_eq!(public.apps.len(), 1);
    assert_eq!(public.apps[0].id, "terminal");
    assert_eq!(
        public.desktop_environments.len(),
        ALLOWED_DESKTOP_ENVIRONMENTS.len()
    );

    // Reject unknown JSON fields.
    assert!(
        parse_apps_config_json(
            r#"{"apps":[{"id":"a","program":"/bin/true","shell":true}]}"#,
            &[]
        )
        .is_err()
    );
}
