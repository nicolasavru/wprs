"""Unit tests for the wprs launcher script."""

import argparse
from collections.abc import Sequence
from concurrent import futures
import contextlib
import ctypes
import dataclasses
import errno
import getpass
import hashlib
import importlib.machinery
import importlib.util
import io
import json
import os
import re
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import types
from typing import Any, TypeVar
import unittest
from unittest import mock

_T = TypeVar('_T')


def _load_wprs_module() -> types.ModuleType:
  repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
  wprs_path = os.path.join(repo_root, 'wprs')
  loader = importlib.machinery.SourceFileLoader('wprs_launcher', wprs_path)
  spec = importlib.util.spec_from_loader('wprs_launcher', loader)
  if spec is None:
    raise RuntimeError(f'Failed to create module spec for {wprs_path}.')

  module = importlib.util.module_from_spec(spec)
  loader.exec_module(module)
  return module


wprs = _load_wprs_module()


class _WprsTestCase(unittest.TestCase):
  """Base test case providing Python 3.10-compatible context cleanup."""

  def enter_context(self, cm: contextlib.AbstractContextManager[_T]) -> _T:
    val = cm.__enter__()
    self.addCleanup(cm.__exit__, None, None, None)
    return val

  def setUp(self) -> None:
    super().setUp()
    wprs.clear_caches()
    self.addCleanup(wprs.clear_caches)
    runtime_base = '/tmp' if sys.platform == 'darwin' else None
    self.runtime_dir = self.enter_context(
        tempfile.TemporaryDirectory(dir=runtime_base, prefix='w')
    )
    self.state_dir = self.enter_context(tempfile.TemporaryDirectory())
    self.config_dir = self.enter_context(tempfile.TemporaryDirectory())
    self.enter_context(
        mock.patch.dict(
            os.environ,
            {
                'XDG_RUNTIME_DIR': self.runtime_dir,
                'XDG_STATE_HOME': self.state_dir,
                'XDG_CONFIG_HOME': self.config_dir,
                'XCURSOR_SIZE': '24',
            },
            clear=False,
        )
    )

  def parse_args(self, argv: list[str]) -> argparse.Namespace:
    return wprs.build_parser().parse_args(argv)


class SshArgsAndHashingTest(_WprsTestCase):

  def test_ssh_common_args_includes_perf_and_unlink_options_and_tracks_env(
      self,
  ) -> None:
    expected_control = os.path.join(self.runtime_dir, 'ssh', 'wprs-%C')
    self.assertEqual(
        wprs.ssh_common_args(),
        [
            'ssh',
            '-o', 'ControlMaster=auto',
            '-o', f'ControlPath={expected_control}',
            '-o', 'ControlPersist=yes',
            '-o', 'Compression=no',
            '-o', 'StreamLocalBindUnlink=yes',
        ],
    )

    other_dir = self.enter_context(
        tempfile.TemporaryDirectory(
            dir='/tmp' if sys.platform == 'darwin' else None, prefix='w'
        )
    )
    self.enter_context(
        mock.patch.dict(os.environ, {'XDG_RUNTIME_DIR': other_dir})
    )
    self.assertIn(
        f'ControlPath={os.path.join(other_dir, "ssh", "wprs-%C")}',
        wprs.ssh_common_args(),
    )

  def test_get_hashed_destination_params_parses_ssh_g_and_caches(self) -> None:
    self.enter_context(
        mock.patch.object(
            socket, 'gethostname', autospec=True, return_value='localbox'
        )
    )
    ssh_g_stdout = (
        '\n'
        'hostname remote.example.com\n'
        'port 2222\n'
        'user alice\n'
        'proxyjump\n'
        'forwardagent yes\n'
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(
                args=['ssh'], returncode=0, stdout=ssh_g_stdout
            ),
        )
    )

    args = self.parse_args(
        ['--additional-ssh-tunnel-args=-p 2222', 'myhost', 'attach']
    )
    digest1 = wprs.get_hashed_destination_params(args)
    digest2 = wprs.get_hashed_destination_params(args)

    expected = hashlib.sha256(
        'localboxremote.example.com2222alice'.encode()
    ).hexdigest()
    self.assertEqual(digest1, expected)
    self.assertEqual(digest2, expected)
    self.assertEqual(
        mock_run.mock_calls,
        [
            mock.call(
                wprs.ssh_common_args(persist=False)
                + ['-p', '2222', '-G', '--', 'myhost'],
                env=os.environ,
                check=True,
                start_new_session=True,
                capture_output=True,
                encoding='utf-8',
                errors='replace',
            )
        ],
    )

    # Different tunnel arguments must not reuse the cached entry.
    other_args = self.parse_args(['myhost', 'attach'])
    wprs.get_hashed_destination_params(other_args)
    self.assertEqual(len(mock_run.mock_calls), 2)

  def test_detach_clears_destination_and_remote_dir_caches(self) -> None:
    self.enter_context(
        mock.patch.object(
            socket, 'gethostname', autospec=True, return_value='localbox'
        )
    )
    ssh_g_stdout = 'hostname remote.example.com\nport 22\nuser alice\n'
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            side_effect=[
                subprocess.CompletedProcess(
                    args=['ssh'], returncode=0, stdout=ssh_g_stdout
                ),
                subprocess.CompletedProcess(
                    args=['ssh'], returncode=0, stdout='/run/user/1000\n'
                ),
                subprocess.CompletedProcess(args=['ssh'], returncode=0),
                subprocess.CompletedProcess(
                    args=['ssh'], returncode=0, stdout=ssh_g_stdout
                ),
                subprocess.CompletedProcess(
                    args=['ssh'], returncode=0, stdout='/run/user/2000\n'
                ),
            ],
        )
    )
    self.enter_context(mock.patch.object(wprs, 'stop_wprsc', autospec=True))

    args = self.parse_args(['myhost', 'attach'])
    wprs.get_hashed_destination_params(args)
    self.assertEqual(wprs.remote_socket_dir(args), '/run/user/1000')

    wprs.detach(args)

    wprs.get_hashed_destination_params(args)
    self.assertEqual(wprs.remote_socket_dir(args), '/run/user/2000')
    self.assertEqual(len(mock_run.mock_calls), 5)

  def test_stop_ssh_tunnel_unlinks_wprs_socket_and_preserves_control_socket(
      self,
  ) -> None:
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value='abc123',
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(args=['ssh'], returncode=0),
        )
    )
    args = self.parse_args(['myhost', 'detach'])
    wprs_sock = wprs.get_wprs_socket_path(args)
    ctrl_sock = wprs.get_wprs_control_socket_path(args)
    for sock_path in (wprs_sock, ctrl_sock):
      with open(sock_path, 'w', encoding='utf-8') as f:
        f.write('')

    wprs.stop_ssh_tunnel(args)

    self.assertFalse(os.path.exists(wprs_sock))
    self.assertTrue(os.path.exists(ctrl_sock))
    self.assertEqual(
        mock_run.mock_calls,
        [
            mock.call(
                wprs.ssh_common_args(persist=False) + ['-O', 'exit', '--', 'myhost'],
                env=os.environ,
                timeout=wprs._SSH_MUX_TIMEOUT_S,
            )
        ],
    )

  def test_start_ssh_tunnel_keeps_tty_attached_for_initial_auth(self) -> None:
    self.enter_context(
        mock.patch.object(
            socket, 'gethostname', autospec=True, return_value='localbox'
        )
    )
    ssh_g_stdout = (
        'hostname remote.example.com\n'
        'port 2222\n'
        'user alice\n'
        'serveraliveinterval 0\n'
        'serveralivecountmax 3\n'
        'tcpkeepalive true\n'
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            side_effect=[
                subprocess.CompletedProcess(
                    args=['ssh'], returncode=0, stdout=ssh_g_stdout
                ),
                subprocess.CompletedProcess(args=['ssh'], returncode=0),
            ],
        )
    )
    args = self.parse_args(
        ['--additional-ssh-tunnel-args=-p 2222', 'myhost', 'attach']
    )
    wprs.start_ssh_tunnel(args)

    ssh_dir = os.path.join(self.runtime_dir, 'ssh')
    self.assertEqual(stat.S_IMODE(os.stat(ssh_dir).st_mode), 0o700)
    self.assertEqual(
        mock_run.mock_calls,
        [
            mock.call(
                wprs.ssh_common_args(persist=False)
                + ['-p', '2222', '-G', '--', 'myhost'],
                env=os.environ,
                check=True,
                start_new_session=True,
                capture_output=True,
                encoding='utf-8',
                errors='replace',
            ),
            mock.call(
                wprs.ssh_common_args()
                + [
                    '-p',
                    '2222',
                    '-f',
                    '-N',
                    '-T',
                    '-o',
                    'IPQoS=af41',
                    '-o',
                    'ServerAliveInterval=15',
                    '-o',
                    'ServerAliveCountMax=3',
                    '-o',
                    'TCPKeepAlive=yes',
                    '--',
                    'myhost',
                ],
                env=os.environ,
                check=True,
            ),
        ],
    )

  def test_keepalive_args_defaults_and_preserves_user_ssh_config(self) -> None:
    self.enter_context(
        mock.patch.object(
            socket, 'gethostname', autospec=True, return_value='localbox'
        )
    )
    cases: tuple[tuple[str, tuple[str, ...]], ...] = (
        (
            'serveraliveinterval 0\nserveralivecountmax 3\ntcpkeepalive true\n',
            (
                '-o',
                'ServerAliveInterval=15',
                '-o',
                'ServerAliveCountMax=3',
                '-o',
                'TCPKeepAlive=yes',
            ),
        ),
        (
            'serveraliveinterval 0\nserveralivecountmax 3\ntcpkeepalive yes\n',
            (
                '-o',
                'ServerAliveInterval=15',
                '-o',
                'ServerAliveCountMax=3',
                '-o',
                'TCPKeepAlive=yes',
            ),
        ),
        (
            'serveraliveinterval 30\nserveralivecountmax 3\ntcpkeepalive true\n',
            ('-o', 'TCPKeepAlive=yes'),
        ),
        (
            'serveraliveinterval 0\nserveralivecountmax 5\ntcpkeepalive true\n',
            ('-o', 'ServerAliveInterval=15', '-o', 'TCPKeepAlive=yes'),
        ),
        (
            'serveraliveinterval 0\nserveralivecountmax 3\ntcpkeepalive false\n',
            ('-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3'),
        ),
        (
            'serveraliveinterval 0\nserveralivecountmax 3\ntcpkeepalive no\n',
            ('-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3'),
        ),
        (
            'serveraliveinterval 0\nserveralivecountmax 3\ntcpkeepalive all\n',
            ('-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3'),
        ),
        (
            'serveraliveinterval 60\nserveralivecountmax 10\ntcpkeepalive false\n',
            (),
        ),
    )
    mock_run = self.enter_context(
        mock.patch.object(subprocess, 'run', autospec=True)
    )
    for idx, (extra_cfg, expected) in enumerate(cases):
      with self.subTest(case=idx, extra_cfg=extra_cfg):
        wprs.clear_caches()
        mock_run.reset_mock()
        mock_run.return_value = subprocess.CompletedProcess(
            args=['ssh'],
            returncode=0,
            stdout=(
                'hostname remote.example.com\nport 22\nuser alice\n'
                + extra_cfg
            ),
        )
        args = self.parse_args(['myhost', 'attach'])
        # Both hash and keepalive args share one cached `ssh -G` call.
        wprs.get_hashed_destination_params(args)
        self.assertEqual(wprs.ssh_keepalive_args(args), expected)
        self.assertEqual(len(mock_run.mock_calls), 1)

  def test_keepalive_real_ssh_g_respects_config_and_cli_overrides(self) -> None:
    if shutil.which('ssh') is None:
      self.skipTest('ssh binary is not installed on this host.')

    def resolve_effective_ssh_options(cmd: Sequence[str]) -> dict[str, str]:
      proc = subprocess.run(
          list(cmd),
          env=os.environ,
          check=True,
          capture_output=True,
          text=True,
      )
      parsed = {}
      for line in proc.stdout.splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) == 2:
          parsed[parts[0].lower()] = parts[1].lower()

      return parsed

    # 1. Empty config enables ServerAliveInterval=15, CountMax=3, TCPKeepAlive.
    default_args = self.parse_args([
        '--additional-ssh-tunnel-args=-F /dev/null',
        'example-host',
        'attach',
    ])
    default_keepalives = wprs.ssh_keepalive_args(default_args)
    self.assertEqual(
        default_keepalives,
        (
            '-o',
            'ServerAliveInterval=15',
            '-o',
            'ServerAliveCountMax=3',
            '-o',
            'TCPKeepAlive=yes',
        ),
    )
    effective_default = resolve_effective_ssh_options(
        wprs.ssh_common_args()
        + list(default_args.additional_ssh_tunnel_args)
        + list(default_keepalives)
        + ['-G', 'example-host']
    )
    self.assertEqual(effective_default['serveraliveinterval'], '15')
    self.assertEqual(effective_default['serveralivecountmax'], '3')
    self.assertIn(effective_default['tcpkeepalive'], ('yes', 'true'))

    # 2. Explicit ~/.ssh/config settings are preserved untouched.
    cfg_dir = self.enter_context(tempfile.TemporaryDirectory())
    cfg_path = os.path.join(cfg_dir, 'ssh_config')
    with open(cfg_path, 'w', encoding='utf-8') as f:
      f.write(
          'Host example-host\n'
          '  ServerAliveInterval 42\n'
          '  ServerAliveCountMax 7\n'
          '  TCPKeepAlive no\n'
      )

    cfg_args = self.parse_args([
        f'--additional-ssh-tunnel-args=-F {shlex.quote(cfg_path)}',
        'example-host',
        'attach',
    ])
    self.assertEqual(wprs.ssh_keepalive_args(cfg_args), ())
    effective_cfg = resolve_effective_ssh_options(
        wprs.ssh_common_args()
        + list(cfg_args.additional_ssh_tunnel_args)
        + list(wprs.ssh_keepalive_args(cfg_args))
        + ['-G', 'example-host']
    )
    self.assertEqual(effective_cfg['serveraliveinterval'], '42')
    self.assertEqual(effective_cfg['serveralivecountmax'], '7')
    self.assertIn(effective_cfg['tcpkeepalive'], ('no', 'false'))

    # 3. Explicit CLI opt-out (-o ServerAliveInterval=0) wins via first-match.
    opt_out_args = self.parse_args([
        '--additional-ssh-tunnel-args=-F /dev/null -o ServerAliveInterval=0',
        'example-host',
        'attach',
    ])
    effective_opt_out = resolve_effective_ssh_options(
        wprs.ssh_common_args()
        + list(opt_out_args.additional_ssh_tunnel_args)
        + list(wprs.ssh_keepalive_args(opt_out_args))
        + ['-G', 'example-host']
    )
    self.assertEqual(effective_opt_out['serveraliveinterval'], '0')

    # 4. Command-arg overrides win on ControlMaster=auto command paths.
    cmd_override_args = self.parse_args([
        '--additional-ssh-tunnel-args=-F /dev/null',
        '--additional-ssh-command-args=-o ServerAliveInterval=0 -o TCPKeepAlive=no',
        'example-host',
        'attach',
    ])
    effective_cmd_override = resolve_effective_ssh_options(
        wprs._ssh_command_prefix(cmd_override_args)
        + ['-F', '/dev/null', '-G', 'example-host']
    )
    self.assertEqual(effective_cmd_override['serveraliveinterval'], '0')
    self.assertIn(effective_cmd_override['tcpkeepalive'], ('no', 'false'))

  def test_remote_command_paths_include_keepalive_args_after_command_args(
      self,
  ) -> None:
    keepalive = (
        '-o',
        'ServerAliveInterval=15',
        '-o',
        'ServerAliveCountMax=3',
        '-o',
        'TCPKeepAlive=yes',
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'ssh_keepalive_args', autospec=True, return_value=keepalive
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            side_effect=[
                subprocess.CompletedProcess(args=['ssh'], returncode=0),
                subprocess.CompletedProcess(
                    args=['ssh'], returncode=0, stdout='ok\n'
                ),
            ],
        )
    )
    args = self.parse_args([
        '--additional-ssh-command-args=-o ForwardAgent=yes',
        'myhost',
        'attach',
    ])
    self.assertEqual(wprs.run_remote_command(args, ['true'], {}), 0)
    self.assertEqual(
        wprs.run_remote_command_with_stdout(args, ['echo', 'ok']), 'ok'
    )
    expected_prefix = (
        wprs.ssh_common_args() + ['-o', 'ForwardAgent=yes'] + list(keepalive)
    )
    expected_oneshot_prefix = (
        wprs.ssh_common_args(persist=False)
        + ['-o', 'ForwardAgent=yes']
        + list(keepalive)
    )
    self.assertEqual(
        mock_run.mock_calls,
        [
            mock.call(
                expected_prefix + ['--', 'myhost', 'true'],
                env=os.environ,
            ),
            mock.call(
                expected_oneshot_prefix + ['--', 'myhost', 'echo ok'],
                env=os.environ,
                check=True,
                stdout=subprocess.PIPE,
                encoding='utf-8',
                errors='replace',
            ),
        ],
    )


class RemoteSocketDirTest(_WprsTestCase):

  def _make_fake_id_bin_dir(self, uid_str: str) -> str:
    bin_dir = self.enter_context(tempfile.TemporaryDirectory())
    id_path = os.path.join(bin_dir, 'id')
    with open(id_path, 'w', encoding='utf-8') as f:
      f.write(f'#!/bin/sh\nprintf "%s\\n" "{uid_str}"\n')

    os.chmod(id_path, stat.S_IRWXU)
    return bin_dir

  def _run_probe_locally(self, env: dict[str, str]) -> str:
    args = self.parse_args(['myhost', 'attach'])
    self.enter_context(
        mock.patch.object(
            wprs, 'ssh_keepalive_args', autospec=True, return_value=()
        )
    )
    real_run = subprocess.run

    def fake_run(
        cmd: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
      remote_shell_cmd = cmd[-1]
      return real_run(
          ['sh', '-c', remote_shell_cmd],
          env=env,
          check=True,
          capture_output=True,
          text=True,
      )

    self.enter_context(
        mock.patch.object(subprocess, 'run', autospec=True, side_effect=fake_run)
    )
    return wprs.remote_socket_dir(args)

  def test_probe_prefers_xdg_runtime_dir_when_valid_directory(self) -> None:
    xdg_dir = self.enter_context(tempfile.TemporaryDirectory())
    tmp_dir = self.enter_context(tempfile.TemporaryDirectory())
    out = self._run_probe_locally({
        'PATH': os.environ['PATH'],
        'XDG_RUNTIME_DIR': xdg_dir,
        'TMPDIR': tmp_dir,
    })
    self.assertEqual(out, xdg_dir)

  def test_probe_falls_back_to_run_user_uid_when_xdg_unset(self) -> None:
    run_user_dir = f'/run/user/{os.getuid()}'
    if not (os.path.isdir(run_user_dir) and os.access(run_user_dir, os.W_OK)):
      self.skipTest(f'{run_user_dir} is not a writable directory on this host.')

    tmp_dir = self.enter_context(tempfile.TemporaryDirectory())
    out = self._run_probe_locally({
        'PATH': os.environ['PATH'],
        'TMPDIR': tmp_dir,
    })
    self.assertEqual(out, run_user_dir)

  def test_probe_falls_back_to_tmpdir_when_xdg_and_run_user_missing(
      self,
  ) -> None:
    fake_bin = self._make_fake_id_bin_dir('999999999')
    tmp_dir = self.enter_context(tempfile.TemporaryDirectory())
    out = self._run_probe_locally({
        'PATH': f'{fake_bin}:{os.environ["PATH"]}',
        'XDG_RUNTIME_DIR': '/nonexistent/wprs-xdg-dir',
        'TMPDIR': tmp_dir,
    })
    expected = os.path.join(tmp_dir, 'wprs-999999999')
    self.assertEqual(out, expected)
    self.assertEqual(stat.S_IMODE(os.lstat(expected).st_mode), 0o700)

  def test_probe_falls_back_to_tmp_when_all_unset_or_missing(self) -> None:
    fake_uid = f'9999{os.getpid()}'
    expected = f'/tmp/wprs-{fake_uid}'
    self.addCleanup(shutil.rmtree, expected, True)
    fake_bin = self._make_fake_id_bin_dir(fake_uid)
    out = self._run_probe_locally({
        'PATH': f'{fake_bin}:{os.environ["PATH"]}',
        'TMPDIR': '/nonexistent/wprs-tmp-dir',
    })
    self.assertEqual(out, expected)
    self.assertEqual(stat.S_IMODE(os.lstat(expected).st_mode), 0o700)

  def test_probe_rejects_symlinked_remote_fallback_dir(self) -> None:
    fake_bin = self._make_fake_id_bin_dir('999999998')
    tmp_dir = self.enter_context(tempfile.TemporaryDirectory())
    target_dir = self.enter_context(tempfile.TemporaryDirectory())
    os.symlink(target_dir, os.path.join(tmp_dir, 'wprs-999999998'))
    with self.assertRaises(subprocess.CalledProcessError):
      self._run_probe_locally({
          'PATH': f'{fake_bin}:{os.environ["PATH"]}',
          'TMPDIR': tmp_dir,
      })

  def test_remote_socket_dir_caches_and_rejects_invalid_paths(self) -> None:
    self.enter_context(
        mock.patch.object(
            wprs, 'ssh_keepalive_args', autospec=True, return_value=()
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            side_effect=[
                subprocess.CompletedProcess(
                    args=['ssh'], returncode=0, stdout='/run/user/1000/\n'
                ),
                subprocess.CompletedProcess(
                    args=['ssh'], returncode=0, stdout='relative/path\n'
                ),
                subprocess.CompletedProcess(
                    args=['ssh'], returncode=0, stdout=''
                ),
            ],
        )
    )
    args_a = self.parse_args(['host-a', 'attach'])
    self.assertEqual(wprs.remote_socket_dir(args_a), '/run/user/1000')
    self.assertEqual(wprs.remote_socket_dir(args_a), '/run/user/1000')

    args_b = self.parse_args(['host-b', 'attach'])
    with self.assertRaises(RuntimeError):
      wprs.remote_socket_dir(args_b)

    args_c = self.parse_args(['host-c', 'attach'])
    with self.assertRaises(RuntimeError):
      wprs.remote_socket_dir(args_c)

    # Exactly 3 SSH calls total across 4 lookups (host-a was cached).
    self.assertEqual(len(mock_run.mock_calls), 3)


class PrepareRemoteAttachTest(_WprsTestCase):

  def setUp(self) -> None:
    super().setUp()
    self._real_run = subprocess.run
    self.enter_context(
        mock.patch.object(
            wprs, 'ssh_keepalive_args', autospec=True, return_value=()
        )
    )
    self._mock_run = self.enter_context(
        mock.patch.object(subprocess, 'run', autospec=True)
    )

  def _available_shells(self) -> list[tuple[str, str]]:
    shells = [('/bin/sh', '/bin/sh')]
    for name in ('dash', 'bash'):
      resolved = shutil.which(name)
      if resolved is not None:
        shells.append((name, resolved))

    return shells

  def _make_fake_bin(self, scripts: dict[str, str]) -> str:
    bin_dir = self.enter_context(tempfile.TemporaryDirectory())
    for name, body in scripts.items():
      path = os.path.join(bin_dir, name)
      with open(path, 'w', encoding='utf-8') as f:
        f.write(body)

      os.chmod(path, stat.S_IRWXU)

    return bin_dir

  def _run_prepare_locally(
      self,
      args: argparse.Namespace,
      env: dict[str, str],
      *,
      shell_path: str = '/bin/sh',
  ) -> tuple[str, list[list[str]]]:
    captured_cmds: list[list[str]] = []
    real_run = self._real_run

    def fake_run(
        cmd: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
      captured_cmds.append(cmd)
      return real_run(
          [shell_path, '-c', cmd[-1]],
          env=env,
          check=True,
          capture_output=True,
          text=True,
      )

    self._mock_run.reset_mock()
    self._mock_run.side_effect = fake_run
    remote_dir = wprs.prepare_remote_attach(args)
    return remote_dir, captured_cmds

  def test_prepare_remote_attach_posix_shells_spaces_agent_and_hostnames(
      self,
  ) -> None:
    fake_bin = self._make_fake_bin({
        'hostname': (
            '#!/bin/sh\n'
            'if [ "$1" = -s ]; then printf "shortbox\\n";'
            ' elif [ "$1" = -f ]; then printf "shortbox.example.com\\n";'
            ' else exit 2; fi\n'
        ),
    })
    test_path = f'{fake_bin}:{os.environ["PATH"]}'

    for shell_name, shell_path in self._available_shells():
      with self.subTest(shell=shell_name):
        wprs.clear_caches()
        remote_dir = self.enter_context(
            tempfile.TemporaryDirectory(prefix='wprs remote dir ')
        )
        symlink_path = os.path.join(remote_dir, 'wprs-ssh-auth.sock')
        os.symlink('/tmp/old-agent.sock', symlink_path)

        # 1. With spaces, SSH_AUTH_SOCK, and hostname -s.
        args_short = self.parse_args(
            ['--title-prefix-hostname=true', 'myhost', 'attach']
        )
        resolved, cmds = self._run_prepare_locally(
            args_short,
            {
                'PATH': test_path,
                'XDG_RUNTIME_DIR': remote_dir,
                'SSH_AUTH_SOCK': '/tmp/ssh agent/agent.42',
            },
            shell_path=shell_path,
        )
        self.assertEqual(resolved, remote_dir)
        self.assertEqual(len(cmds), 1)
        self.assertTrue(os.path.islink(symlink_path))
        self.assertEqual(os.readlink(symlink_path), '/tmp/ssh agent/agent.42')

        # Both remote_socket_dir and get_title_prefix hit caches (0 SSH calls).
        self._mock_run.reset_mock()
        self.assertEqual(wprs.remote_socket_dir(args_short), remote_dir)
        self.assertEqual(
            wprs.get_title_prefix(args_short), ['--title-prefix=shortbox: ']
        )
        self.assertEqual(self._mock_run.mock_calls, [])

        # 2. Empty SSH_AUTH_SOCK and hostname -f.
        os.unlink(symlink_path)
        args_fqdn = self.parse_args([
            '--title-prefix-fqdn=true',
            'myhost',
            'attach',
        ])
        resolved_fqdn, cmds_fqdn = self._run_prepare_locally(
            args_fqdn,
            {
                'PATH': test_path,
                'XDG_RUNTIME_DIR': remote_dir,
                'SSH_AUTH_SOCK': '',
            },
            shell_path=shell_path,
        )
        self.assertEqual(resolved_fqdn, remote_dir)
        self.assertEqual(len(cmds_fqdn), 1)
        self.assertFalse(os.path.lexists(symlink_path))
        self._mock_run.reset_mock()
        self.assertEqual(
            wprs.get_title_prefix(args_fqdn),
            ['--title-prefix=shortbox.example.com: '],
        )
        self.assertEqual(self._mock_run.mock_calls, [])

        # 3. Unset SSH_AUTH_SOCK, literal title prefix (skips hostname), and
        # private 0700 TMPDIR/wprs-<uid> fallback when /run/user/<uid> is
        # missing; failing `id` fails closed instead of using shared TMPDIR,
        # while XDG_RUNTIME_DIR still works when `id` fails under `set -e`.
        missing_uid_bin = self._make_fake_bin({
            'id': '#!/bin/sh\nprintf "999999997\\n"\n',
            'hostname': '#!/bin/sh\nexit 99\n',
        })
        expected_private_dir = os.path.join(remote_dir, 'wprs-999999997')
        os.makedirs(expected_private_dir, mode=0o700, exist_ok=True)
        os.chmod(expected_private_dir, 0o700)

        args_literal = self.parse_args(
            ['--title-prefix=custom', 'myhost', 'attach']
        )
        resolved_tmp, _ = self._run_prepare_locally(
            args_literal,
            {
                'PATH': f'{missing_uid_bin}:{os.environ["PATH"]}',
                'TMPDIR': remote_dir,
            },
            shell_path=shell_path,
        )
        self.assertEqual(resolved_tmp, expected_private_dir)
        self.assertEqual(stat.S_IMODE(os.lstat(expected_private_dir).st_mode), 0o700)
        self.assertFalse(os.path.lexists(symlink_path))

        fail_id_bin = self._make_fake_bin({
            'id': '#!/bin/sh\nexit 1\n',
            'hostname': '#!/bin/sh\nexit 99\n',
        })
        with self.assertRaises(subprocess.CalledProcessError):
          self._run_prepare_locally(
              args_literal,
              {
                  'PATH': f'{fail_id_bin}:{os.environ["PATH"]}',
                  'TMPDIR': remote_dir,
              },
              shell_path=shell_path,
          )

        resolved_xdg, _ = self._run_prepare_locally(
            args_literal,
            {
                'PATH': f'{fail_id_bin}:{os.environ["PATH"]}',
                'XDG_RUNTIME_DIR': remote_dir,
            },
            shell_path=shell_path,
        )
        self.assertEqual(resolved_xdg, remote_dir)

        # 4. SSH_AUTH_SOCK already equal to symlink path does not fail.
        args_self = self.parse_args(['myhost', 'attach'])
        resolved_self, _ = self._run_prepare_locally(
            args_self,
            {
                'PATH': test_path,
                'XDG_RUNTIME_DIR': remote_dir,
                'SSH_AUTH_SOCK': symlink_path,
            },
            shell_path=shell_path,
        )
        self.assertEqual(resolved_self, remote_dir)
        self.assertFalse(os.path.lexists(symlink_path))

  def test_prepare_remote_attach_fails_loudly_when_hostname_fails_or_empty(
      self,
  ) -> None:
    remote_dir = self.enter_context(tempfile.TemporaryDirectory())
    for label, script in (
        ('nonzero', '#!/bin/sh\nexit 1\n'),
        ('empty', '#!/bin/sh\nprintf "\\n"\n'),
    ):
      with self.subTest(case=label):
        fake_bin = self._make_fake_bin({'hostname': script})
        args = self.parse_args(['--title-prefix-fqdn=true', 'myhost', 'attach'])
        with self.assertRaises(subprocess.CalledProcessError):
          self._run_prepare_locally(
              args,
              {
                  'PATH': f'{fake_bin}:{os.environ["PATH"]}',
                  'XDG_RUNTIME_DIR': remote_dir,
              },
          )

  def test_parse_remote_attach_output_validates_and_rejects_malformed(
      self,
  ) -> None:
    self.assertEqual(
        wprs._parse_remote_attach_output(
            'DIR=/run/user/1000/\n', expect_host=False
        ),
        ('/run/user/1000', None),
    )
    self.assertEqual(
        wprs._parse_remote_attach_output('DIR=/\n', expect_host=False),
        ('/', None),
    )
    self.assertEqual(
        wprs._parse_remote_attach_output(
            'DIR=/tmp/my dir \n', expect_host=False
        ),
        ('/tmp/my dir ', None),
    )
    self.assertEqual(
        wprs._parse_remote_attach_output(
            'DIR=/tmp/my dir\nHOST=devbox.example.com\n', expect_host=True
        ),
        ('/tmp/my dir', 'devbox.example.com'),
    )

    bad_cases: tuple[tuple[str, bool], ...] = (
        ('', False),
        ('/run/user/1000\n', False),
        ('DIR=relative/path\n', False),
        ('DIR=\n', False),
        ('DIR=/run/user/1000\n', True),
        ('HOST=devbox\nDIR=/run/user/1000\n', True),
        ('DIR=/run/user/1000\nNOTHOST=devbox\n', True),
        ('DIR=/run/user/1000\nHOST=\n', True),
        ('DIR=/run/user/1000\nHOST=   \n', True),
    )
    for raw_output, expect_host in bad_cases:
      with self.subTest(raw_output=raw_output, expect_host=expect_host):
        with self.assertRaises(RuntimeError):
          wprs._parse_remote_attach_output(raw_output, expect_host=expect_host)

  def test_parse_remote_attach_output_tolerates_stdout_noise_and_multiline_text(
      self,
  ) -> None:
    self.assertEqual(
        wprs._parse_remote_attach_output(
            'Welcome banner\nWarning line 2\nDIR=/run/user/1000\n',
            expect_host=False,
        ),
        ('/run/user/1000', None),
    )
    self.assertEqual(
        wprs._parse_remote_attach_output(
            'DIR=/tmp/a\nError:\nline 2\n\n', expect_host=False
        ),
        ('/tmp/a', None),
    )
    self.assertEqual(
        wprs._parse_remote_attach_output(
            'banner\nDIR=/tmp/a\nHOST=stale\nHOST=real\ntrailing warning\n',
            expect_host=True,
        ),
        ('/tmp/a', 'real'),
    )

  def test_prepare_remote_attach_local_destination_never_calls_ssh(
      self,
  ) -> None:
    args = self.parse_args(['localhost', 'attach'])
    self.assertEqual(wprs.prepare_remote_attach(args), self.runtime_dir)
    self.assertEqual(self._mock_run.mock_calls, [])


class TitlePrefixTest(_WprsTestCase):

  def test_title_prefix_literal(self) -> None:
    mock_remote = self.enter_context(
        mock.patch.object(wprs, 'run_remote_command_with_stdout', autospec=True)
    )
    args = self.parse_args(['--title-prefix=devbox', 'myhost', 'attach'])
    self.assertEqual(wprs.get_title_prefix(args), ['--title-prefix=devbox: '])
    self.assertEqual(mock_remote.mock_calls, [])

  def test_title_prefix_hostname_runs_hostname_s(self) -> None:
    mock_remote = self.enter_context(
        mock.patch.object(
            wprs,
            'run_remote_command_with_stdout',
            autospec=True,
            return_value='shortbox',
        )
    )
    args = self.parse_args(['--title-prefix-hostname=true', 'myhost', 'attach'])
    self.assertEqual(
        wprs.get_title_prefix(args), ['--title-prefix=shortbox: ']
    )
    self.assertEqual(
        mock_remote.mock_calls, [mock.call(args, ['hostname', '-s'])]
    )

  def test_title_prefix_fqdn_runs_hostname_f(self) -> None:
    mock_remote = self.enter_context(
        mock.patch.object(
            wprs,
            'run_remote_command_with_stdout',
            autospec=True,
            return_value='shortbox.example.com',
        )
    )
    args = self.parse_args(['--title-prefix-fqdn=true', 'myhost', 'attach'])
    self.assertEqual(
        wprs.get_title_prefix(args), ['--title-prefix=shortbox.example.com: ']
    )
    self.assertEqual(
        mock_remote.mock_calls, [mock.call(args, ['hostname', '-f'])]
    )

  def test_title_prefix_default_empty(self) -> None:
    args = self.parse_args(['myhost', 'attach'])
    self.assertEqual(wprs.get_title_prefix(args), [])

  def test_title_prefix_caches_per_flag_and_clears_on_clear_caches(
      self,
  ) -> None:
    mock_remote = self.enter_context(
        mock.patch.object(
            wprs,
            'run_remote_command_with_stdout',
            autospec=True,
            side_effect=['shortbox', 'shortbox.example.com', 'newbox'],
        )
    )
    short_args = self.parse_args(
        ['--title-prefix-hostname=true', 'myhost', 'attach']
    )
    fqdn_args = self.parse_args(['--title-prefix-fqdn=true', 'myhost', 'attach'])

    self.assertEqual(
        wprs.get_title_prefix(short_args), ['--title-prefix=shortbox: ']
    )
    self.assertEqual(
        wprs.get_title_prefix(short_args), ['--title-prefix=shortbox: ']
    )
    self.assertEqual(
        wprs.get_title_prefix(fqdn_args),
        ['--title-prefix=shortbox.example.com: '],
    )
    wprs.clear_caches()
    self.assertEqual(
        wprs.get_title_prefix(short_args), ['--title-prefix=newbox: ']
    )
    self.assertEqual(
        mock_remote.mock_calls,
        [
            mock.call(short_args, ['hostname', '-s']),
            mock.call(fqdn_args, ['hostname', '-f']),
            mock.call(short_args, ['hostname', '-s']),
        ],
    )


class ExceptionHandlerAndMainTest(_WprsTestCase):

  def test_exception_handler_safe_before_main_runs(self) -> None:
    mock_orig = self.enter_context(
        mock.patch.object(wprs, 'original_excepthook', autospec=True)
    )
    self.enter_context(
        mock.patch.object(wprs, '_print_stacktrace', True)
    )
    err = ValueError('Boom.')
    wprs.exception_handler(ValueError, err, None)
    self.assertEqual(mock_orig.mock_calls, [mock.call(ValueError, err, None)])

  def test_main_sets_print_stacktrace_false_and_writes_to_stderr(self) -> None:
    mock_orig = self.enter_context(
        mock.patch.object(wprs, 'original_excepthook', autospec=True)
    )
    self.enter_context(mock.patch.object(wprs, 'detach', autospec=True))
    self.enter_context(mock.patch.object(wprs, '_print_stacktrace', True))

    rc = wprs.main(['--print-stacktrace=false', 'myhost', 'detach'])
    self.assertEqual(rc, 0)

    stderr_buf = io.StringIO()
    self.enter_context(mock.patch.object(sys, 'stderr', stderr_buf))
    wprs.exception_handler(RuntimeError, RuntimeError('Something failed.'), None)

    self.assertEqual(mock_orig.mock_calls, [])
    self.assertEqual(stderr_buf.getvalue(), 'RuntimeError: Something failed.\n')

  def test_main_sets_print_stacktrace_true_and_delegates(self) -> None:
    mock_orig = self.enter_context(
        mock.patch.object(wprs, 'original_excepthook', autospec=True)
    )
    self.enter_context(mock.patch.object(wprs, 'detach', autospec=True))
    self.enter_context(mock.patch.object(wprs, '_print_stacktrace', False))

    rc = wprs.main(['--print-stacktrace=true', 'myhost', 'detach'])
    self.assertEqual(rc, 0)

    err = RuntimeError('Debug failure.')
    wprs.exception_handler(RuntimeError, err, None)
    self.assertEqual(mock_orig.mock_calls, [mock.call(RuntimeError, err, None)])

  def test_main_propagates_run_exit_code(self) -> None:
    self.enter_context(mock.patch.object(wprs, 'attach', autospec=True))
    self.enter_context(
        mock.patch.object(
            wprs, 'start_remote_command', autospec=True, return_value=42
        )
    )
    rc = wprs.main(['myhost', 'run', 'false'])
    self.assertEqual(rc, 42)


class StartRemoteCommandAndQuotingTest(_WprsTestCase):

  def test_start_remote_command_exports_env_quotes_args_and_propagates_rc(
      self,
  ) -> None:
    remote_dir = self.enter_context(tempfile.TemporaryDirectory())
    keepalive = (
        '-o',
        'ServerAliveInterval=15',
        '-o',
        'ServerAliveCountMax=3',
        '-o',
        'TCPKeepAlive=yes',
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'ssh_keepalive_args', autospec=True, return_value=keepalive
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'remote_socket_dir', autospec=True, return_value=remote_dir
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs.secrets, 'token_hex', autospec=True, return_value='0123456789abcdef'
        )
    )

    captured_ssh_cmds: list[list[str]] = []
    real_popen = subprocess.Popen
    clean_remote_env = {
        k: v for k, v in os.environ.items() if k != 'PULSE_SERVER'
    }

    def fake_popen(
        cmd: list[str], **_kwargs: object
    ) -> subprocess.Popen[bytes]:
      captured_ssh_cmds.append(cmd)
      return real_popen(['sh', '-c', cmd[-1]], env=clean_remote_env)

    self.enter_context(
        mock.patch.object(subprocess, 'Popen', autospec=True, side_effect=fake_popen)
    )

    args = self.parse_args([
        '--additional-command-env-vars',
        "CUSTOM_VAR='value with spaces' OTHER=1",
        'myhost',
        'run',
        '--',
        'sh',
        '-c',
        (
            'printf "%s|%s|%s|%s|%s|%s|%s\\n"'
            ' "$XDG_RUNTIME_DIR" "$WAYLAND_DISPLAY" "$DISPLAY"'
            ' "${PULSE_SERVER-UNSET}" "$CUSTOM_VAR" "$OTHER" "$1" > "$2";'
            ' exit 37'
        ),
        '_',
        'hello world; $HOME',
        os.path.join(remote_dir, 'out.txt'),
    ])
    rc = wprs.start_remote_command(args, wprs.Capabilities(xwayland=True))

    self.assertEqual(rc, 37)
    self.assertEqual(len(captured_ssh_cmds), 1)
    ssh_cmd = captured_ssh_cmds[0]
    self.assertEqual(
        ssh_cmd[:-1],
        wprs.ssh_common_args(persist=False) + list(keepalive) + ['--', 'myhost'],
    )
    self.assertNotIn('PULSE_SERVER=', ssh_cmd[-1])

    with open(os.path.join(remote_dir, 'out.txt'), 'r', encoding='utf-8') as f:
      output = f.read().strip()

    self.assertEqual(
        output,
        f'{remote_dir}|wprs-0|:100|UNSET'
        '|value with spaces|1|hello world; $HOME',
    )
    expected_pidfile = f'{remote_dir}/wprs-cmd-0123456789abcdef.pid'
    self.assertFalse(os.path.exists(expected_pidfile))

  def test_start_remote_command_ctrl_c_sends_sigint_and_exits_130(
      self,
  ) -> None:
    self.enter_context(
        mock.patch.object(
            wprs, 'ssh_keepalive_args', autospec=True, return_value=()
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'remote_socket_dir', autospec=True, return_value='/run/user/42'
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs.secrets, 'token_hex', autospec=True, return_value='deadbeef00112233'
        )
    )
    fake_proc = mock.create_autospec(subprocess.Popen, instance=True)
    fake_proc.wait.side_effect = [KeyboardInterrupt(), 130]
    mock_popen = self.enter_context(
        mock.patch.object(
            subprocess, 'Popen', autospec=True, return_value=fake_proc
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(args=['ssh'], returncode=0),
        )
    )

    args = self.parse_args(['myhost', 'run', 'sleep', '60'])
    rc = wprs.start_remote_command(args, wprs.Capabilities(xwayland=False))

    self.assertEqual(rc, 130)
    expected_pidfile = '/run/user/42/wprs-cmd-deadbeef00112233.pid'
    popen_cmd = mock_popen.call_args.args[0]
    self.assertIn(expected_pidfile, popen_cmd[-1])

    self.assertEqual(len(mock_run.mock_calls), 1)
    sigint_cmd = mock_run.call_args.args[0]
    self.assertEqual(
        sigint_cmd[:-1], wprs.ssh_common_args(persist=False) + ['--', 'myhost']
    )
    self.assertIn('kill -INT', sigint_cmd[-1])
    self.assertIn(expected_pidfile, sigint_cmd[-1])
    self.assertEqual(mock_run.call_args.kwargs['timeout'], 5)
    self.assertEqual(
        fake_proc.wait.mock_calls, [mock.call(), mock.call(timeout=3)]
    )
    self.assertEqual(fake_proc.terminate.mock_calls, [])

  def test_start_remote_command_ctrl_c_escalates_to_sigterm_and_kill_on_timeout(
      self,
  ) -> None:
    self.enter_context(
        mock.patch.object(
            wprs, 'ssh_keepalive_args', autospec=True, return_value=()
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'remote_socket_dir', autospec=True, return_value='/run/user/42'
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs.secrets, 'token_hex', autospec=True, return_value='cafebabe44556677'
        )
    )
    fake_proc = mock.create_autospec(subprocess.Popen, instance=True)
    fake_proc.wait.side_effect = [
        KeyboardInterrupt(),
        subprocess.TimeoutExpired(cmd='ssh', timeout=3),
        subprocess.TimeoutExpired(cmd='ssh', timeout=1),
        -9,
    ]
    self.enter_context(
        mock.patch.object(
            subprocess, 'Popen', autospec=True, return_value=fake_proc
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(args=['ssh'], returncode=0),
        )
    )

    args = self.parse_args(['myhost', 'run', 'stubborn-app'])
    rc = wprs.start_remote_command(args, wprs.Capabilities(xwayland=False))

    self.assertEqual(rc, 130)
    expected_pidfile = '/run/user/42/wprs-cmd-cafebabe44556677.pid'
    self.assertEqual(len(mock_run.mock_calls), 2)
    sigint_cmd = mock_run.mock_calls[0].args[0]
    sigterm_cmd = mock_run.mock_calls[1].args[0]
    self.assertIn('kill -INT', sigint_cmd[-1])
    self.assertIn(expected_pidfile, sigint_cmd[-1])
    self.assertIn('kill -TERM', sigterm_cmd[-1])
    self.assertIn('rm -f "$1"', sigterm_cmd[-1])
    self.assertIn(expected_pidfile, sigterm_cmd[-1])
    self.assertEqual(fake_proc.terminate.mock_calls, [mock.call()])
    self.assertEqual(fake_proc.kill.mock_calls, [mock.call()])
    self.assertEqual(
        fake_proc.wait.mock_calls,
        [mock.call(), mock.call(timeout=3), mock.call(timeout=1), mock.call()],
    )

  def test_start_remote_command_real_posix_shell_sigint_terminates_child(
      self,
  ) -> None:
    remote_dir = self.enter_context(tempfile.TemporaryDirectory())
    self.enter_context(
        mock.patch.object(
            wprs, 'ssh_keepalive_args', autospec=True, return_value=()
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'remote_socket_dir', autospec=True, return_value=remote_dir
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs.secrets, 'token_hex', autospec=True, return_value='1122334455667788'
        )
    )
    expected_pidfile = f'{remote_dir}/wprs-cmd-1122334455667788.pid'

    real_procs: list[subprocess.Popen[bytes]] = []
    real_popen = subprocess.Popen

    class _InterruptOnFirstWait:
      """Wraps a real Popen and raises KeyboardInterrupt once pidfile exists."""

      def __init__(self, inner: subprocess.Popen[bytes]) -> None:
        self._inner = inner
        self._interrupted = False

      def wait(self, timeout: float | None = None) -> int:
        if not self._interrupted:
          self._interrupted = True
          deadline = time.monotonic() + 3.0
          while time.monotonic() < deadline:
            if os.path.exists(expected_pidfile):
              with open(expected_pidfile, 'r', encoding='utf-8') as f:
                if f.read().strip():
                  raise KeyboardInterrupt()

            time.sleep(0.02)

          raise AssertionError('Timed out waiting for remote pidfile.')

        return self._inner.wait(timeout=timeout)

      def terminate(self) -> None:
        self._inner.terminate()

      def kill(self) -> None:
        self._inner.kill()

    def cleanup_proc(proc: subprocess.Popen[bytes]) -> None:
      if proc.poll() is None:
        proc.kill()
        proc.wait()

    def fake_popen(
        cmd: list[str], **_kwargs: object
    ) -> _InterruptOnFirstWait:
      proc = real_popen(['sh', '-c', cmd[-1]])
      real_procs.append(proc)
      self.addCleanup(cleanup_proc, proc)
      return _InterruptOnFirstWait(proc)

    def fake_run(
        cmd: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[bytes]:
      sig_proc = real_popen(['sh', '-c', cmd[-1]])
      sig_rc = sig_proc.wait(timeout=5)
      return subprocess.CompletedProcess(args=cmd, returncode=sig_rc)

    self.enter_context(
        mock.patch.object(subprocess, 'Popen', autospec=True, side_effect=fake_popen)
    )
    self.enter_context(
        mock.patch.object(subprocess, 'run', autospec=True, side_effect=fake_run)
    )

    args = self.parse_args(['myhost', 'run', 'sleep', '30'])
    rc = wprs.start_remote_command(args, wprs.Capabilities(xwayland=False))

    self.assertEqual(rc, 130)
    self.assertEqual(len(real_procs), 1)
    self.assertEqual(real_procs[0].poll(), 130)
    self.assertFalse(os.path.exists(expected_pidfile))

  def test_forward_sockets_combines_wprs_and_audiofwd_in_single_ssh_call(
      self,
  ) -> None:
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value='deadbeef',
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'remote_socket_dir', autospec=True, return_value='/tmp/my dir'
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(args=['ssh'], returncode=0),
        )
    )

    args = self.parse_args(['myhost', 'attach'])
    wprs.forward_sockets(args)

    self.assertEqual(
        mock_run.mock_calls,
        [
            mock.call(
                wprs.ssh_common_args(persist=False)
                + [
                    '-O',
                    'forward',
                    '-L',
                    f'{wprs.get_wprs_socket_path(args)}:/tmp/my dir/wprs.sock',
                    '-L',
                    f'{wprs.get_audiofwd_socket_path(args)}:/tmp/my dir/audiofwd.sock',
                    '--',
                    'myhost',
                ],
                env=os.environ,
                check=True,
                timeout=wprs._SSH_MUX_TIMEOUT_S,
            )
        ],
    )

  def test_forward_sockets_without_audio_forwarding_forwards_only_wprs_socket(
      self,
  ) -> None:
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value='deadbeef',
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'remote_socket_dir', autospec=True, return_value='/run/user/7'
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(args=['ssh'], returncode=0),
        )
    )

    args = self.parse_args(['--audio-forwarding=false', 'myhost', 'attach'])
    wprs.forward_sockets(args)

    self.assertEqual(
        mock_run.mock_calls,
        [
            mock.call(
                wprs.ssh_common_args(persist=False)
                + [
                    '-O',
                    'forward',
                    '-L',
                    f'{wprs.get_wprs_socket_path(args)}:/run/user/7/wprs.sock',
                    '--',
                    'myhost',
                ],
                env=os.environ,
                check=True,
                timeout=wprs._SSH_MUX_TIMEOUT_S,
            )
        ],
    )

  def test_cancel_socket_forwards_sends_cancel_for_wprs_and_audiofwd(
      self,
  ) -> None:
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value='deadbeef',
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'remote_socket_dir', autospec=True, return_value='/run/user/7'
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(args=['ssh'], returncode=0),
        )
    )

    args = self.parse_args(['myhost', 'attach'])
    wprs.cancel_socket_forwards(args)

    self.assertEqual(
        mock_run.mock_calls,
        [
            mock.call(
                wprs.ssh_common_args(persist=False)
                + [
                    '-O', 'cancel',
                    '-L', f'{wprs.get_wprs_socket_path(args)}:/run/user/7/wprs.sock',
                    '-L', f'{wprs.get_audiofwd_socket_path(args)}:/run/user/7/audiofwd.sock',
                    '--', 'myhost',
                ],
                env=os.environ,
                timeout=wprs._SSH_MUX_TIMEOUT_S,
            )
        ],
    )


class AttachAndRetryTest(_WprsTestCase):

  def test_wait_for_ssh_tunnel_polls_until_ready(self) -> None:
    mock_check = self.enter_context(
        mock.patch.object(
            wprs,
            'check_ssh_tunnel',
            autospec=True,
            side_effect=[False, False, True],
        )
    )
    mock_sleep = self.enter_context(
        mock.patch.object(time, 'sleep', autospec=True)
    )
    self.enter_context(
        mock.patch.object(
            time,
            'monotonic',
            autospec=True,
            side_effect=[10.0, 10.1, 10.2],
        )
    )

    args = self.parse_args(['myhost', 'attach'])
    wprs.wait_for_ssh_tunnel(args, timeout_s=5.0, poll_interval_s=0.1)

    self.assertEqual(
        mock_check.mock_calls, [mock.call(args), mock.call(args), mock.call(args)]
    )
    self.assertEqual(mock_sleep.mock_calls, [mock.call(0.1), mock.call(0.1)])

  def test_wait_for_ssh_tunnel_raises_timeout_error(self) -> None:
    self.enter_context(
        mock.patch.object(
            wprs, 'check_ssh_tunnel', autospec=True, return_value=False
        )
    )
    mock_sleep = self.enter_context(
        mock.patch.object(time, 'sleep', autospec=True)
    )
    self.enter_context(
        mock.patch.object(
            time, 'monotonic', autospec=True, side_effect=[0.0, 0.1, 5.0]
        )
    )

    args = self.parse_args(['myhost', 'attach'])
    with self.assertRaisesRegex(
        TimeoutError,
        re.escape('Timed out after 5s waiting for SSH tunnel to myhost.'),
    ):
      wprs.wait_for_ssh_tunnel(args, timeout_s=5.0, poll_interval_s=0.1)

    self.assertEqual(mock_sleep.mock_calls, [mock.call(0.1)])

  def test_attach_unlinks_stale_wprs_socket_preserves_control_socket_and_waits(
      self,
  ) -> None:
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value='hash1',
        )
    )
    args = self.parse_args(['myhost', 'attach'])
    wprs_sock = wprs.get_wprs_socket_path(args)
    audio_sock = wprs.get_audiofwd_socket_path(args)
    ctrl_sock = wprs.get_wprs_control_socket_path(args)
    for sock_path in (wprs_sock, audio_sock, ctrl_sock):
      with open(sock_path, 'w', encoding='utf-8') as f:
        f.write('')

    events: list[str] = []

    def record_start(_args: argparse.Namespace) -> None:
      # Stale forwarded sockets must be removed before tunnel start, while
      # wprsc's local control socket must stay untouched by SSH tunnel setup.
      self.assertFalse(os.path.exists(wprs_sock))
      self.assertFalse(os.path.exists(audio_sock))
      self.assertTrue(os.path.exists(ctrl_sock))
      events.append('start_ssh_tunnel')

    self.enter_context(
        mock.patch.object(
            wprs, 'check_ssh_tunnel', autospec=True, return_value=False
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'start_ssh_tunnel', autospec=True, side_effect=record_start
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'wait_for_ssh_tunnel',
            autospec=True,
            side_effect=lambda _args: events.append('wait_for_ssh_tunnel'),
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'prepare_remote_attach',
            autospec=True,
            side_effect=lambda _args: events.append('prepare_remote_attach')
            or '/run/user/1000',
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'forward_sockets',
            autospec=True,
            side_effect=lambda _args: events.append('forward_sockets'),
        )
    )
    expected_caps = wprs.Capabilities(xwayland=True)
    self.enter_context(
        mock.patch.object(
            wprs, 'maybe_start_wprsc', autospec=True, return_value=expected_caps
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, '_validate_required_helper_binaries', autospec=True
        )
    )
    mock_start_audio = self.enter_context(
        mock.patch.object(
            wprs,
            'maybe_start_audiofwd',
            autospec=True,
            side_effect=lambda _args: events.append('maybe_start_audiofwd'),
        )
    )

    caps = wprs.attach(args)

    self.assertEqual(caps, expected_caps)
    self.assertEqual(mock_start_audio.mock_calls, [mock.call(args)])
    self.assertEqual(
        events,
        [
            'start_ssh_tunnel',
            'wait_for_ssh_tunnel',
            'prepare_remote_attach',
            'forward_sockets',
            'maybe_start_audiofwd',
        ],
    )

  def test_attach_retries_forward_without_detach_when_tunnel_healthy(
      self,
  ) -> None:
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value='hash2',
        )
    )
    args = self.parse_args(['myhost', 'attach'])
    wprs_sock = wprs.get_wprs_socket_path(args)
    audio_sock = wprs.get_audiofwd_socket_path(args)
    ctrl_sock = wprs.get_wprs_control_socket_path(args)
    for sock_path in (wprs_sock, audio_sock, ctrl_sock):
      with open(sock_path, 'w', encoding='utf-8') as f:
        f.write('')

    self.enter_context(
        mock.patch.object(
            wprs, 'check_ssh_tunnel', autospec=True, return_value=True
        )
    )
    mock_sleep = self.enter_context(
        mock.patch.object(time, 'sleep', autospec=True)
    )
    mock_prepare = self.enter_context(
        mock.patch.object(
            wprs,
            'prepare_remote_attach',
            autospec=True,
            return_value='/run/user/1000',
        )
    )
    mock_cancel = self.enter_context(
        mock.patch.object(wprs, 'cancel_socket_forwards', autospec=True)
    )
    forward_audio_exists: list[bool] = []

    def fake_forward(_a: argparse.Namespace) -> None:
      forward_audio_exists.append(os.path.exists(audio_sock))
      if len(forward_audio_exists) == 1:
        raise subprocess.CalledProcessError(255, ['ssh'])

    mock_forward = self.enter_context(
        mock.patch.object(
            wprs, 'forward_sockets', autospec=True, side_effect=fake_forward
        )
    )
    mock_detach = self.enter_context(
        mock.patch.object(wprs, 'detach', autospec=True)
    )
    mock_start = self.enter_context(
        mock.patch.object(wprs, 'start_ssh_tunnel', autospec=True)
    )
    expected_caps = wprs.Capabilities(xwayland=True)
    self.enter_context(
        mock.patch.object(
            wprs, 'maybe_start_wprsc', autospec=True, return_value=expected_caps
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, '_validate_required_helper_binaries', autospec=True
        )
    )
    mock_start_audio = self.enter_context(
        mock.patch.object(wprs, 'maybe_start_audiofwd', autospec=True)
    )

    caps = wprs.attach(args)

    self.assertEqual(caps, expected_caps)
    # Preserved on healthy tunnel first attempt; unlinked on retry after cancel.
    self.assertEqual(forward_audio_exists, [True, False])
    self.assertFalse(os.path.exists(wprs_sock))
    self.assertFalse(os.path.exists(audio_sock))
    self.assertTrue(os.path.exists(ctrl_sock))
    self.assertEqual(mock_sleep.mock_calls, [mock.call(0.25)])
    self.assertEqual(mock_prepare.mock_calls, [mock.call(args)])
    self.assertEqual(mock_cancel.mock_calls, [mock.call(args)])
    self.assertEqual(
        mock_forward.mock_calls, [mock.call(args), mock.call(args)]
    )
    self.assertEqual(mock_start_audio.mock_calls, [mock.call(args)])
    self.assertEqual(mock_detach.mock_calls, [])
    self.assertEqual(mock_start.mock_calls, [])

    # With --audio-forwarding=false, retry leaves audiofwd.sock untouched and
    # does not start audiofwd.
    with open(audio_sock, 'w', encoding='utf-8') as f:
      f.write('')

    mock_start_audio.reset_mock()
    mock_forward.side_effect = [
        subprocess.CalledProcessError(255, ['ssh']),
        None,
    ]
    args_no_audio = self.parse_args(
        ['--audio-forwarding=false', 'myhost', 'attach']
    )
    wprs.attach(args_no_audio)
    self.assertTrue(os.path.exists(audio_sock))
    self.assertEqual(mock_start_audio.mock_calls, [])

  def test_attach_falls_back_to_full_detach_and_restart_when_retry_fails(
      self,
  ) -> None:
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value='hash3',
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'check_ssh_tunnel', autospec=True, return_value=True
        )
    )
    self.enter_context(mock.patch.object(time, 'sleep', autospec=True))
    mock_prepare = self.enter_context(
        mock.patch.object(
            wprs,
            'prepare_remote_attach',
            autospec=True,
            return_value='/run/user/1000',
        )
    )
    mock_cancel = self.enter_context(
        mock.patch.object(wprs, 'cancel_socket_forwards', autospec=True)
    )
    mock_forward = self.enter_context(
        mock.patch.object(
            wprs,
            'forward_sockets',
            autospec=True,
            side_effect=[
                subprocess.CalledProcessError(255, ['ssh']),
                subprocess.CalledProcessError(255, ['ssh']),
                None,
            ],
        )
    )
    mock_detach = self.enter_context(
        mock.patch.object(wprs, 'detach', autospec=True)
    )
    mock_start = self.enter_context(
        mock.patch.object(wprs, 'start_ssh_tunnel', autospec=True)
    )
    mock_wait = self.enter_context(
        mock.patch.object(wprs, 'wait_for_ssh_tunnel', autospec=True)
    )
    expected_caps = wprs.Capabilities(xwayland=False)
    self.enter_context(
        mock.patch.object(
            wprs, 'maybe_start_wprsc', autospec=True, return_value=expected_caps
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, '_validate_required_helper_binaries', autospec=True
        )
    )
    mock_start_audio = self.enter_context(
        mock.patch.object(wprs, 'maybe_start_audiofwd', autospec=True)
    )

    args = self.parse_args(['myhost', 'attach'])
    caps = wprs.attach(args)

    self.assertEqual(caps, expected_caps)
    self.assertEqual(mock_cancel.mock_calls, [mock.call(args)])
    self.assertEqual(mock_detach.mock_calls, [mock.call(args)])
    self.assertEqual(mock_start.mock_calls, [mock.call(args)])
    self.assertEqual(mock_wait.mock_calls, [mock.call(args)])
    self.assertEqual(
        mock_prepare.mock_calls, [mock.call(args), mock.call(args)]
    )
    self.assertEqual(
        mock_forward.mock_calls,
        [mock.call(args), mock.call(args), mock.call(args)],
    )
    self.assertEqual(mock_start_audio.mock_calls, [mock.call(args)])

  def test_attach_skips_cancel_when_tunnel_died_during_forward(self) -> None:
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value='hash4',
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'check_ssh_tunnel',
            autospec=True,
            side_effect=[True, False],
        )
    )
    mock_prepare = self.enter_context(
        mock.patch.object(
            wprs,
            'prepare_remote_attach',
            autospec=True,
            return_value='/run/user/1000',
        )
    )
    mock_cancel = self.enter_context(
        mock.patch.object(wprs, 'cancel_socket_forwards', autospec=True)
    )
    mock_forward = self.enter_context(
        mock.patch.object(
            wprs,
            'forward_sockets',
            autospec=True,
            side_effect=[subprocess.CalledProcessError(255, ['ssh']), None],
        )
    )
    mock_detach = self.enter_context(
        mock.patch.object(wprs, 'detach', autospec=True)
    )
    mock_start = self.enter_context(
        mock.patch.object(wprs, 'start_ssh_tunnel', autospec=True)
    )
    mock_wait = self.enter_context(
        mock.patch.object(wprs, 'wait_for_ssh_tunnel', autospec=True)
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'maybe_start_wprsc', autospec=True, return_value=None
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, '_validate_required_helper_binaries', autospec=True
        )
    )
    mock_start_audio = self.enter_context(
        mock.patch.object(wprs, 'maybe_start_audiofwd', autospec=True)
    )

    args = self.parse_args(['myhost', 'attach'])
    wprs.attach(args)

    self.assertEqual(mock_cancel.mock_calls, [])
    self.assertEqual(mock_detach.mock_calls, [mock.call(args)])
    self.assertEqual(mock_start.mock_calls, [mock.call(args)])
    self.assertEqual(mock_wait.mock_calls, [mock.call(args)])
    self.assertEqual(
        mock_prepare.mock_calls, [mock.call(args), mock.call(args)]
    )
    self.assertEqual(
        mock_forward.mock_calls, [mock.call(args), mock.call(args)]
    )
    self.assertEqual(mock_start_audio.mock_calls, [mock.call(args)])

  def test_attach_recovers_dead_tunnel_on_prepare_failure_and_raises_when_alive(
      self,
  ) -> None:
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value='hash5',
        )
    )
    # 1. Half-open tunnel died during prepare_remote_attach -> full restart.
    mock_check = self.enter_context(
        mock.patch.object(
            wprs,
            'check_ssh_tunnel',
            autospec=True,
            side_effect=[True, False],
        )
    )
    mock_prepare = self.enter_context(
        mock.patch.object(
            wprs,
            'prepare_remote_attach',
            autospec=True,
            side_effect=[
                subprocess.CalledProcessError(255, ['ssh']),
                '/run/user/1000',
            ],
        )
    )
    mock_forward = self.enter_context(
        mock.patch.object(wprs, 'forward_sockets', autospec=True)
    )
    mock_cancel = self.enter_context(
        mock.patch.object(wprs, 'cancel_socket_forwards', autospec=True)
    )
    mock_detach = self.enter_context(
        mock.patch.object(wprs, 'detach', autospec=True)
    )
    mock_start = self.enter_context(
        mock.patch.object(wprs, 'start_ssh_tunnel', autospec=True)
    )
    mock_wait = self.enter_context(
        mock.patch.object(wprs, 'wait_for_ssh_tunnel', autospec=True)
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'maybe_start_wprsc', autospec=True, return_value=None
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, '_validate_required_helper_binaries', autospec=True
        )
    )
    mock_start_audio = self.enter_context(
        mock.patch.object(wprs, 'maybe_start_audiofwd', autospec=True)
    )

    args = self.parse_args(['myhost', 'attach'])
    wprs.attach(args)

    self.assertEqual(mock_cancel.mock_calls, [])
    self.assertEqual(mock_detach.mock_calls, [mock.call(args)])
    self.assertEqual(mock_start.mock_calls, [mock.call(args)])
    self.assertEqual(mock_wait.mock_calls, [mock.call(args)])
    self.assertEqual(
        mock_prepare.mock_calls, [mock.call(args), mock.call(args)]
    )
    self.assertEqual(mock_forward.mock_calls, [mock.call(args)])
    self.assertEqual(mock_start_audio.mock_calls, [mock.call(args)])

    # 2. Tunnel still healthy when prepare_remote_attach fails (e.g. broken
    # `hostname -f`) -> re-raise without tearing down the healthy tunnel.
    mock_check.side_effect = [True, True]
    mock_prepare.reset_mock()
    mock_prepare.side_effect = subprocess.CalledProcessError(1, ['ssh'])
    mock_detach.reset_mock()
    mock_start.reset_mock()
    mock_forward.reset_mock()
    mock_start_audio.reset_mock()

    with self.assertRaises(subprocess.CalledProcessError):
      wprs.attach(args)

    self.assertEqual(mock_detach.mock_calls, [])
    self.assertEqual(mock_start.mock_calls, [])
    self.assertEqual(mock_forward.mock_calls, [])
    self.assertEqual(mock_start_audio.mock_calls, [])

  def test_attach_and_run_use_single_remote_setup_exec_and_single_forward(
      self,
  ) -> None:
    fake_bin_dir = self.enter_context(tempfile.TemporaryDirectory())
    fake_audiofwd = os.path.join(fake_bin_dir, 'audiofwd')
    with open(fake_audiofwd, 'w', encoding='utf-8') as f:
      f.write('#!/bin/sh\nexit 0\n')

    os.chmod(fake_audiofwd, 0o755)
    self.enter_context(
        mock.patch.object(
            socket, 'gethostname', autospec=True, return_value='localbox'
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'has_systemd_user', autospec=True, return_value=False
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'query_capabilities',
            autospec=True,
            return_value=wprs.Capabilities(xwayland=True, xwayland_display=101),
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs.secrets,
            'token_hex',
            autospec=True,
            return_value='0123456789abcdef',
        )
    )
    ssh_g_stdout = (
        'hostname remote.example.com\n'
        'port 22\n'
        'user alice\n'
        'serveraliveinterval 0\n'
        'serveralivecountmax 3\n'
        'tcpkeepalive true\n'
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            side_effect=[
                # 1. ssh -G (cached for lock hash + keepalives)
                subprocess.CompletedProcess(
                    args=['ssh'], returncode=0, stdout=ssh_g_stdout
                ),
                # 2. check_ssh_tunnel -> not running
                subprocess.CompletedProcess(args=['ssh'], returncode=255),
                # 3. start_ssh_tunnel (-f -N -T + keepalives)
                subprocess.CompletedProcess(args=['ssh'], returncode=0),
                # 4. wait_for_ssh_tunnel -> ready
                subprocess.CompletedProcess(args=['ssh'], returncode=0),
                # 5. prepare_remote_attach -> ONE remote SSH exec
                subprocess.CompletedProcess(
                    args=['ssh'],
                    returncode=0,
                    stdout='DIR=/run/user/1000\nHOST=remote.example.com\n',
                ),
                # 6. forward_sockets -> ONE ssh -O forward (-L wprs + -L audiofwd)
                subprocess.CompletedProcess(args=['ssh'], returncode=0),
            ],
        )
    )
    wprsc_proc = mock.create_autospec(subprocess.Popen, instance=True)
    wprsc_proc.pid = 4242
    audiofwd_proc = mock.create_autospec(subprocess.Popen, instance=True)
    audiofwd_proc.pid = 4243
    app_proc = mock.create_autospec(subprocess.Popen, instance=True)
    app_proc.wait.return_value = 0
    mock_popen = self.enter_context(
        mock.patch.object(
            subprocess,
            'Popen',
            autospec=True,
            side_effect=[wprsc_proc, audiofwd_proc, app_proc],
        )
    )

    args = self.parse_args([
        '--title-prefix-fqdn=true',
        f'--audiofwd-path={fake_audiofwd}',
        'myhost',
        'run',
        '--',
        'myapp',
        '--flag',
    ])
    rc = wprs.run(args)

    self.assertEqual(rc, 0)
    expected_hash = hashlib.sha256(
        'localboxremote.example.com22alice'.encode()
    ).hexdigest()
    expected_local_sock = os.path.join(
        self.runtime_dir, f'wprs_{expected_hash}.sock'
    )
    expected_audiofwd_sock = os.path.join(
        self.runtime_dir, f'audiofwd_{expected_hash}.sock'
    )
    expected_ctrl_sock = os.path.join(
        self.runtime_dir, f'wprsc-ctrl_{expected_hash}.sock'
    )
    expected_av_sync_shm = os.path.join(
        self.runtime_dir, f'wprs-av-sync_{expected_hash}.shm'
    )
    expected_keepalive = [
        '-o',
        'ServerAliveInterval=15',
        '-o',
        'ServerAliveCountMax=3',
        '-o',
        'TCPKeepAlive=yes',
    ]
    expected_prepare_cmd = shlex.join(
        ['sh', '-c', wprs._REMOTE_ATTACH_PREPARE, '_', '-f']
    )
    self.assertEqual(
        mock_run.mock_calls,
        [
            mock.call(
                wprs.ssh_common_args(persist=False) + ['-G', '--', 'myhost'],
                env=os.environ,
                check=True,
                start_new_session=True,
                capture_output=True,
                encoding='utf-8',
                errors='replace',
            ),
            mock.call(
                wprs.ssh_common_args(persist=False)
                + ['-O', 'check', '--', 'myhost'],
                env=os.environ,
                timeout=wprs._SSH_MUX_TIMEOUT_S,
            ),
            mock.call(
                wprs.ssh_common_args()
                + ['-f', '-N', '-T', '-o', 'IPQoS=af41']
                + expected_keepalive
                + ['--', 'myhost'],
                env=os.environ,
                check=True,
            ),
            mock.call(
                wprs.ssh_common_args(persist=False)
                + ['-O', 'check', '--', 'myhost'],
                env=os.environ,
                timeout=wprs._SSH_MUX_TIMEOUT_S,
            ),
            mock.call(
                wprs.ssh_common_args(persist=False)
                + expected_keepalive
                + ['--', 'myhost', expected_prepare_cmd],
                env=os.environ,
                check=True,
                stdout=subprocess.PIPE,
                encoding='utf-8',
                errors='replace',
            ),
            mock.call(
                wprs.ssh_common_args(persist=False)
                + [
                    '-O',
                    'forward',
                    '-L',
                    f'{expected_local_sock}:/run/user/1000/wprs.sock',
                    '-L',
                    f'{expected_audiofwd_sock}:/run/user/1000/audiofwd.sock',
                    '--',
                    'myhost',
                ],
                env=os.environ,
                check=True,
                timeout=wprs._SSH_MUX_TIMEOUT_S,
            ),
        ],
    )
    self.assertEqual(len(mock_popen.mock_calls), 3)
    self.assertEqual(
        mock_popen.mock_calls[0].args[0],
        [
            'wprsc',
            '--title-prefix=remote.example.com: ',
            f'--socket={expected_local_sock}',
            f'--control-socket={expected_ctrl_sock}',
            f'--av-sync-shm={expected_av_sync_shm}',
        ],
    )
    self.assertEqual(
        mock_popen.mock_calls[1].args[0],
        [
            fake_audiofwd,
            '--socket',
            expected_audiofwd_sock,
            f'--av-sync-shm={expected_av_sync_shm}',
        ],
    )
    app_ssh_cmd = mock_popen.mock_calls[2].args[0]
    self.assertEqual(
        app_ssh_cmd[:-1],
        wprs.ssh_common_args(persist=False) + expected_keepalive + ['--', 'myhost'],
    )
    self.assertIn('XDG_RUNTIME_DIR=/run/user/1000', app_ssh_cmd[-1])
    self.assertNotIn('PULSE_SERVER=', app_ssh_cmd[-1])
    self.assertIn('myapp --flag', app_ssh_cmd[-1])


class SecurityAndHardeningRegressionTest(_WprsTestCase):

  def _cleanup_private_tmp_if_created(self, prefix: str) -> None:
    path = os.path.join('/tmp', f'{prefix}-{os.getuid()}')
    if not os.path.exists(path):
      self.addCleanup(shutil.rmtree, path, True)

  def test_destination_validation_rejects_option_injection_and_control_chars(
      self,
  ) -> None:
    for bad in ('', '-oProxyCommand=id', 'host\x00name', 'host\nname', 'host\x7f'):
      with self.assertRaises(ValueError):
        wprs._validate_destination(bad)

    stderr_buf = io.StringIO()
    self.enter_context(mock.patch.object(sys, 'stderr', stderr_buf))
    with self.assertRaises(SystemExit) as ctx:
      wprs.main(['--', '-oProxyCommand=id', 'attach'])

    self.assertEqual(ctx.exception.code, 2)

  def test_every_ssh_invocation_inserts_double_dash_before_destination(
      self,
  ) -> None:
    self.enter_context(
        mock.patch.object(
            wprs, 'get_hashed_destination_params', autospec=True, return_value='h1'
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'remote_socket_dir', autospec=True, return_value='/run/user/1'
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'ssh_keepalive_args', autospec=True, return_value=()
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(
                args=['ssh'], returncode=0, stdout='DIR=/run/user/1\n'
            ),
        )
    )
    args = self.parse_args([
        '--additional-ssh-tunnel-args=-p 2222 -J bastion',
        'myhost',
        'attach',
    ])
    wprs.start_ssh_tunnel(args)
    wprs.check_ssh_tunnel(args)
    wprs.prepare_remote_attach(args)
    wprs.forward_sockets(args)
    wprs.cancel_socket_forwards(args)
    wprs.run_remote_command(args, ['true'], {})
    wprs.run_remote_command_with_stdout(args, ['hostname', '-s'])
    wprs._signal_remote_pid(args, '/run/user/1/x.pid', 'INT')
    wprs.stop_ssh_tunnel(args)

    for call in mock_run.mock_calls:
      argv = call.args[0]
      dash_idx = argv.index('--')
      self.assertEqual(argv[dash_idx + 1], 'myhost')
      self.assertIn('-p', argv[:dash_idx])
      self.assertIn('2222', argv[:dash_idx])
      self.assertIn('-J', argv[:dash_idx])
      self.assertIn('bastion', argv[:dash_idx])

  def test_local_socket_dir_fallback_uses_private_uid_dir_and_rejects_symlink(
      self,
  ) -> None:
    tmp_dir = self.enter_context(tempfile.TemporaryDirectory())
    env_patch = dict(os.environ)
    env_patch.pop('XDG_RUNTIME_DIR', None)
    env_patch['TMPDIR'] = tmp_dir
    self.enter_context(mock.patch.dict(os.environ, env_patch, clear=True))

    resolved = wprs.socket_dir()
    expected = os.path.join(tmp_dir, f'wprs-{os.getuid()}')
    self.assertEqual(resolved, expected)
    self.assertEqual(stat.S_IMODE(os.lstat(resolved).st_mode), 0o700)

    # Reject a symlinked private directory.
    os.rmdir(expected)
    target = self.enter_context(tempfile.TemporaryDirectory())
    os.symlink(target, expected)
    with self.assertRaises(OSError):
      wprs.socket_dir()

  def test_ensure_private_dir_rejects_wrong_owner(self) -> None:
    target = self.enter_context(tempfile.TemporaryDirectory())
    real_fstat = os.fstat

    def fake_fstat(fd: int) -> os.stat_result:
      st = real_fstat(fd)
      vals = list(st)
      vals[stat.ST_UID] = os.getuid() + 1
      return os.stat_result(vals)

    self.enter_context(
        mock.patch.object(os, 'fstat', autospec=True, side_effect=fake_fstat)
    )
    with self.assertRaises(PermissionError):
      wprs._ensure_private_dir(target)

  def test_hashed_socket_and_control_path_fit_sun_path_max(self) -> None:
    self._cleanup_private_tmp_if_created('wprs')
    self._cleanup_private_tmp_if_created('wprs-ssh')
    long_dir = '/tmp/' + 'r' * 45
    self.enter_context(mock.patch.dict(os.environ, {'XDG_RUNTIME_DIR': long_dir}))
    for max_len in (107, 103):
      self.enter_context(mock.patch.object(wprs, '_UNIX_SUN_PATH_MAX', max_len))
      for prefix in ('wprs', 'wprsc-ctrl', 'audiofwd', 'fidofwd', 'shellfwd'):
        sock = wprs._hashed_socket_path(prefix, 'a' * 64)
        self.assertLessEqual(len(os.fsencode(sock)), max_len)

      ctrl = wprs._ssh_control_path().replace('%C', '0' * 40) + '.' + 'x' * 16
      self.assertLessEqual(len(os.fsencode(ctrl)), max_len)

    # Very long runtime dir even falls back to a private /tmp dir for sockets.
    very_long_dir = '/tmp/' + 'x' * 90
    self.enter_context(
        mock.patch.dict(os.environ, {'XDG_RUNTIME_DIR': very_long_dir})
    )
    sock = wprs._hashed_socket_path('wprsc-ctrl', 'a' * 64)
    self.assertLessEqual(len(os.fsencode(sock)), wprs._UNIX_SUN_PATH_MAX)
    self.assertTrue(sock.startswith(f'/tmp/wprs-{os.getuid()}/'))

  def test_one_shot_ssh_helpers_disable_control_persist_and_handle_mux_timeout(
      self,
  ) -> None:
    self.enter_context(
        mock.patch.object(
            wprs, 'ssh_keepalive_args', autospec=True, return_value=()
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(
                args=['ssh'], returncode=0, stdout='box\n'
            ),
        )
    )
    self.enter_context(mock.patch.object(wprs, 'detach', autospec=True))
    args = self.parse_args(['myhost', 'restart-wprsd'])
    wprs.restart_wprsd(args)
    argv = mock_run.call_args.args[0]
    self.assertIn('ControlMaster=no', argv)
    self.assertIn('ControlPersist=no', argv)

    mock_run.side_effect = subprocess.TimeoutExpired(cmd=['ssh'], timeout=10)
    self.assertFalse(wprs.check_ssh_tunnel(args))

  def test_attach_rolls_back_newly_started_tunnel_on_failure(self) -> None:
    self.enter_context(
        mock.patch.object(
            wprs, 'get_hashed_destination_params', autospec=True, return_value='h1'
        )
    )
    self.enter_context(
        mock.patch.object(wprs, 'check_ssh_tunnel', autospec=True, return_value=False)
    )
    self.enter_context(mock.patch.object(wprs, 'start_ssh_tunnel', autospec=True))
    self.enter_context(
        mock.patch.object(
            wprs,
            'wait_for_ssh_tunnel',
            autospec=True,
            side_effect=KeyboardInterrupt(),
        )
    )
    mock_stop = self.enter_context(
        mock.patch.object(wprs, 'stop_ssh_tunnel', autospec=True)
    )
    args = self.parse_args(['--audio-forwarding=false', 'myhost', 'attach'])
    with self.assertRaises(KeyboardInterrupt):
      wprs.attach(args)

    self.assertEqual(mock_stop.mock_calls, [mock.call(args)])

  def test_build_remote_env_argv_handles_env_flags_and_equals_in_cmd(
      self,
  ) -> None:
    args = self.parse_args([
        '--additional-command-env-vars=-u DISPLAY FOO=bar WAYLAND_DISPLAY=w-2',
        'myhost',
        'run',
        'echo',
        'hi',
    ])
    argv = wprs._build_remote_env_argv(
        args,
        ['sh', '-c', 'printf "%s|%s|%s" "${DISPLAY-UNSET}" "$FOO" "$WAYLAND_DISPLAY"'],
        {'WAYLAND_DISPLAY': 'wprs-0', 'DISPLAY': ':100'},
    )
    proc = subprocess.run(
        argv,
        env={'PATH': os.environ['PATH'], 'DISPLAY': ':0'},
        capture_output=True,
        encoding='utf-8',
        errors='replace',
    )
    self.assertEqual(proc.returncode, 0, proc.stderr)
    self.assertEqual(proc.stdout, 'UNSET|bar|w-2')

    # Command containing `=` is executed instead of treated as an assignment.
    bin_dir = self.enter_context(tempfile.TemporaryDirectory())
    eq_cmd = os.path.join(bin_dir, 'a=b')
    with open(eq_cmd, 'w', encoding='utf-8') as f:
      f.write('#!/bin/sh\necho eq-ok\n')

    os.chmod(eq_cmd, 0o755)
    args_plain = self.parse_args(['myhost', 'run', eq_cmd])
    eq_argv = wprs._build_remote_env_argv(args_plain, [eq_cmd], {'FOO': '1'})
    eq_proc = subprocess.run(
        eq_argv, capture_output=True, encoding='utf-8', errors='replace'
    )
    self.assertEqual(eq_proc.returncode, 0, eq_proc.stderr)
    self.assertEqual(eq_proc.stdout.strip(), 'eq-ok')

  def test_start_remote_command_pgid_sigint_escalates_and_handles_sigterm(
      self,
  ) -> None:
    wprs_path = os.path.abspath(wprs.__file__ or '')
    for sig_name, expected_rc in (
        ('SIGINT', 130),
        ('SIGTERM', 143),
        ('SIGHUP', 129),
    ):
      case_dir = self.enter_context(tempfile.TemporaryDirectory())
      ready_file = os.path.join(case_dir, 'ready')
      fake_ssh = os.path.join(case_dir, 'fake_ssh')
      with open(fake_ssh, 'w', encoding='utf-8') as f:
        f.write(
            '#!/bin/sh\n'
            'spid=""\n'
            'trap \'exit 255\' INT\n'
            'trap \'[ -n "$spid" ] && kill "$spid" 2>/dev/null; exit 143\' TERM\n'
            'sleep 30 >/dev/null 2>&1 &\n'
            'spid=$!\n'
            f'echo ready > {shlex.quote(ready_file)}\n'
            'wait "$spid"\n'
        )

      os.chmod(fake_ssh, 0o755)
      driver = os.path.join(case_dir, 'driver.py')
      with open(driver, 'w', encoding='utf-8') as f:
        f.write(
            'import importlib.machinery, importlib.util, json, signal\n'
            'from unittest import mock\n'
            'signal.signal(signal.SIGINT, signal.default_int_handler)\n'
            'signal.signal(signal.SIGTERM, signal.SIG_DFL)\n'
            'signal.signal(signal.SIGHUP, signal.SIG_DFL)\n'
            f'loader = importlib.machinery.SourceFileLoader("w", {wprs_path!r})\n'
            'spec = importlib.util.spec_from_loader("w", loader)\n'
            'assert spec is not None\n'
            'm = importlib.util.module_from_spec(spec); loader.exec_module(m)\n'
            'sigs = []\n'
            'args = m.build_parser().parse_args(["myhost", "run", "firefox"])\n'
            'with mock.patch.object(m, "remote_socket_dir", return_value="/run/user/1000"), '
            'mock.patch.object(m, "get_x_cursor_size", return_value="24"), '
            f'mock.patch.object(m, "_ssh_command_prefix", return_value=[{fake_ssh!r}]), '
            'mock.patch.object(m, "_signal_remote_pid", '
            'side_effect=lambda _a, _p, s, *, remove_pidfile=False: sigs.append([s, remove_pidfile])):\n'
            '  rc = m.start_remote_command(args, m.Capabilities(xwayland=False))\n'
            'print(json.dumps({"rc": rc, "sigs": sigs}))\n'
        )

      proc = subprocess.Popen(
          [sys.executable, '-B', driver],
          start_new_session=True,
          stdout=subprocess.PIPE,
          stderr=subprocess.PIPE,
          encoding='utf-8',
          errors='replace',
      )

      def _cleanup(p: subprocess.Popen[str] = proc) -> None:
        if p.poll() is None:
          p.kill()
          p.wait()

      self.addCleanup(_cleanup)
      deadline = time.monotonic() + 5.0
      while not os.path.exists(ready_file) and time.monotonic() < deadline:
        time.sleep(0.02)

      self.assertTrue(os.path.exists(ready_file))
      os.killpg(proc.pid, getattr(signal, sig_name))
      stdout, stderr = proc.communicate(timeout=10)
      result = json.loads(stdout.splitlines()[-1])
      self.assertEqual(result['rc'], expected_rc, stderr)
      self.assertEqual(result['sigs'], [['INT', False], ['TERM', True]])

  def test_subprocess_text_helpers_tolerate_non_utf8_bytes_under_c_locale(
      self,
  ) -> None:
    bin_dir = self.enter_context(tempfile.TemporaryDirectory())
    fake_ssh = os.path.join(bin_dir, 'ssh')
    with open(fake_ssh, 'wb') as f:
      f.write(
          b'#!/bin/sh\n'
          b'printf "hostname host-\\377\\nport 22\\nuser alice\\n"\n'
      )

    os.chmod(fake_ssh, 0o755)
    wprs_path = os.path.abspath(wprs.__file__ or '')
    code = (
        'import importlib.machinery, importlib.util\n'
        f'loader = importlib.machinery.SourceFileLoader("w", {wprs_path!r})\n'
        'spec = importlib.util.spec_from_loader("w", loader)\n'
        'assert spec is not None\n'
        'm = importlib.util.module_from_spec(spec); loader.exec_module(m)\n'
        'args = m.build_parser().parse_args(["myhost", "attach"])\n'
        'print(len(m.get_hashed_destination_params(args)))\n'
    )
    proc = subprocess.run(
        [sys.executable, '-B', '-c', code],
        env={
            'PATH': f'{bin_dir}:{os.environ["PATH"]}',
            'XDG_RUNTIME_DIR': self.runtime_dir,
            'LANG': 'C',
            'LC_ALL': 'C',
            'PYTHONCOERCECLOCALE': '0',
        },
        capture_output=True,
        encoding='utf-8',
        errors='replace',
    )
    self.assertEqual(proc.returncode, 0, proc.stderr)
    self.assertEqual(proc.stdout.strip(), '64')

  def test_is_pid_alive_reaps_direct_child_and_checks_macos_ps_zombie(
      self,
  ) -> None:
    self.enter_context(mock.patch.object(sys, 'platform', 'darwin'))
    mock_waitpid = self.enter_context(
        mock.patch.object(os, 'waitpid', autospec=True, return_value=(7777, 0))
    )
    self.assertFalse(wprs.is_pid_alive(7777))
    self.assertEqual(mock_waitpid.mock_calls, [mock.call(7777, os.WNOHANG)])

    # Non-child zombie on macOS is caught via `ps -o stat= -p <pid>`.
    mock_waitpid.side_effect = ChildProcessError()
    self.enter_context(mock.patch.object(os, 'kill', autospec=True))
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            side_effect=[
                subprocess.CompletedProcess(args=['ps'], returncode=0, stdout='Z+\n'),
                subprocess.CompletedProcess(args=['ps'], returncode=0, stdout='S\n'),
            ],
        )
    )
    self.assertFalse(wprs.is_pid_alive(7778))
    self.assertTrue(wprs.is_pid_alive(7778))
    self.assertEqual(len(mock_run.mock_calls), 2)

  def test_stop_detached_pid_verifies_starttime_and_allows_legacy_records(
      self,
  ) -> None:
    self.assertIsNotNone(wprs._read_proc_starttime(os.getpid()))

    mock_killpg = self.enter_context(
        mock.patch.object(os, 'killpg', autospec=True)
    )
    mock_read = self.enter_context(
        mock.patch.object(
            wprs, '_read_proc_starttime', autospec=True, return_value='999999'
        )
    )
    self.enter_context(
        mock.patch.object(wprs, 'is_pid_alive', autospec=True, return_value=True)
    )
    wprs.stop_detached_pid(8888, expected_starttime='111111', kill_on_timeout=True)
    self.assertEqual(mock_killpg.mock_calls, [])

    # Start time matches for SIGTERM, then changes before SIGKILL -> skip SIGKILL.
    mock_read.side_effect = ['111111', '222222']
    self.enter_context(
        mock.patch.object(
            time, 'monotonic', autospec=True, side_effect=[0.0, 3.0]
        )
    )
    wprs.stop_detached_pid(8888, expected_starttime='111111', kill_on_timeout=True)
    self.assertEqual(mock_killpg.mock_calls, [mock.call(8888, signal.SIGTERM)])

    # Legacy JSON without proc_starttime loads cleanly with None.
    legacy = wprs.SessionRecord.from_dict({
        'version': 1,
        'destination': 'myhost',
        'destination_hash': 'a' * 64,
        'supervisor': 'detached',
        'unit_name': None,
        'pid': 8888,
        'log_file': '/tmp/w.log',
        'socket_path': '/tmp/w.sock',
        'control_socket_path': '/tmp/c.sock',
        'wprsc_cmd': ['wprsc'],
        'wprsc_env': {},
        'ssh_tunnel_args': [],
        'started_at': '2026-01-01T00:00:00Z',
    })
    self.assertIsNone(legacy.proc_starttime)

    # Mismatched start time marks detached session dead.
    mock_read.side_effect = None
    mock_read.return_value = '999999'
    legacy.proc_starttime = '111111'
    self.assertFalse(wprs.is_session_alive(legacy))

  def test_stop_session_wprsc_escalates_to_sigkill_on_timeout(self) -> None:
    rec = wprs.SessionRecord(
        version=1,
        destination='myhost',
        destination_hash='e' * 64,
        supervisor='detached',
        unit_name=None,
        pid=42424,
        log_file='/tmp/w.log',
        socket_path='/tmp/w.sock',
        control_socket_path='/tmp/c.sock',
        wprsc_cmd=['wprsc'],
        wprsc_env={},
        ssh_tunnel_args=[],
        started_at='2026-01-01T00:00:00Z',
        proc_starttime='555',
    )
    mock_stop = self.enter_context(
        mock.patch.object(wprs, 'stop_detached_pid', autospec=True)
    )
    wprs.stop_session_wprsc(rec)
    self.assertEqual(
        mock_stop.mock_calls,
        [mock.call(42424, expected_starttime='555', kill_on_timeout=True)],
    )

  def test_stop_detached_pid_escalates_to_sigkill_on_timeout(self) -> None:
    mock_killpg = self.enter_context(
        mock.patch.object(os, 'killpg', autospec=True)
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'is_pid_alive', autospec=True, side_effect=[True, False]
        )
    )
    self.enter_context(
        mock.patch.object(
            time, 'monotonic', autospec=True, side_effect=[0.0, 5.0, 5.0]
        )
    )
    wprs.stop_detached_pid(42424, timeout_s=2.0, kill_on_timeout=True)
    self.assertEqual(
        mock_killpg.mock_calls,
        [mock.call(42424, signal.SIGTERM), mock.call(42424, signal.SIGKILL)],
    )

  def test_destination_lock_serializes_concurrent_maybe_start_wprsc(
      self,
  ) -> None:
    dest_hash = 'b' * 64
    args = self.parse_args(['myhost', 'attach'])
    entered_start = threading.Event()
    release_start = threading.Event()
    starts: list[int] = []

    def fake_start(
        _args: argparse.Namespace, start_cmd: list[str], wayland_debug: bool
    ) -> object:
      starts.append(1)
      entered_start.set()
      release_start.wait(timeout=2.0)
      rec = wprs.SessionRecord(
          version=1,
          destination='myhost',
          destination_hash=dest_hash,
          supervisor='detached',
          unit_name=None,
          pid=os.getpid(),
          log_file='/tmp/w.log',
          socket_path=wprs._hashed_socket_path('wprs', dest_hash),
          control_socket_path=wprs._hashed_socket_path('wprsc-ctrl', dest_hash),
          wprsc_cmd=list(start_cmd),
          wprsc_env=wprs.wprsc_env(wayland_debug),
          ssh_tunnel_args=[],
          started_at='2026-01-01T00:00:00Z',
      )
      wprs.save_session_record(rec)
      return rec

    self.enter_context(
        mock.patch.object(
            wprs, 'get_hashed_destination_params', autospec=True, return_value=dest_hash
        )
    )
    self.enter_context(mock.patch.object(wprs, 'stop_wprsc', autospec=True))
    self.enter_context(
        mock.patch.object(wprs, 'start_wprsc', autospec=True, side_effect=fake_start)
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'query_capabilities',
            autospec=True,
            return_value=wprs.Capabilities(xwayland=False),
        )
    )
    with futures.ThreadPoolExecutor(max_workers=2) as pool:
      f1 = pool.submit(wprs.maybe_start_wprsc, args)
      self.assertTrue(entered_start.wait(timeout=2.0))
      f2 = pool.submit(wprs.maybe_start_wprsc, args)
      time.sleep(0.05)
      release_start.set()
      f1.result(timeout=5.0)
      f2.result(timeout=5.0)

    self.assertEqual(starts, [1])

    lock_path = os.path.join(wprs.sessions_dir(), f'.{dest_hash[:16]}.lock')
    self.assertEqual(stat.S_IMODE(os.lstat(lock_path).st_mode), 0o600)

  def test_detach_finds_session_with_saved_tunnel_args_and_handles_ssh_g_error(
      self,
  ) -> None:
    rec = wprs.SessionRecord(
        version=1,
        destination='removed-alias',
        destination_hash='d' * 64,
        supervisor='detached',
        unit_name=None,
        pid=999999,
        log_file='/tmp/w.log',
        socket_path=os.path.join(self.runtime_dir, 'w.sock'),
        control_socket_path=os.path.join(self.runtime_dir, 'c.sock'),
        wprsc_cmd=['wprsc'],
        wprsc_env={},
        ssh_tunnel_args=['-p', '2222'],
        started_at='2026-01-01T00:00:00Z',
    )
    session_path = wprs.save_session_record(rec)
    mock_hash = self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            side_effect=subprocess.CalledProcessError(255, ['ssh', '-G']),
        )
    )
    mock_stop_tunnel = self.enter_context(
        mock.patch.object(wprs, '_stop_ssh_tunnel_for', autospec=True)
    )
    self.enter_context(
        mock.patch.object(wprs, 'stop_session_wprsc', autospec=True)
    )
    wprs.detach(self.parse_args(['detach', 'removed-alias']))
    self.assertFalse(os.path.exists(session_path))
    self.assertEqual(
        mock_stop_tunnel.mock_calls,
        [mock.call('removed-alias', rec.socket_path, ['-p', '2222'])],
    )

    # Even with no recorded session, ssh -G failure does not crash detach().
    wprs.detach(self.parse_args(['detach', 'removed-alias']))

    # Matching unique session when ssh -G returns a different hash (missing -p 2222).
    mock_stop_tunnel.reset_mock()
    mock_hash.side_effect = None
    mock_hash.return_value = '0' * 64
    session_path_2 = wprs.save_session_record(rec)
    wprs.detach(self.parse_args(['detach', 'removed-alias']))
    self.assertFalse(os.path.exists(session_path_2))
    self.assertEqual(
        mock_stop_tunnel.mock_calls,
        [mock.call('removed-alias', rec.socket_path, ['-p', '2222'])],
    )

  def test_restart_wprsd_propagates_failure_without_detaching(self) -> None:
    self.enter_context(
        mock.patch.object(wprs, 'run_remote_command', autospec=True, return_value=5)
    )
    mock_detach = self.enter_context(
        mock.patch.object(wprs, 'detach', autospec=True)
    )
    self.assertEqual(wprs.main(['restart-wprsd', 'myhost']), 5)
    self.assertEqual(mock_detach.mock_calls, [])

  def test_systemd_env_forwards_xdg_session_id_and_rust_log(self) -> None:
    self.enter_context(
        mock.patch.dict(os.environ, {'XDG_SESSION_ID': '42', 'RUST_LOG': 'debug'})
    )
    env = wprs._systemd_wprsc_env(False)
    self.assertEqual(env['XDG_SESSION_ID'], '42')
    self.assertEqual(env['RUST_LOG'], 'debug')

  def test_response_from_json_raises_value_error_and_ignores_extra_fields(
      self,
  ) -> None:
    resp = wprs.Response.from_json('{"status":"Ok","payload":"hi","extra":1}')
    self.assertEqual(resp, wprs.Response(status='Ok', payload='hi'))
    for bad in ('[]', 'null', '{"status":1,"payload":"x"}', '{"status":"Ok"}'):
      with self.assertRaises(ValueError):
        wprs.Response.from_json(bad)

  def test_save_session_record_cleans_temp_file_on_keyboard_interrupt(
      self,
  ) -> None:
    rec = wprs.SessionRecord(
        version=1,
        destination='myhost',
        destination_hash='f' * 64,
        supervisor='detached',
        unit_name=None,
        pid=1,
        log_file=None,
        socket_path='/tmp/w.sock',
        control_socket_path='/tmp/c.sock',
        wprsc_cmd=['wprsc'],
        wprsc_env={},
        ssh_tunnel_args=[],
        started_at='2026-01-01T00:00:00Z',
    )
    self.enter_context(
        mock.patch.object(
            os, 'replace', autospec=True, side_effect=KeyboardInterrupt
        )
    )
    with self.assertRaises(KeyboardInterrupt):
      wprs.save_session_record(rec)

    leftovers = [
        name for name in os.listdir(wprs.sessions_dir()) if name.endswith('.tmp')
    ]
    self.assertEqual(leftovers, [])

  def test_detached_log_rotates_and_read_tail_lines_returns_tail(self) -> None:
    log_path = os.path.join(self.runtime_dir, 'wprsc-test.log')
    with open(log_path, 'wb') as f:
      f.write(b'x' * 64)

    wprs._rotate_log_if_needed(log_path, max_bytes=32)
    self.assertFalse(os.path.exists(log_path))
    self.assertTrue(os.path.exists(f'{log_path}.1'))

    big_log = os.path.join(self.runtime_dir, 'big.log')
    with open(big_log, 'wb') as f:
      for idx in range(500):
        f.write(f'line-{idx:04d}-'.encode() + b'a' * 80 + b'\n')

    tail = wprs._read_tail_lines(big_log, 3, chunk_size=256)
    self.assertEqual(
        [line.split('-')[1] for line in tail.splitlines()],
        ['0497', '0498', '0499'],
    )

  def test_normalize_cli_argv_preserves_subcommand_when_dest_is_subcommand(
      self,
  ) -> None:
    for subcmd in ('attach', 'detach', 'logs', 'restart-wprsd'):
      parsed = self.parse_args([subcmd, 'logs'])
      self.assertEqual(parsed.subcommands, subcmd)
      self.assertEqual(parsed.destination, 'logs')

    parsed_run = self.parse_args(['run', 'detach', 'foot'])
    self.assertEqual(parsed_run.subcommands, 'run')
    self.assertEqual(parsed_run.destination, 'detach')
    self.assertEqual(parsed_run.remote_command, 'foot')

  def test_local_wprsd_socket_dir_skips_untrusted_and_prefers_private_uid_dir(
      self,
  ) -> None:
    tmp_root = self.enter_context(tempfile.TemporaryDirectory())
    uid = os.getuid()
    run_user_dir = f'/run/user/{uid}'
    run_user_sock = os.path.join(run_user_dir, 'wprs.sock')
    real_exists = os.path.exists
    real_isdir = os.path.isdir
    self.enter_context(
        mock.patch.dict(os.environ, {'TMPDIR': tmp_root}, clear=True)
    )
    self.enter_context(
        mock.patch.object(
            os.path,
            'exists',
            autospec=True,
            side_effect=lambda p: False if p == run_user_sock else real_exists(p),
        )
    )
    self.enter_context(
        mock.patch.object(
            os.path,
            'isdir',
            autospec=True,
            side_effect=lambda p: False if p == run_user_dir else real_isdir(p),
        )
    )
    self.enter_context(
        mock.patch.object(
            getpass, 'getuser', autospec=True, return_value='alice'
        )
    )

    # Group/world-writable or symlinked legacy dir is skipped in favor of
    # private 0700 wprs-<uid>.
    alice_dir = os.path.join(tmp_root, 'alice')
    os.mkdir(alice_dir, 0o777)
    os.chmod(alice_dir, 0o777)
    alice_sock = os.path.join(alice_dir, 'wprs.sock')
    with open(alice_sock, 'w', encoding='utf-8') as f:
      f.write('')

    expected_private = os.path.join(tmp_root, f'wprs-{uid}')
    self.assertEqual(wprs.local_wprsd_socket_dir(), expected_private)
    self.assertEqual(stat.S_IMODE(os.lstat(expected_private).st_mode), 0o700)

    os.unlink(alice_sock)
    os.rmdir(alice_dir)
    decoy = self.enter_context(tempfile.TemporaryDirectory())
    with open(os.path.join(decoy, 'wprs.sock'), 'w', encoding='utf-8') as f:
      f.write('')

    os.symlink(decoy, alice_dir)
    self.assertEqual(wprs.local_wprsd_socket_dir(), expected_private)

    # Existing socket in owned wprs-<uid> takes precedence over legacy dir.
    os.unlink(alice_dir)
    os.mkdir(alice_dir, 0o700)
    os.chmod(alice_dir, 0o700)
    with open(alice_sock, 'w', encoding='utf-8') as f:
      f.write('')

    with open(
        os.path.join(expected_private, 'wprs.sock'), 'w', encoding='utf-8'
    ) as f:
      f.write('')

    self.assertEqual(wprs.local_wprsd_socket_dir(), expected_private)

  def test_prepare_local_command_handles_env_flags_and_equals_in_cmd(
      self,
  ) -> None:
    bin_dir = self.enter_context(tempfile.TemporaryDirectory())
    eq_cmd = os.path.join(bin_dir, 'a=b')
    with open(eq_cmd, 'w', encoding='utf-8') as f:
      f.write('#!/bin/sh\nprintf "%s" "${DISPLAY-UNSET}"\n')

    os.chmod(eq_cmd, 0o755)
    args = self.parse_args(
        ['--additional-command-env-vars=-u DISPLAY', 'localhost', 'run', eq_cmd]
    )
    local_cmd, local_env = wprs._prepare_local_command(
        args, [eq_cmd], {'PATH': os.environ['PATH'], 'DISPLAY': ':0'}
    )
    proc = subprocess.run(
        local_cmd,
        env=local_env,
        capture_output=True,
        encoding='utf-8',
        errors='replace',
    )
    self.assertEqual(proc.returncode, 0, proc.stderr)
    self.assertEqual(proc.stdout, 'UNSET')


class SessionRegistryAndSlugTest(_WprsTestCase):

  def _make_record(
      self,
      *,
      destination: str = 'devbox',
      destination_hash: str = '0123456789abcdef0123456789abcdef',
      supervisor: str = 'systemd',
      unit_name: str | None = 'wprs-wprsc-0123456789ab.service',
      pid: int | None = 4321,
      log_file: str | None = None,
      wprsc_cmd: list[str] | None = None,
      wprsc_env: dict[str, str] | None = None,
      ssh_tunnel_args: list[str] | None = None,
      started_at: str = '2026-12-06T23:00:00Z',
  ) -> object:
    return wprs.SessionRecord(
        version=1,
        destination=destination,
        destination_hash=destination_hash,
        supervisor=supervisor,
        unit_name=unit_name,
        pid=pid,
        log_file=log_file,
        socket_path=os.path.join(
            self.runtime_dir, f'wprs_{destination_hash}.sock'
        ),
        control_socket_path=os.path.join(
            self.runtime_dir, f'wprsc-ctrl_{destination_hash}.sock'
        ),
        wprsc_cmd=wprsc_cmd or ['wprsc'],
        wprsc_env=wprsc_env or {'WAYLAND_DEBUG': '0', 'RUST_BACKTRACE': '1'},
        ssh_tunnel_args=ssh_tunnel_args or [],
        started_at=started_at,
    )

  def test_session_slug_sanitizes_strips_truncates_and_defaults(self) -> None:
    self.assertEqual(wprs.session_slug('alice@dev.example.com'), 'alice_dev.example.com')
    self.assertEqual(wprs.session_slug('..__host/foo:22'), 'host_foo_22')
    self.assertEqual(wprs.session_slug('...///___'), 'session')
    long_dest = 'a' * 80
    self.assertEqual(wprs.session_slug(long_dest), 'a' * 48)

  def test_save_and_load_session_record_enforces_modes_and_replaces_alias(
      self,
  ) -> None:
    record1 = self._make_record(destination='alias-one')
    path1 = wprs.save_session_record(record1)

    self.assertTrue(os.path.isfile(path1))
    self.assertEqual(stat.S_IMODE(os.stat(wprs.sessions_dir()).st_mode), 0o700)
    self.assertEqual(stat.S_IMODE(os.stat(path1).st_mode), 0o600)
    self.assertEqual(wprs.load_session_file(path1), record1)
    # Atomic save must not leave behind temporary files.
    self.assertEqual(
        os.listdir(wprs.sessions_dir()), [os.path.basename(path1)]
    )

    # Saving under a new destination alias with the same hash replaces the old
    # file so `wprs list` never emits duplicate rows.
    record2 = self._make_record(destination='alias-two')
    path2 = wprs.save_session_record(record2)

    self.assertFalse(os.path.exists(path1))
    self.assertTrue(os.path.isfile(path2))
    self.assertEqual(wprs.load_all_sessions(), [(path2, record2)])

  def test_load_all_sessions_skips_corrupt_and_non_json_files(self) -> None:
    valid = self._make_record(destination='good-host')
    valid_path = wprs.save_session_record(valid)

    bad_json = os.path.join(wprs.sessions_dir(), 'corrupt.json')
    with open(bad_json, 'w', encoding='utf-8') as f:
      f.write('{not-json')

    bad_version = os.path.join(wprs.sessions_dir(), 'future.json')
    with open(bad_version, 'w', encoding='utf-8') as f:
      json.dump({'version': 99, 'supervisor': 'systemd'}, f)

    tmp_file = os.path.join(wprs.sessions_dir(), '.session-leftover.tmp')
    with open(tmp_file, 'w', encoding='utf-8') as f:
      f.write('partial')

    stderr_buf = io.StringIO()
    self.enter_context(mock.patch.object(sys, 'stderr', stderr_buf))

    loaded = wprs.load_all_sessions()

    self.assertEqual(loaded, [(valid_path, valid)])
    self.assertIn('corrupt.json', stderr_buf.getvalue())
    self.assertIn('future.json', stderr_buf.getvalue())
    self.assertNotIn('.session-leftover.tmp', stderr_buf.getvalue())


class SystemdSupervisionTest(_WprsTestCase):

  def test_has_systemd_user_accepts_running_degraded_and_starting(self) -> None:
    self.enter_context(
        mock.patch.object(
            shutil,
            'which',
            autospec=True,
            side_effect=lambda name: f'/usr/bin/{name}',
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(subprocess, 'run', autospec=True)
    )
    for state, rc in (('running\n', 0), ('degraded\n', 1), ('starting\n', 1)):
      mock_run.reset_mock()
      mock_run.return_value = subprocess.CompletedProcess(
          args=['systemctl'], returncode=rc, stdout=state
      )
      self.assertTrue(wprs.has_systemd_user())
      self.assertEqual(
          mock_run.mock_calls,
          [
              mock.call(
                  ['systemctl', '--user', 'is-system-running'],
                  env=os.environ,
                  capture_output=True,
                  encoding='utf-8',
                  errors='replace',
                  timeout=5,
              )
          ],
      )

  def test_has_systemd_user_returns_false_for_offline_missing_or_timeout(
      self,
  ) -> None:
    mock_run = self.enter_context(
        mock.patch.object(subprocess, 'run', autospec=True)
    )
    # Missing systemd-run binary must short-circuit without calling systemctl.
    mock_which = self.enter_context(
        mock.patch.object(
            shutil,
            'which',
            autospec=True,
            side_effect=lambda name: None if name == 'systemd-run' else '/bin/systemctl',
        )
    )
    self.assertFalse(wprs.has_systemd_user())
    self.assertEqual(mock_run.mock_calls, [])

    mock_which.side_effect = lambda name: f'/usr/bin/{name}'
    mock_run.return_value = subprocess.CompletedProcess(
        args=['systemctl'], returncode=1, stdout='offline\n'
    )
    self.assertFalse(wprs.has_systemd_user())

    mock_run.side_effect = subprocess.TimeoutExpired(cmd='systemctl', timeout=5)
    self.assertFalse(wprs.has_systemd_user())

  def test_start_wprsc_uses_systemd_run_and_persists_session_record(
      self,
  ) -> None:
    dest_hash = 'abcdef0123456789abcdef0123456789'
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value=dest_hash,
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'has_systemd_user', autospec=True, return_value=True
        )
    )
    clean_env = {
        'WAYLAND_DISPLAY': 'wayland-1',
        'XDG_RUNTIME_DIR': self.runtime_dir,
        'XDG_CURRENT_DESKTOP': 'sway',
        'XCURSOR_SIZE': '24',
        'PATH': '/usr/bin',
        'HOME': '/home/alice',
        'UNRELATED_SECRET': 'should-not-forward',
    }
    self.enter_context(mock.patch.dict(os.environ, clean_env, clear=True))
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            side_effect=[
                subprocess.CompletedProcess(args=['systemctl'], returncode=0),
                subprocess.CompletedProcess(
                    args=['systemctl'], returncode=3, stdout='inactive\n'
                ),
                subprocess.CompletedProcess(args=['systemd-run'], returncode=0),
                subprocess.CompletedProcess(
                    args=['systemctl'], returncode=0, stdout='9876\n'
                ),
            ],
        )
    )

    args = self.parse_args(
        ['--additional-ssh-tunnel-args=-p 2222', 'myhost', 'attach']
    )
    cmd = [
        'wprsc',
        f'--socket={wprs.get_wprs_socket_path(args)}',
        f'--control-socket={wprs.get_wprs_control_socket_path(args)}',
    ]
    record = wprs.start_wprsc(args, cmd, wayland_debug=True)

    unit_name = 'wprs-wprsc-abcdef012345.service'
    self.assertEqual(record.version, 1)
    self.assertEqual(record.destination, 'myhost')
    self.assertEqual(record.destination_hash, dest_hash)
    self.assertEqual(record.supervisor, 'systemd')
    self.assertEqual(record.unit_name, unit_name)
    self.assertEqual(record.pid, 9876)
    self.assertIsNone(record.log_file)
    self.assertEqual(record.wprsc_cmd, cmd)
    self.assertEqual(
        record.wprsc_env, {'WAYLAND_DEBUG': '1', 'RUST_BACKTRACE': '1'}
    )
    self.assertEqual(record.ssh_tunnel_args, ['-p', '2222'])
    self.assertRegex(record.started_at, r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$')

    self.assertEqual(
        mock_run.mock_calls,
        [
            mock.call(
                ['systemctl', '--user', 'reset-failed', unit_name],
                env=os.environ,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            ),
            mock.call(
                ['systemctl', '--user', 'is-active', 'graphical-session.target'],
                env=os.environ,
                capture_output=True,
                encoding='utf-8',
                errors='replace',
                timeout=5,
            ),
            mock.call(
                [
                    'systemd-run',
                    '--user',
                    f'--unit={unit_name}',
                    '--description=wprsc session for myhost',
                    '--property=CollectMode=inactive-or-failed',
                    '--property=Slice=app.slice',
                    '--property=StandardInput=null',
                    '--property=StandardOutput=journal',
                    '--property=StandardError=journal',
                    '--setenv=WAYLAND_DISPLAY=wayland-1',
                    f'--setenv=XDG_RUNTIME_DIR={self.runtime_dir}',
                    '--setenv=XDG_CURRENT_DESKTOP=sway',
                    '--setenv=XCURSOR_SIZE=24',
                    '--setenv=PATH=/usr/bin',
                    '--setenv=HOME=/home/alice',
                    '--setenv=WAYLAND_DEBUG=1',
                    '--setenv=RUST_BACKTRACE=1',
                    '--',
                    *cmd,
                ],
                env=os.environ,
                check=True,
            ),
            mock.call(
                [
                    'systemctl',
                    '--user',
                    'show',
                    '-p',
                    'MainPID',
                    '--value',
                    unit_name,
                ],
                env=os.environ,
                capture_output=True,
                encoding='utf-8',
                errors='replace',
                timeout=5,
            ),
        ],
    )

    session_path = wprs.session_file_path('myhost', dest_hash)
    self.assertEqual(wprs.load_session_file(session_path), record)

  def test_systemd_client_units_bind_part_of_graphical_session_when_active(
      self,
  ) -> None:
    dest_hash = '1234567890abcdef1234567890abcdef'
    self.enter_context(
        mock.patch.object(
            wprs, 'is_systemd_unit_active', autospec=True, return_value=True
        )
    )
    self.enter_context(
        mock.patch.object(wprs, 'stop_systemd_unit', autospec=True)
    )
    self.enter_context(
        mock.patch.object(wprs, '_reset_failed_systemd_unit', autospec=True)
    )
    self.enter_context(
        mock.patch.object(
            wprs, '_get_systemd_main_pid', autospec=True, return_value=1357
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(
                args=['systemd-run'], returncode=0
            ),
        )
    )

    args = self.parse_args(['myhost', 'attach'])
    wprs._start_systemd_wprsc(args, dest_hash, ['wprsc'], wayland_debug=False)
    wprsc_sdrun = mock_run.mock_calls[0].args[0]
    self.assertIn('--property=PartOf=graphical-session.target', wprsc_sdrun)

    wprs._start_systemd_helper(
        'myhost',
        'wprs-audiofwd-1234567890ab.service',
        ['/usr/bin/audiofwd'],
        label='audiofwd',
        binary_path='/usr/bin/audiofwd',
        install_hint='hint',
    )
    helper_sdrun = mock_run.mock_calls[1].args[0]
    self.assertIn('--property=PartOf=graphical-session.target', helper_sdrun)

  def test_is_systemd_unit_active_and_stop_wprsc_cleanup(self) -> None:
    dest_hash = 'fedcba9876543210fedcba9876543210'
    unit_name = 'wprs-wprsc-fedcba987654.service'
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value=dest_hash,
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            side_effect=[
                subprocess.CompletedProcess(
                    args=['systemctl'], returncode=0, stdout='active\n'
                ),
                subprocess.CompletedProcess(
                    args=['systemctl'], returncode=3, stdout='activating\n'
                ),
                subprocess.CompletedProcess(
                    args=['systemctl'], returncode=3, stdout='inactive\n'
                ),
                subprocess.CompletedProcess(args=['systemctl'], returncode=0),
                subprocess.CompletedProcess(args=['systemctl'], returncode=0),
            ],
        )
    )

    self.assertTrue(wprs.is_systemd_unit_active(unit_name))
    self.assertTrue(wprs.is_systemd_unit_active(unit_name))
    self.assertFalse(wprs.is_systemd_unit_active(unit_name))

    args = self.parse_args(['myhost', 'detach'])
    wprs_sock = wprs.get_wprs_socket_path(args)
    ctrl_sock = wprs.get_wprs_control_socket_path(args)
    legacy_pid = os.path.join(self.runtime_dir, f'wprsc_{dest_hash}.pid')
    for path in (wprs_sock, ctrl_sock, legacy_pid):
      with open(path, 'w', encoding='utf-8') as f:
        f.write('')

    record = wprs.SessionRecord(
        version=1,
        destination='myhost',
        destination_hash=dest_hash,
        supervisor='systemd',
        unit_name=unit_name,
        pid=1234,
        log_file=None,
        socket_path=wprs_sock,
        control_socket_path=ctrl_sock,
        wprsc_cmd=['wprsc'],
        wprsc_env={'WAYLAND_DEBUG': '0', 'RUST_BACKTRACE': '1'},
        ssh_tunnel_args=[],
        started_at='2026-12-06T23:00:00Z',
    )
    session_path = wprs.save_session_record(record)

    wprs.stop_wprsc(args)

    # stop_wprsc must remove control socket, legacy pid, and session file, while
    # leaving the SSH-owned wprs.sock intact.
    self.assertTrue(os.path.exists(wprs_sock))
    self.assertFalse(os.path.exists(ctrl_sock))
    self.assertFalse(os.path.exists(legacy_pid))
    self.assertFalse(os.path.exists(session_path))
    self.assertEqual(
        mock_run.mock_calls[3:],
        [
            mock.call(
                ['systemctl', '--user', 'stop', unit_name],
                env=os.environ,
                timeout=10,
            ),
            mock.call(
                ['systemctl', '--user', 'reset-failed', unit_name],
                env=os.environ,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            ),
        ],
    )

  def test_stop_wprsc_stops_orphaned_active_systemd_unit_without_session_file(
      self,
  ) -> None:
    dest_hash = '00112233445566778899aabbccddeeff'
    unit_name = 'wprs-wprsc-001122334455.service'
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value=dest_hash,
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'has_systemd_user', autospec=True, return_value=True
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'is_systemd_unit_active',
            autospec=True,
            side_effect=lambda u: u == unit_name,
        )
    )
    mock_stop_unit = self.enter_context(
        mock.patch.object(wprs, 'stop_systemd_unit', autospec=True)
    )

    args = self.parse_args(['myhost', 'detach'])
    ctrl_sock = wprs.get_wprs_control_socket_path(args)
    with open(ctrl_sock, 'w', encoding='utf-8') as f:
      f.write('')

    wprs.stop_wprsc(args)

    self.assertEqual(mock_stop_unit.mock_calls, [mock.call(unit_name)])
    self.assertFalse(os.path.exists(ctrl_sock))


class DetachedSupervisionTest(_WprsTestCase):

  def test_wprs_state_dir_respects_xdg_state_home_and_falls_back(self) -> None:
    self.assertEqual(wprs.wprs_state_dir(), os.path.join(self.state_dir, 'wprs'))

    self.enter_context(
        mock.patch.dict(
            os.environ,
            {'XDG_STATE_HOME': 'relative/path', 'HOME': '/home/alice'},
        )
    )
    self.assertEqual(
        wprs.wprs_state_dir(), '/home/alice/.local/state/wprs'
    )

    self.enter_context(mock.patch.dict(os.environ, {'HOME': '/home/alice'}))
    os.environ.pop('XDG_STATE_HOME', None)
    self.assertEqual(
        wprs.wprs_state_dir(), '/home/alice/.local/state/wprs'
    )

  def test_start_wprsc_detached_fallback_detaches_stdio_and_closes_log_fd(
      self,
  ) -> None:
    dest_hash = '11223344556677889900aabbccddeeff'
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value=dest_hash,
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'has_systemd_user', autospec=True, return_value=False
        )
    )

    captured: dict[str, object] = {}
    fake_proc = mock.create_autospec(subprocess.Popen, instance=True)
    fake_proc.pid = 54321

    def fake_popen(cmd: list[str], **kwargs: object) -> object:
      captured['cmd'] = cmd
      captured['kwargs'] = kwargs
      stdout_fp = kwargs['stdout']
      captured['stdout_was_open_at_spawn'] = not getattr(stdout_fp, 'closed')
      return fake_proc

    self.enter_context(
        mock.patch.object(subprocess, 'Popen', autospec=True, side_effect=fake_popen)
    )

    args = self.parse_args(['myhost', 'attach'])
    cmd = ['wprsc', f'--socket={wprs.get_wprs_socket_path(args)}']
    record = wprs.start_wprsc(args, cmd, wayland_debug=False)

    expected_log = os.path.join(self.state_dir, 'wprs', 'wprsc-112233445566.log')
    self.assertEqual(record.supervisor, 'detached')
    self.assertIsNone(record.unit_name)
    self.assertEqual(record.pid, 54321)
    self.assertEqual(record.log_file, expected_log)
    self.assertTrue(os.path.isfile(expected_log))
    self.assertEqual(
        stat.S_IMODE(os.stat(os.path.dirname(expected_log)).st_mode), 0o700
    )
    self.assertEqual(stat.S_IMODE(os.stat(expected_log).st_mode), 0o600)

    kwargs = captured['kwargs']
    assert isinstance(kwargs, dict)
    self.assertEqual(captured['cmd'], cmd)
    self.assertEqual(kwargs['stdin'], subprocess.DEVNULL)
    self.assertEqual(kwargs['stderr'], subprocess.STDOUT)
    self.assertTrue(kwargs['start_new_session'])
    self.assertTrue(kwargs['close_fds'])
    self.assertTrue(captured['stdout_was_open_at_spawn'])
    self.assertTrue(getattr(kwargs['stdout'], 'closed'))
    self.assertEqual(
        kwargs['env'],
        os.environ | {'WAYLAND_DEBUG': '0', 'RUST_BACKTRACE': '1'},
    )

  def test_is_pid_alive_handles_live_dead_permission_and_zombie(self) -> None:
    self.assertFalse(wprs.is_pid_alive(0))
    self.assertFalse(wprs.is_pid_alive(-42))
    self.assertTrue(wprs.is_pid_alive(os.getpid()))

    # Spawn a real short-lived child and inspect it as a zombie before wait().
    if sys.platform.startswith('linux') and os.path.isdir('/proc'):
      child = subprocess.Popen([sys.executable, '-c', 'pass'])
      self.addCleanup(child.wait)
      deadline = time.monotonic() + 3.0
      became_zombie = False
      while time.monotonic() < deadline:
        try:
          with open(f'/proc/{child.pid}/stat', 'r', encoding='utf-8') as f:
            stat_text = f.read()

        except OSError:
          break

        rparen = stat_text.rfind(')')
        if rparen != -1 and stat_text[rparen + 1 :].lstrip().startswith('Z'):
          became_zombie = True
          break

        time.sleep(0.01)

      self.assertTrue(became_zombie)
      self.assertFalse(wprs.is_pid_alive(child.pid))
      child.wait()
      self.assertFalse(wprs.is_pid_alive(child.pid))

    # Exercise ProcessLookupError, PermissionError, and parenthesized comm stat.
    mock_kill = self.enter_context(
        mock.patch.object(os, 'kill', autospec=True, side_effect=ProcessLookupError())
    )
    self.assertFalse(wprs.is_pid_alive(99999))
    self.assertEqual(mock_kill.mock_calls, [mock.call(99999, 0)])

    mock_kill.side_effect = PermissionError()
    self.enter_context(mock.patch.object(sys, 'platform', 'darwin'))
    self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(
                args=['ps'], returncode=0, stdout='S\n'
            ),
        )
    )
    self.assertTrue(wprs.is_pid_alive(99999))

    self.enter_context(mock.patch.object(sys, 'platform', 'linux'))
    self.enter_context(
        mock.patch.object(os.path, 'isdir', autospec=True, return_value=True)
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'open',
            mock.mock_open(read_data='99999 (my (weird) proc) Z 1 99999 0\n'),
            create=True,
        )
    )
    self.assertFalse(wprs.is_pid_alive(99999))

  def test_stop_detached_pid_uses_killpg_and_falls_back_to_kill(self) -> None:
    mock_killpg = self.enter_context(
        mock.patch.object(os, 'killpg', autospec=True)
    )
    mock_kill = self.enter_context(
        mock.patch.object(os, 'kill', autospec=True)
    )
    mock_alive = self.enter_context(
        mock.patch.object(
            wprs, 'is_pid_alive', autospec=True, side_effect=[True, False]
        )
    )
    mock_sleep = self.enter_context(
        mock.patch.object(time, 'sleep', autospec=True)
    )
    mock_monotonic = self.enter_context(
        mock.patch.object(
            time, 'monotonic', autospec=True, side_effect=[10.0, 10.01]
        )
    )

    wprs.stop_detached_pid(4444, timeout_s=2.0, poll_interval_s=0.05)

    self.assertEqual(mock_killpg.mock_calls, [mock.call(4444, signal.SIGTERM)])
    self.assertEqual(mock_kill.mock_calls, [])
    self.assertEqual(mock_alive.mock_calls, [mock.call(4444), mock.call(4444)])
    self.assertEqual(mock_sleep.mock_calls, [mock.call(0.05)])

    # Fallback to os.kill when os.killpg raises ProcessLookupError.
    mock_killpg.reset_mock()
    mock_killpg.side_effect = ProcessLookupError()
    mock_kill.reset_mock()
    mock_alive.reset_mock()
    mock_alive.side_effect = [False]
    mock_sleep.reset_mock()
    mock_monotonic.side_effect = None
    mock_monotonic.return_value = 20.0

    wprs.stop_detached_pid(5555)

    self.assertEqual(mock_killpg.mock_calls, [mock.call(5555, signal.SIGTERM)])
    self.assertEqual(mock_kill.mock_calls, [mock.call(5555, signal.SIGTERM)])
    self.assertEqual(mock_sleep.mock_calls, [])

    # Bounded wait stops once timeout_s expires even if process stays alive.
    mock_killpg.reset_mock()
    mock_killpg.side_effect = None
    mock_kill.reset_mock()
    mock_alive.reset_mock()
    mock_alive.side_effect = None
    mock_alive.return_value = True
    mock_sleep.reset_mock()
    mock_monotonic.side_effect = [0.0, 0.05, 2.0]

    wprs.stop_detached_pid(6666, timeout_s=2.0, poll_interval_s=0.05)

    self.assertEqual(mock_killpg.mock_calls, [mock.call(6666, signal.SIGTERM)])
    self.assertEqual(mock_sleep.mock_calls, [mock.call(0.05)])


class MaybeStartWprscTest(_WprsTestCase):

  def _make_session(
      self,
      args: argparse.Namespace,
      dest_hash: str,
      cmd: list[str],
      *,
      wayland_debug: bool = False,
      pid: int = 2222,
  ) -> Any:
    return wprs.SessionRecord(
        version=1,
        destination=args.destination,
        destination_hash=dest_hash,
        supervisor='systemd',
        unit_name=wprs.systemd_unit_name(dest_hash),
        pid=pid,
        log_file=None,
        socket_path=wprs.get_wprs_socket_path(args),
        control_socket_path=wprs.get_wprs_control_socket_path(args),
        wprsc_cmd=cmd,
        wprsc_env=wprs.wprsc_env(wayland_debug),
        ssh_tunnel_args=[],
        started_at='2026-12-06T23:00:00Z',
    )

  def _save_existing_session(
      self,
      args: argparse.Namespace,
      dest_hash: str,
      cmd: list[str],
      *,
      wayland_debug: bool = False,
  ) -> Any:
    record = self._make_session(
        args, dest_hash, cmd, wayland_debug=wayland_debug
    )
    wprs.save_session_record(record)
    return record

  def test_reuses_active_session_when_cmd_and_env_match(self) -> None:
    dest_hash = 'aaaa1111bbbb2222cccc3333dddd4444'
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value=dest_hash,
        )
    )
    args = self.parse_args(['myhost', 'attach'])
    cmd = [
        'wprsc',
        f'--socket={wprs.get_wprs_socket_path(args)}',
        f'--control-socket={wprs.get_wprs_control_socket_path(args)}',
        f'--av-sync-shm={wprs.get_av_sync_shm_path(args)}',
    ]
    record = self._save_existing_session(
        args, dest_hash, cmd, wayland_debug=False
    )

    self.enter_context(
        mock.patch.object(
            wprs, 'is_session_alive', autospec=True, return_value=True
        )
    )
    mock_stop = self.enter_context(
        mock.patch.object(wprs, 'stop_wprsc', autospec=True)
    )
    mock_start = self.enter_context(
        mock.patch.object(wprs, 'start_wprsc', autospec=True)
    )
    expected_caps = wprs.Capabilities(xwayland=True)
    mock_caps = self.enter_context(
        mock.patch.object(
            wprs, 'query_capabilities', autospec=True, return_value=expected_caps
        )
    )

    caps = wprs.maybe_start_wprsc(args)

    self.assertEqual(caps, expected_caps)
    self.assertEqual(mock_stop.mock_calls, [])
    self.assertEqual(mock_start.mock_calls, [])
    self.assertEqual(
        mock_caps.mock_calls, [mock.call(args, session=record)]
    )

  def test_restarts_when_cmd_changes(self) -> None:
    dest_hash = 'aaaa1111bbbb2222cccc3333dddd4444'
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value=dest_hash,
        )
    )
    old_args = self.parse_args(['myhost', 'attach'])
    old_cmd = [
        'wprsc',
        f'--socket={wprs.get_wprs_socket_path(old_args)}',
        f'--control-socket={wprs.get_wprs_control_socket_path(old_args)}',
        f'--av-sync-shm={wprs.get_av_sync_shm_path(old_args)}',
    ]
    self._save_existing_session(old_args, dest_hash, old_cmd)

    new_args = self.parse_args(['--wprsc-args=--foo', 'myhost', 'attach'])
    expected_new_cmd = [
        'wprsc',
        '--foo',
        f'--socket={wprs.get_wprs_socket_path(new_args)}',
        f'--control-socket={wprs.get_wprs_control_socket_path(new_args)}',
        f'--av-sync-shm={wprs.get_av_sync_shm_path(new_args)}',
    ]
    started_record = self._make_session(
        new_args, dest_hash, expected_new_cmd, pid=3333
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'is_session_alive', autospec=True, return_value=True
        )
    )
    mock_stop = self.enter_context(
        mock.patch.object(wprs, 'stop_wprsc', autospec=True)
    )
    mock_start = self.enter_context(
        mock.patch.object(
            wprs, 'start_wprsc', autospec=True, return_value=started_record
        )
    )
    mock_caps = self.enter_context(
        mock.patch.object(
            wprs, 'query_capabilities', autospec=True, return_value=None
        )
    )

    wprs.maybe_start_wprsc(new_args)

    self.assertEqual(mock_stop.mock_calls, [mock.call(new_args)])
    self.assertEqual(
        mock_start.mock_calls, [mock.call(new_args, expected_new_cmd, False)]
    )
    self.assertEqual(
        mock_caps.mock_calls, [mock.call(new_args, session=started_record)]
    )

  def test_restarts_when_env_changes_or_session_dead(self) -> None:
    dest_hash = 'bbbb1111cccc2222dddd3333eeee4444'
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value=dest_hash,
        )
    )
    args = self.parse_args(['--wprsc-wayland-debug=true', 'myhost', 'attach'])
    cmd = [
        'wprsc',
        f'--socket={wprs.get_wprs_socket_path(args)}',
        f'--control-socket={wprs.get_wprs_control_socket_path(args)}',
        f'--av-sync-shm={wprs.get_av_sync_shm_path(args)}',
    ]
    self._save_existing_session(args, dest_hash, cmd, wayland_debug=False)
    debug_record = self._make_session(
        args, dest_hash, cmd, wayland_debug=True, pid=4444
    )
    restarted_record = self._make_session(
        args, dest_hash, cmd, wayland_debug=False, pid=5555
    )

    mock_alive = self.enter_context(
        mock.patch.object(
            wprs, 'is_session_alive', autospec=True, return_value=True
        )
    )
    mock_stop = self.enter_context(
        mock.patch.object(wprs, 'stop_wprsc', autospec=True)
    )
    mock_start = self.enter_context(
        mock.patch.object(
            wprs,
            'start_wprsc',
            autospec=True,
            side_effect=[debug_record, restarted_record],
        )
    )
    mock_caps = self.enter_context(
        mock.patch.object(
            wprs, 'query_capabilities', autospec=True, return_value=None
        )
    )

    wprs.maybe_start_wprsc(args)
    self.assertEqual(mock_stop.mock_calls, [mock.call(args)])
    self.assertEqual(mock_start.mock_calls, [mock.call(args, cmd, True)])
    self.assertEqual(
        mock_caps.mock_calls, [mock.call(args, session=debug_record)]
    )

    # Same cmd/env, but session is dead -> must restart.
    mock_stop.reset_mock()
    mock_start.reset_mock()
    mock_caps.reset_mock()
    mock_alive.return_value = False
    args_off = self.parse_args(['myhost', 'attach'])
    wprs.maybe_start_wprsc(args_off)
    self.assertEqual(mock_stop.mock_calls, [mock.call(args_off)])
    self.assertEqual(mock_start.mock_calls, [mock.call(args_off, cmd, False)])
    self.assertEqual(
        mock_caps.mock_calls, [mock.call(args_off, session=restarted_record)]
    )


class ListLogsAndDetachAllTest(_WprsTestCase):

  def _save_session(
      self,
      *,
      destination: str,
      destination_hash: str,
      supervisor: str,
      unit_name: str | None = None,
      pid: int | None = None,
      log_file: str | None = None,
      socket_path: str | None = None,
      ssh_tunnel_args: list[str] | None = None,
      started_at: str = '2026-12-06T23:00:00Z',
      transport: str = 'ssh',
  ) -> tuple[str, Any]:
    record = wprs.SessionRecord(
        version=1,
        destination=destination,
        destination_hash=destination_hash,
        supervisor=supervisor,
        unit_name=unit_name,
        pid=pid,
        log_file=log_file,
        socket_path=socket_path
        or os.path.join(self.runtime_dir, f'wprs_{destination_hash}.sock'),
        control_socket_path=os.path.join(
            self.runtime_dir, f'wprsc-ctrl_{destination_hash}.sock'
        ),
        wprsc_cmd=['wprsc'],
        wprsc_env={'WAYLAND_DEBUG': '0', 'RUST_BACKTRACE': '1'},
        ssh_tunnel_args=ssh_tunnel_args or [],
        started_at=started_at,
        transport=transport,
    )
    path = wprs.save_session_record(record)
    return path, record

  def test_list_sessions_empty_prints_message(self) -> None:
    stdout_buf = io.StringIO()
    self.enter_context(mock.patch.object(sys, 'stdout', stdout_buf))

    rc = wprs.main(['list'])

    self.assertEqual(rc, 0)
    self.assertEqual(stdout_buf.getvalue(), 'No wprs sessions found.\n')

  def test_list_sessions_prints_sorted_table_and_skips_corrupt(self) -> None:
    self._save_session(
        destination='zeta',
        destination_hash='22222222222222222222222222222222',
        supervisor='detached',
        pid=7777,
        log_file=os.path.join(self.state_dir, 'wprs', 'wprsc-222222222222.log'),
        started_at='2026-12-06T22:50:00Z',
    )
    self._save_session(
        destination='localhost',
        destination_hash='33333333333333333333333333333333',
        supervisor='systemd',
        unit_name='wprs-wprsc-333333333333.service',
        pid=9999,
        socket_path=os.path.join(self.runtime_dir, 'wprs.sock'),
        started_at='2026-12-06T23:05:00Z',
        transport='local',
    )
    self._save_session(
        destination='alpha',
        destination_hash='11111111111111111111111111111111',
        supervisor='systemd',
        unit_name='wprs-wprsc-111111111111.service',
        pid=8888,
        started_at='2026-12-06T23:00:00Z',
    )
    bad_path = os.path.join(wprs.sessions_dir(), 'broken.json')
    with open(bad_path, 'w', encoding='utf-8') as f:
      f.write('not valid json')

    self.enter_context(
        mock.patch.object(
            wprs,
            'is_session_alive',
            autospec=True,
            side_effect=lambda rec: rec.destination in ('alpha', 'localhost'),
        )
    )
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    self.enter_context(mock.patch.object(sys, 'stdout', stdout_buf))
    self.enter_context(mock.patch.object(sys, 'stderr', stderr_buf))

    rc = wprs.main(['list'])

    self.assertEqual(rc, 0)
    lines = stdout_buf.getvalue().splitlines()
    self.assertEqual(
        lines,
        [
            'DESTINATION  TRANSPORT  STATUS   SUPERVISOR  TARGET                           STARTED',
            'alpha        ssh        active   systemd     wprs-wprsc-111111111111.service  2026-12-06T23:00:00Z',
            'localhost    local      active   systemd     wprs-wprsc-333333333333.service  2026-12-06T23:05:00Z',
            'zeta         ssh        stopped  detached    pid=7777                         2026-12-06T22:50:00Z',
        ],
    )
    self.assertIn('broken.json', stderr_buf.getvalue())

  def test_show_logs_systemd_both_cli_forms_and_ctrl_c(self) -> None:
    self._save_session(
        destination='myhost',
        destination_hash='abcdef0123456789abcdef0123456789',
        supervisor='systemd',
        unit_name='wprs-wprsc-abcdef012345.service',
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            side_effect=[
                subprocess.CompletedProcess(args=['journalctl'], returncode=0),
                subprocess.CompletedProcess(args=['journalctl'], returncode=0),
                KeyboardInterrupt(),
            ],
        )
    )

    rc1 = wprs.main(['logs', '-f', '-n', '50', 'myhost'])
    rc2 = wprs.main(['myhost', 'logs', '-n', '20'])
    rc3 = wprs.main(['logs', '-f', 'myhost'])

    self.assertEqual(rc1, 0)
    self.assertEqual(rc2, 0)
    self.assertEqual(rc3, 130)
    self.assertEqual(
        mock_run.mock_calls,
        [
            mock.call(
                [
                    'journalctl',
                    '--user',
                    '-u',
                    'wprs-wprsc-abcdef012345.service',
                    '-n',
                    '50',
                    '-f',
                ],
                env=os.environ,
            ),
            mock.call(
                [
                    'journalctl',
                    '--user',
                    '-u',
                    'wprs-wprsc-abcdef012345.service',
                    '-n',
                    '20',
                ],
                env=os.environ,
            ),
            mock.call(
                [
                    'journalctl',
                    '--user',
                    '-u',
                    'wprs-wprsc-abcdef012345.service',
                    '-n',
                    '100',
                    '-f',
                ],
                env=os.environ,
            ),
        ],
    )

  def test_show_logs_detached_reads_tail_in_python_and_follows_with_tail(
      self,
  ) -> None:
    log_path = os.path.join(self.state_dir, 'wprs', 'wprsc-333333333333.log')
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, 'w', encoding='utf-8') as f:
      f.write('line1\nline2\nline3\nline4\n')

    self._save_session(
        destination='devbox',
        destination_hash='33333333333333333333333333333333',
        supervisor='detached',
        pid=4444,
        log_file=log_path,
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            side_effect=[
                subprocess.CompletedProcess(args=['tail'], returncode=0),
                KeyboardInterrupt(),
            ],
        )
    )

    stdout_buf = io.StringIO()
    self.enter_context(mock.patch.object(sys, 'stdout', stdout_buf))
    rc_read = wprs.main(['devbox', 'logs', '-n', '2'])
    self.assertEqual(rc_read, 0)
    self.assertEqual(stdout_buf.getvalue(), 'line3\nline4\n')
    self.assertEqual(mock_run.mock_calls, [])

    rc_follow = wprs.main(['logs', '-f', '-n', '15', 'devbox'])
    rc_interrupt = wprs.main(['logs', '-f', 'devbox'])
    self.assertEqual(rc_follow, 0)
    self.assertEqual(rc_interrupt, 130)
    self.assertEqual(
        mock_run.mock_calls,
        [
            mock.call(['tail', '-n', '15', '-f', log_path], env=os.environ),
            mock.call(['tail', '-n', '100', '-f', log_path], env=os.environ),
        ],
    )

  def test_show_logs_hash_fallback_and_missing_errors(self) -> None:
    stderr_buf = io.StringIO()
    self.enter_context(mock.patch.object(sys, 'stderr', stderr_buf))
    mock_hash = self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value='44444444444444444444444444444444',
        )
    )

    # Empty sessions dir returns 1 without spawning `ssh -G`.
    self.assertEqual(wprs.main(['logs', 'unknown']), 1)
    self.assertEqual(mock_hash.mock_calls, [])
    self.assertIn("No wprs session found for destination 'unknown'.", stderr_buf.getvalue())

    missing_log = os.path.join(self.state_dir, 'wprs', 'missing.log')
    self._save_session(
        destination='alias-original',
        destination_hash='44444444444444444444444444444444',
        supervisor='detached',
        pid=5555,
        log_file=missing_log,
    )
    stderr_buf.truncate(0)
    stderr_buf.seek(0)
    # Different destination alias resolves via destination hash, then reports
    # missing log file cleanly.
    self.assertEqual(wprs.main(['logs', 'alias-fqdn']), 1)
    self.assertEqual(len(mock_hash.mock_calls), 1)
    self.assertIn('Log file not found', stderr_buf.getvalue())

  def test_detach_all_empty_prints_message(self) -> None:
    stdout_buf = io.StringIO()
    self.enter_context(mock.patch.object(sys, 'stdout', stdout_buf))

    rc = wprs.main(['detach', '--all'])

    self.assertEqual(rc, 0)
    self.assertIn('No wprs sessions to detach.', stdout_buf.getvalue())

  def test_detach_all_detaches_systemd_and_detached_sessions(self) -> None:
    path_a, rec_a = self._save_session(
        destination='host-a',
        destination_hash='aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
        supervisor='systemd',
        unit_name='wprs-wprsc-aaaaaaaaaaaa.service',
        pid=1001,
        ssh_tunnel_args=['-p', '2222'],
    )
    path_b, rec_b = self._save_session(
        destination='host-b',
        destination_hash='bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb',
        supervisor='detached',
        pid=2002,
        log_file=os.path.join(self.state_dir, 'wprs', 'wprsc-bbbbbbbbbbbb.log'),
    )
    for rec in (rec_a, rec_b):
      for sock_path in (rec.socket_path, rec.control_socket_path):
        with open(sock_path, 'w', encoding='utf-8') as f:
          f.write('')

    mock_stop_systemd = self.enter_context(
        mock.patch.object(wprs, 'stop_systemd_unit', autospec=True)
    )
    mock_stop_detached = self.enter_context(
        mock.patch.object(wprs, 'stop_detached_pid', autospec=True)
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(args=['ssh'], returncode=0),
        )
    )
    mock_clear = self.enter_context(
        mock.patch.object(wprs, 'clear_caches', autospec=True)
    )

    rc = wprs.main(['detach', '--all'])

    self.assertEqual(rc, 0)
    self.assertEqual(
        mock_stop_systemd.mock_calls,
        [mock.call('wprs-wprsc-aaaaaaaaaaaa.service')],
    )
    self.assertEqual(
        mock_stop_detached.mock_calls,
        [mock.call(2002, expected_starttime=None, kill_on_timeout=True)],
    )
    self.assertEqual(
        mock_run.mock_calls,
        [
            mock.call(
                wprs.ssh_common_args(persist=False)
                + ['-p', '2222', '-O', 'exit', '--', 'host-a'],
                env=os.environ,
                timeout=wprs._SSH_MUX_TIMEOUT_S,
            ),
            mock.call(
                wprs.ssh_common_args(persist=False)
                + ['-O', 'exit', '--', 'host-b'],
                env=os.environ,
                timeout=wprs._SSH_MUX_TIMEOUT_S,
            ),
        ],
    )
    for path in (
        path_a,
        path_b,
        rec_a.socket_path,
        rec_a.control_socket_path,
        rec_b.socket_path,
        rec_b.control_socket_path,
    ):
      self.assertFalse(os.path.exists(path))

    self.assertEqual(mock_clear.mock_calls, [mock.call()])

  def test_detach_all_continues_on_per_session_error(self) -> None:
    path_a, _ = self._save_session(
        destination='host-a',
        destination_hash='cccccccccccccccccccccccccccccccc',
        supervisor='detached',
        pid=3001,
    )
    path_b, _ = self._save_session(
        destination='host-b',
        destination_hash='dddddddddddddddddddddddddddddddd',
        supervisor='detached',
        pid=3002,
    )
    mock_stop_detached = self.enter_context(
        mock.patch.object(
            wprs,
            'stop_detached_pid',
            autospec=True,
            side_effect=[OSError('boom'), None],
        )
    )
    self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(args=['ssh'], returncode=0),
        )
    )
    stderr_buf = io.StringIO()
    self.enter_context(mock.patch.object(sys, 'stderr', stderr_buf))

    rc = wprs.detach_all()

    self.assertEqual(rc, 1)
    self.assertEqual(
        mock_stop_detached.mock_calls,
        [
            mock.call(3001, expected_starttime=None, kill_on_timeout=True),
            mock.call(3002, expected_starttime=None, kill_on_timeout=True),
        ],
    )
    self.assertFalse(os.path.exists(path_a))
    self.assertFalse(os.path.exists(path_b))
    self.assertIn("Error detaching session 'host-a'", stderr_buf.getvalue())


class CliDisambiguationTest(_WprsTestCase):

  def test_parses_top_level_and_destination_subcommands_unambiguously(
      self,
  ) -> None:
    parsed_list = self.parse_args(['list'])
    self.assertEqual(parsed_list.subcommands, 'list')
    self.assertIsNone(parsed_list.destination)

    parsed_detach_all = self.parse_args(['detach', '--all'])
    self.assertEqual(parsed_detach_all.subcommands, 'detach')
    self.assertTrue(parsed_detach_all.all)
    self.assertIsNone(parsed_detach_all.destination)

    parsed_detach_host = self.parse_args(['myhost', 'detach'])
    self.assertEqual(parsed_detach_host.subcommands, 'detach')
    self.assertFalse(parsed_detach_host.all)
    self.assertEqual(parsed_detach_host.destination, 'myhost')

    parsed_logs_top = self.parse_args(['logs', '-f', '-n', '50', 'myhost'])
    self.assertEqual(parsed_logs_top.subcommands, 'logs')
    self.assertTrue(parsed_logs_top.follow)
    self.assertEqual(parsed_logs_top.lines, 50)
    self.assertEqual(parsed_logs_top.destination, 'myhost')

    parsed_logs_dest = self.parse_args(['myhost', 'logs', '-n', '20'])
    self.assertEqual(parsed_logs_dest.subcommands, 'logs')
    self.assertFalse(parsed_logs_dest.follow)
    self.assertEqual(parsed_logs_dest.lines, 20)
    self.assertEqual(parsed_logs_dest.destination, 'myhost')

    # Subcommand-first order stays unambiguous when destinations match
    # subcommand names (avoiding silently swapping `<subcmd> <dest>`).
    parsed_weird_attach = self.parse_args(['attach', 'list'])
    self.assertEqual(parsed_weird_attach.subcommands, 'attach')
    self.assertEqual(parsed_weird_attach.destination, 'list')

    parsed_weird_run = self.parse_args(['run', 'detach', 'xterm', 'arg1'])
    self.assertEqual(parsed_weird_run.subcommands, 'run')
    self.assertEqual(parsed_weird_run.destination, 'detach')
    self.assertEqual(parsed_weird_run.remote_command, 'xterm')
    self.assertEqual(parsed_weird_run.argument, ['arg1'])

    parsed_weird_detach = self.parse_args(['detach', 'logs'])
    self.assertEqual(parsed_weird_detach.subcommands, 'detach')
    self.assertEqual(parsed_weird_detach.destination, 'logs')
    self.assertFalse(parsed_weird_detach.all)

    # Global option whose value matches a subcommand name must not confuse
    # positional rewriting.
    parsed_opt_val = self.parse_args(
        ['--title-prefix', 'attach', 'myhost', 'detach']
    )
    self.assertEqual(parsed_opt_val.title_prefix, 'attach')
    self.assertEqual(parsed_opt_val.subcommands, 'detach')
    self.assertEqual(parsed_opt_val.destination, 'myhost')

  def test_rejects_invalid_detach_and_logs_combinations(self) -> None:
    self.enter_context(mock.patch.object(sys, 'stderr', io.StringIO()))
    for bad_argv in (
        [],
        ['myhost', 'detach', '--all'],
        ['detach'],
        ['logs'],
        ['logs', '-n', '0', 'myhost'],
        ['logs', '-n', '-5', 'myhost'],
        ['list', 'unexpected'],
    ):
      with self.assertRaises(SystemExit) as cm:
        self.parse_args(bad_argv)

      self.assertEqual(cm.exception.code, 2, f'Expected exit 2 for {bad_argv!r}')


class LocalDirectConnectionTest(_WprsTestCase):

  def test_is_local_destination_matches_loopback_and_hostnames_without_dns(
      self,
  ) -> None:
    self.enter_context(
        mock.patch.object(
            socket, 'gethostname', autospec=True, return_value='Workstation'
        )
    )
    mock_getfqdn = self.enter_context(
        mock.patch.object(
            socket,
            'getfqdn',
            autospec=True,
            return_value='workstation.example.com',
        )
    )

    for dest in (
        'localhost',
        'LOCALHOST',
        'LOCALHOST.',
        'localhost.localdomain',
        'Localhost.Localdomain.',
        '127.0.0.1',
        '::1',
        '[::1]',
        'workstation',
        'WORKSTATION.',
    ):
      args = self.parse_args([dest, 'attach'])
      self.assertTrue(
          wprs.is_local_destination(args), f'Expected {dest!r} to be local.'
      )

    self.assertEqual(mock_getfqdn.mock_calls, [])

    # Remote destinations must not trigger a getfqdn() lookup.
    for remote in (
        'remote',
        'remote.example.com',
        'workstation2.example.com',
        'user@localhost',
        'alice@127.0.0.1',
        'ssh://localhost:2222',
        'ssh://127.0.0.1',
        '.',
        'localhost..',
        '127.0.0.1.',
    ):
      args = self.parse_args([remote, 'attach'])
      self.assertFalse(
          wprs.is_local_destination(args), f'Expected {remote!r} to be remote.'
      )

    self.assertEqual(mock_getfqdn.mock_calls, [])

    # Explicit SSH overrides force SSH even for loopback destinations.
    for argv in (
        ['--additional-ssh-tunnel-args=-p 2222', 'localhost', 'attach'],
        ['--additional-ssh-command-args=-J bastion', 'localhost', 'attach'],
        ['--additional-ssh-tunnel-args=-p 2222', '127.0.0.1', 'run', 'true'],
    ):
      self.assertFalse(wprs.is_local_destination(self.parse_args(argv)))

    self.assertEqual(mock_getfqdn.mock_calls, [])

    # Own FQDN uses getfqdn() only when prefix matches `<local_short>.`.
    self.assertTrue(
        wprs.is_local_destination(
            self.parse_args(['workstation.example.com', 'attach'])
        )
    )
    self.assertTrue(
        wprs.is_local_destination(
            self.parse_args(['WORKSTATION.EXAMPLE.COM.', 'attach'])
        )
    )
    self.assertFalse(
        wprs.is_local_destination(
            self.parse_args(['workstation.other.com', 'attach'])
        )
    )
    self.assertEqual(
        mock_getfqdn.mock_calls, [mock.call(), mock.call(), mock.call()]
    )

  def test_is_local_destination_handles_fqdn_gethostname_without_getfqdn(
      self,
  ) -> None:
    self.enter_context(
        mock.patch.object(
            socket,
            'gethostname',
            autospec=True,
            return_value='devbox.lab.example',
        )
    )
    mock_getfqdn = self.enter_context(
        mock.patch.object(socket, 'getfqdn', autospec=True)
    )

    for dest in ('devbox', 'DEVBOX.', 'devbox.lab.example', 'DEVBOX.LAB.EXAMPLE.'):
      self.assertTrue(
          wprs.is_local_destination(self.parse_args([dest, 'attach']))
      )

    self.assertEqual(mock_getfqdn.mock_calls, [])

  def test_local_aliases_share_canonical_hash_and_socket_without_ssh(
      self,
  ) -> None:
    self.enter_context(
        mock.patch.object(
            socket, 'gethostname', autospec=True, return_value='workstation'
        )
    )
    self.enter_context(
        mock.patch.object(
            socket,
            'getfqdn',
            autospec=True,
            return_value='workstation.example.com',
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(subprocess, 'run', autospec=True)
    )

    expected_hash = hashlib.sha256(
        f'local:workstation:{self.runtime_dir}'.encode()
    ).hexdigest()
    expected_sock = os.path.join(self.runtime_dir, 'wprs.sock')
    expected_ctrl = os.path.join(
        self.runtime_dir, f'wprsc-ctrl_{expected_hash}.sock'
    )

    for alias in (
        'localhost',
        'LOCALHOST.',
        'localhost.localdomain',
        '127.0.0.1',
        '::1',
        '[::1]',
        'workstation',
        'workstation.example.com',
    ):
      args = self.parse_args([alias, 'attach'])
      self.assertEqual(wprs.get_hashed_destination_params(args), expected_hash)
      self.assertEqual(wprs.get_wprs_socket_path(args), expected_sock)
      self.assertEqual(wprs.get_wprs_control_socket_path(args), expected_ctrl)
      self.assertEqual(wprs.remote_socket_dir(args), self.runtime_dir)

    self.assertEqual(mock_run.mock_calls, [])

    # Explicit SSH tunnel override on localhost uses SSH hashing & distinct socket.
    mock_run.return_value = subprocess.CompletedProcess(
        args=['ssh'],
        returncode=0,
        stdout='hostname 127.0.0.1\nport 2222\nuser alice\n',
    )
    ssh_local_args = self.parse_args(
        ['--additional-ssh-tunnel-args=-p 2222', 'localhost', 'attach']
    )
    ssh_hash = wprs.get_hashed_destination_params(ssh_local_args)
    self.assertNotEqual(ssh_hash, expected_hash)
    self.assertEqual(
        wprs.get_wprs_socket_path(ssh_local_args),
        os.path.join(self.runtime_dir, f'wprs_{ssh_hash}.sock'),
    )
    self.assertEqual(len(mock_run.mock_calls), 1)

  def test_local_wprsd_socket_dir_fallback_order(self) -> None:
    # 1. XDG_RUNTIME_DIR wins when set.
    self.assertEqual(wprs.local_wprsd_socket_dir(), self.runtime_dir)

    # Clear XDG_RUNTIME_DIR to test fallback probes.
    tmp_root = self.enter_context(tempfile.TemporaryDirectory())
    self.enter_context(
        mock.patch.dict(os.environ, {'TMPDIR': tmp_root}, clear=True)
    )
    uid = os.getuid()

    # 2. Existing /run/user/<uid>/wprs.sock wins when XDG_RUNTIME_DIR is unset.
    real_exists = os.path.exists
    run_user_dir = f'/run/user/{uid}'
    run_user_sock = f'{run_user_dir}/wprs.sock'
    mock_exists = self.enter_context(
        mock.patch.object(
            os.path,
            'exists',
            autospec=True,
            side_effect=lambda p: True if p == run_user_sock else real_exists(p),
        )
    )
    self.assertEqual(wprs.local_wprsd_socket_dir(), run_user_dir)

    # 3. Existing <TMPDIR>/<username>/wprs.sock matches wprsd's fallback.
    mock_exists.side_effect = (
        lambda p: False if p == run_user_sock else real_exists(p)
    )
    mock_getuser = self.enter_context(
        mock.patch.object(
            getpass, 'getuser', autospec=True, return_value='alice'
        )
    )
    alice_dir = os.path.join(tmp_root, 'alice')
    os.makedirs(alice_dir, mode=0o700)
    os.chmod(alice_dir, 0o700)
    alice_sock = os.path.join(alice_dir, 'wprs.sock')
    with open(alice_sock, 'w', encoding='utf-8') as f:
      f.write('')

    self.assertEqual(wprs.local_wprsd_socket_dir(), alice_dir)

    # 4. Falls back to numeric <uid> when getpass.getuser() fails.
    os.unlink(alice_sock)
    uid_dir = os.path.join(tmp_root, str(uid))
    os.makedirs(uid_dir, mode=0o700)
    os.chmod(uid_dir, 0o700)
    uid_sock = os.path.join(uid_dir, 'wprs.sock')
    with open(uid_sock, 'w', encoding='utf-8') as f:
      f.write('')

    for exc in (OSError('no passwd entry'), KeyError(uid)):
      mock_getuser.side_effect = exc
      self.assertEqual(wprs.local_wprsd_socket_dir(), uid_dir)

    # 5. When no socket exists, prefers writable /run/user/<uid>.
    os.unlink(uid_sock)
    mock_isdir = self.enter_context(
        mock.patch.object(
            os.path,
            'isdir',
            autospec=True,
            side_effect=lambda p: p == run_user_dir,
        )
    )
    mock_access = self.enter_context(
        mock.patch.object(
            os,
            'access',
            autospec=True,
            side_effect=lambda p, mode: p == run_user_dir and mode == os.W_OK,
        )
    )
    self.assertEqual(wprs.local_wprsd_socket_dir(), run_user_dir)

    # 6. Otherwise falls back to socket_dir() (private 0700 TMPDIR/wprs-<uid>).
    mock_isdir.side_effect = lambda _p: False
    mock_access.side_effect = lambda _p, _m: False
    self.assertEqual(
        wprs.local_wprsd_socket_dir(), os.path.join(tmp_root, f'wprs-{uid}')
    )

  def test_local_attach_fails_fast_when_wprs_sock_missing(self) -> None:
    mock_run = self.enter_context(
        mock.patch.object(subprocess, 'run', autospec=True)
    )
    mock_maybe = self.enter_context(
        mock.patch.object(wprs, 'maybe_start_wprsc', autospec=True)
    )
    expected_sock = os.path.join(self.runtime_dir, 'wprs.sock')

    args = self.parse_args(['localhost', 'attach'])
    with self.assertRaisesRegex(
        FileNotFoundError,
        re.escape(f'Local wprsd socket not found at {expected_sock}.'),
    ):
      wprs.attach(args)

    self.assertEqual(mock_run.mock_calls, [])
    self.assertEqual(mock_maybe.mock_calls, [])

  def test_local_attach_starts_wprsc_directly_records_local_and_reuses_alias(
      self,
  ) -> None:
    self.enter_context(
        mock.patch.object(
            socket, 'gethostname', autospec=True, return_value='workstation'
        )
    )
    local_sock = os.path.join(self.runtime_dir, 'wprs.sock')
    with open(local_sock, 'w', encoding='utf-8') as f:
      f.write('')

    self.enter_context(
        mock.patch.object(
            wprs, 'has_systemd_user', autospec=True, return_value=False
        )
    )
    fake_proc = mock.create_autospec(subprocess.Popen, instance=True)
    fake_proc.pid = 77777
    mock_popen = self.enter_context(
        mock.patch.object(
            subprocess, 'Popen', autospec=True, return_value=fake_proc
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(subprocess, 'run', autospec=True)
    )
    expected_caps = wprs.Capabilities(xwayland=True)
    self.enter_context(
        mock.patch.object(
            wprs, 'query_capabilities', autospec=True, return_value=expected_caps
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'is_session_alive', autospec=True, return_value=True
        )
    )

    args_localhost = self.parse_args(['localhost', 'attach'])
    caps1 = wprs.attach(args_localhost)

    self.assertEqual(caps1, expected_caps)
    self.assertEqual(mock_run.mock_calls, [])
    self.assertEqual(len(mock_popen.mock_calls), 1)
    dest_hash = wprs.get_hashed_destination_params(args_localhost)
    expected_ctrl = os.path.join(
        self.runtime_dir, f'wprsc-ctrl_{dest_hash}.sock'
    )
    self.assertEqual(
        mock_popen.call_args.args[0],
        [
            'wprsc',
            f'--socket={local_sock}',
            f'--control-socket={expected_ctrl}',
        ],
    )

    sessions = wprs.load_all_sessions()
    self.assertEqual(len(sessions), 1)
    _, record = sessions[0]
    self.assertEqual(record.transport, 'local')
    self.assertEqual(record.ssh_tunnel_args, [])
    self.assertEqual(record.socket_path, local_sock)
    self.assertEqual(record.control_socket_path, expected_ctrl)

    # Re-attaching via 127.0.0.1 reuses the running local wprsc without respawn.
    args_ip = self.parse_args(['127.0.0.1', 'attach'])
    caps2 = wprs.attach(args_ip)
    self.assertEqual(caps2, expected_caps)
    self.assertEqual(len(mock_popen.mock_calls), 1)
    self.assertEqual(mock_run.mock_calls, [])

  def test_local_run_preserves_host_sockets_sets_wayland_and_extra_env(
      self,
  ) -> None:
    self.enter_context(
        mock.patch.dict(
            os.environ,
            {
                'PATH': os.environ['PATH'],
                'HOME': '/home/alice',
                'XDG_RUNTIME_DIR': self.runtime_dir,
                'XCURSOR_SIZE': '32',
                'SSH_AUTH_SOCK': '/run/user/1000/ssh-agent.sock',
                'PULSE_SERVER': 'unix:/run/user/1000/pulse/native',
                'DBUS_SESSION_BUS_ADDRESS': 'unix:path=/run/user/1000/bus',
                'DISPLAY': ':0',
            },
            clear=True,
        )
    )
    out_file = os.path.join(self.runtime_dir, 'local_env.txt')
    args = self.parse_args([
        '--command-wayland-debug=true',
        '--additional-command-env-vars',
        "CUSTOM_VAR='value with spaces' OTHER=1",
        'localhost',
        'run',
        '--',
        'sh',
        '-c',
        (
            'printf "%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s\\n"'
            ' "$XDG_RUNTIME_DIR" "$WAYLAND_DISPLAY" "$WAYLAND_DEBUG"'
            ' "$XCURSOR_SIZE" "$XDG_SESSION_TYPE" "$DISPLAY"'
            ' "$SSH_AUTH_SOCK" "$PULSE_SERVER" "$DBUS_SESSION_BUS_ADDRESS"'
            ' "$CUSTOM_VAR" "$OTHER" > "$1"; exit 29'
        ),
        '_',
        out_file,
    ])
    mock_run = self.enter_context(
        mock.patch.object(subprocess, 'run', autospec=True)
    )

    rc = wprs.start_remote_command(args, wprs.Capabilities(xwayland=True))

    self.assertEqual(rc, 29)
    self.assertEqual(mock_run.mock_calls, [])
    with open(out_file, 'r', encoding='utf-8') as f:
      output = f.read().strip()

    self.assertEqual(
        output,
        f'{self.runtime_dir}|wprs-0|1|32|wayland|:100'
        '|/run/user/1000/ssh-agent.sock'
        '|unix:/run/user/1000/pulse/native'
        '|unix:path=/run/user/1000/bus'
        '|value with spaces|1',
    )

  def test_local_run_strips_host_display_when_xwayland_disabled_or_unavailable(
      self,
  ) -> None:
    self.enter_context(
        mock.patch.dict(
            os.environ,
            {
                'PATH': os.environ['PATH'],
                'XDG_RUNTIME_DIR': self.runtime_dir,
                'XCURSOR_SIZE': '24',
                'DISPLAY': ':0',
            },
            clear=True,
        )
    )
    out_file = os.path.join(self.runtime_dir, 'display.txt')

    # --xwayland=false strips DISPLAY silently.
    stderr_buf = io.StringIO()
    self.enter_context(mock.patch.object(sys, 'stderr', stderr_buf))
    args_off = self.parse_args([
        '--xwayland=false',
        'localhost',
        'run',
        '--',
        'sh',
        '-c',
        'printf "%s" "${DISPLAY-UNSET}" > "$1"',
        '_',
        out_file,
    ])
    rc_off = wprs.start_remote_command(args_off, wprs.Capabilities(xwayland=True))
    self.assertEqual(rc_off, 0)
    self.assertEqual(stderr_buf.getvalue(), '')
    with open(out_file, 'r', encoding='utf-8') as f:
      self.assertEqual(f.read(), 'UNSET')

    # --xwayland=true with caps.xwayland=False warns and strips DISPLAY.
    args_unavail = self.parse_args([
        '--xwayland=true',
        'localhost',
        'run',
        '--',
        'sh',
        '-c',
        'printf "%s" "${DISPLAY-UNSET}" > "$1"',
        '_',
        out_file,
    ])
    rc_unavail = wprs.start_remote_command(
        args_unavail, wprs.Capabilities(xwayland=False)
    )
    self.assertEqual(rc_unavail, 0)
    self.assertIn(
        'Warning: xwayland requested, but wprsd has xwayland disabled.',
        stderr_buf.getvalue(),
    )
    with open(out_file, 'r', encoding='utf-8') as f:
      self.assertEqual(f.read(), 'UNSET')

  def test_local_run_wraps_with_env_when_additional_env_has_flags(self) -> None:
    self.enter_context(
        mock.patch.dict(
            os.environ,
            {
                'PATH': os.environ['PATH'],
                'XDG_RUNTIME_DIR': self.runtime_dir,
                'XCURSOR_SIZE': '24',
                'DROP_ME': 'secret',
            },
            clear=True,
        )
    )
    out_file = os.path.join(self.runtime_dir, 'env_flag.txt')
    args = self.parse_args([
        '--additional-command-env-vars=-u DROP_ME KEPT=ok',
        'localhost',
        'run',
        '--',
        'sh',
        '-c',
        'printf "%s|%s" "${DROP_ME-UNSET}" "$KEPT" > "$1"',
        '_',
        out_file,
    ])
    rc = wprs.start_remote_command(args, wprs.Capabilities(xwayland=False))

    self.assertEqual(rc, 0)
    with open(out_file, 'r', encoding='utf-8') as f:
      self.assertEqual(f.read(), 'UNSET|ok')

  def test_local_run_ctrl_c_signals_child_and_escalates_on_timeout(
      self,
  ) -> None:
    popen_cls = subprocess.Popen
    # 1. Clean exit after SIGINT.
    fake_proc = mock.create_autospec(popen_cls, instance=True)
    fake_proc.poll.return_value = None
    fake_proc.wait.side_effect = [KeyboardInterrupt(), -2]
    mock_popen = self.enter_context(
        mock.patch.object(
            subprocess, 'Popen', autospec=True, return_value=fake_proc
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(subprocess, 'run', autospec=True)
    )

    args = self.parse_args(['localhost', 'run', 'sleep', '60'])
    rc = wprs.start_remote_command(args, wprs.Capabilities(xwayland=False))

    self.assertEqual(rc, 130)
    self.assertEqual(mock_run.mock_calls, [])
    self.assertEqual(mock_popen.call_args.args[0], ['sleep', '60'])
    self.assertEqual(
        fake_proc.send_signal.mock_calls, [mock.call(signal.SIGINT)]
    )
    self.assertEqual(
        fake_proc.wait.mock_calls, [mock.call(), mock.call(timeout=3)]
    )
    self.assertEqual(fake_proc.terminate.mock_calls, [])
    self.assertEqual(fake_proc.kill.mock_calls, [])

    # 2. Timeout escalation: SIGINT -> wait(3) -> SIGTERM -> wait(1) -> SIGKILL.
    stubborn = mock.create_autospec(popen_cls, instance=True)
    stubborn.poll.return_value = None
    stubborn.wait.side_effect = [
        KeyboardInterrupt(),
        subprocess.TimeoutExpired(cmd=['stubborn'], timeout=3),
        subprocess.TimeoutExpired(cmd=['stubborn'], timeout=1),
        -9,
    ]
    mock_popen.return_value = stubborn

    rc2 = wprs.start_remote_command(
        self.parse_args(['localhost', 'run', 'stubborn']),
        wprs.Capabilities(xwayland=False),
    )
    self.assertEqual(rc2, 130)
    self.assertEqual(
        stubborn.send_signal.mock_calls, [mock.call(signal.SIGINT)]
    )
    self.assertEqual(stubborn.terminate.mock_calls, [mock.call()])
    self.assertEqual(stubborn.kill.mock_calls, [mock.call()])
    self.assertEqual(
        stubborn.wait.mock_calls,
        [mock.call(), mock.call(timeout=3), mock.call(timeout=1), mock.call()],
    )

    # 3. Child already exited before KeyboardInterrupt handler runs -> no signal.
    exited = mock.create_autospec(popen_cls, instance=True)
    exited.poll.return_value = -2
    exited.wait.side_effect = [KeyboardInterrupt()]
    mock_popen.return_value = exited

    rc3 = wprs.start_remote_command(args, wprs.Capabilities(xwayland=False))
    self.assertEqual(rc3, 130)
    self.assertEqual(exited.send_signal.mock_calls, [])
    self.assertEqual(exited.terminate.mock_calls, [])

    # 4. ProcessLookupError on send_signal is tolerated cleanly.
    raced = mock.create_autospec(popen_cls, instance=True)
    raced.poll.return_value = None
    raced.send_signal.side_effect = ProcessLookupError()
    raced.wait.side_effect = [KeyboardInterrupt(), 0]
    mock_popen.return_value = raced

    rc4 = wprs.start_remote_command(args, wprs.Capabilities(xwayland=False))
    self.assertEqual(rc4, 130)
    self.assertEqual(
        raced.wait.mock_calls, [mock.call(), mock.call(timeout=3)]
    )

  def test_local_run_real_child_sigint_terminates_cleanly(self) -> None:
    real_procs: list[subprocess.Popen[bytes]] = []
    real_popen = subprocess.Popen

    class _InterruptLocalOnFirstWait:
      """Wraps a real local Popen and raises KeyboardInterrupt on first wait."""

      def __init__(self, inner: subprocess.Popen[bytes]) -> None:
        self._inner = inner
        self._interrupted = False

      def poll(self) -> int | None:
        return self._inner.poll()

      def send_signal(self, sig: int) -> None:
        self._inner.send_signal(sig)

      def terminate(self) -> None:
        self._inner.terminate()

      def kill(self) -> None:
        self._inner.kill()

      def wait(self, timeout: float | None = None) -> int:
        if not self._interrupted:
          self._interrupted = True
          raise KeyboardInterrupt()
        else:
          return self._inner.wait(timeout=timeout)

    def cleanup_proc(proc: subprocess.Popen[bytes]) -> None:
      if proc.poll() is None:
        proc.kill()
        proc.wait()

    def fake_popen(
        cmd: list[str], **kwargs: object
    ) -> _InterruptLocalOnFirstWait:
      env = kwargs.get('env')
      proc = real_popen(cmd, env=env if isinstance(env, dict) else None)
      real_procs.append(proc)
      self.addCleanup(cleanup_proc, proc)
      return _InterruptLocalOnFirstWait(proc)

    self.enter_context(
        mock.patch.object(
            subprocess, 'Popen', autospec=True, side_effect=fake_popen
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(subprocess, 'run', autospec=True)
    )

    args = self.parse_args(['localhost', 'run', 'sleep', '30'])
    rc = wprs.start_remote_command(args, wprs.Capabilities(xwayland=False))

    self.assertEqual(rc, 130)
    self.assertEqual(mock_run.mock_calls, [])
    self.assertEqual(len(real_procs), 1)
    self.assertEqual(real_procs[0].poll(), -signal.SIGINT)

  def test_local_detach_preserves_wprsd_socket_and_never_calls_ssh(
      self,
  ) -> None:
    self.enter_context(
        mock.patch.object(
            socket, 'gethostname', autospec=True, return_value='workstation'
        )
    )
    args_attach = self.parse_args(['localhost', 'attach'])
    dest_hash = wprs.get_hashed_destination_params(args_attach)
    local_sock = os.path.join(self.runtime_dir, 'wprs.sock')
    ctrl_sock = os.path.join(self.runtime_dir, f'wprsc-ctrl_{dest_hash}.sock')
    for path in (local_sock, ctrl_sock):
      with open(path, 'w', encoding='utf-8') as f:
        f.write('')

    record = wprs.SessionRecord(
        version=1,
        destination='localhost',
        destination_hash=dest_hash,
        supervisor='detached',
        unit_name=None,
        pid=51515,
        log_file=os.path.join(self.state_dir, 'wprs', 'local.log'),
        socket_path=local_sock,
        control_socket_path=ctrl_sock,
        wprsc_cmd=['wprsc'],
        wprsc_env={'WAYLAND_DEBUG': '0', 'RUST_BACKTRACE': '1'},
        ssh_tunnel_args=[],
        started_at='2026-12-06T23:00:00Z',
        transport='local',
    )
    session_path = wprs.save_session_record(record)
    mock_stop_pid = self.enter_context(
        mock.patch.object(wprs, 'stop_detached_pid', autospec=True)
    )
    mock_run = self.enter_context(
        mock.patch.object(subprocess, 'run', autospec=True)
    )

    # Detaching via alias 127.0.0.1 must stop wprsc and preserve wprs.sock.
    wprs.detach(self.parse_args(['127.0.0.1', 'detach']))

    self.assertEqual(
        mock_stop_pid.mock_calls,
        [mock.call(51515, expected_starttime=None, kill_on_timeout=True)],
    )
    self.assertEqual(mock_run.mock_calls, [])
    self.assertTrue(os.path.exists(local_sock))
    self.assertFalse(os.path.exists(ctrl_sock))
    self.assertFalse(os.path.exists(session_path))

  def test_detach_all_mixed_local_and_ssh_preserves_local_wprs_sock(
      self,
  ) -> None:
    local_sock = os.path.join(self.runtime_dir, 'wprs.sock')
    local_ctrl = os.path.join(
        self.runtime_dir, 'wprsc-ctrl_11111111111111111111111111111111.sock'
    )
    ssh_sock = os.path.join(
        self.runtime_dir, 'wprs_22222222222222222222222222222222.sock'
    )
    ssh_ctrl = os.path.join(
        self.runtime_dir, 'wprsc-ctrl_22222222222222222222222222222222.sock'
    )
    for path in (local_sock, local_ctrl, ssh_sock, ssh_ctrl):
      with open(path, 'w', encoding='utf-8') as f:
        f.write('')

    local_path = wprs.save_session_record(
        wprs.SessionRecord(
            version=1,
            destination='localhost',
            destination_hash='11111111111111111111111111111111',
            supervisor='detached',
            unit_name=None,
            pid=4001,
            log_file=None,
            socket_path=local_sock,
            control_socket_path=local_ctrl,
            wprsc_cmd=['wprsc'],
            wprsc_env={'WAYLAND_DEBUG': '0', 'RUST_BACKTRACE': '1'},
            ssh_tunnel_args=[],
            started_at='2026-12-06T23:00:00Z',
            transport='local',
        )
    )
    ssh_path = wprs.save_session_record(
        wprs.SessionRecord(
            version=1,
            destination='remote-box',
            destination_hash='22222222222222222222222222222222',
            supervisor='detached',
            unit_name=None,
            pid=4002,
            log_file=None,
            socket_path=ssh_sock,
            control_socket_path=ssh_ctrl,
            wprsc_cmd=['wprsc'],
            wprsc_env={'WAYLAND_DEBUG': '0', 'RUST_BACKTRACE': '1'},
            ssh_tunnel_args=['-p', '2222'],
            started_at='2026-12-06T23:01:00Z',
            transport='ssh',
        )
    )
    mock_stop_pid = self.enter_context(
        mock.patch.object(wprs, 'stop_detached_pid', autospec=True)
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(args=['ssh'], returncode=0),
        )
    )

    rc = wprs.detach_all()

    self.assertEqual(rc, 0)
    self.assertEqual(
        mock_stop_pid.mock_calls,
        [
            mock.call(4001, expected_starttime=None, kill_on_timeout=True),
            mock.call(4002, expected_starttime=None, kill_on_timeout=True),
        ],
    )
    self.assertEqual(
        mock_run.mock_calls,
        [
            mock.call(
                wprs.ssh_common_args(persist=False)
                + ['-p', '2222', '-O', 'exit', '--', 'remote-box'],
                env=os.environ,
                timeout=wprs._SSH_MUX_TIMEOUT_S,
            )
        ],
    )
    self.assertTrue(os.path.exists(local_sock))
    for removed in (local_ctrl, local_path, ssh_sock, ssh_ctrl, ssh_path):
      self.assertFalse(os.path.exists(removed))

  def test_local_restart_wprsd_and_title_prefix_run_without_ssh(self) -> None:
    local_sock = os.path.join(self.runtime_dir, 'wprs.sock')
    with open(local_sock, 'w', encoding='utf-8') as f:
      f.write('')

    mock_stop_wprsc = self.enter_context(
        mock.patch.object(wprs, 'stop_wprsc', autospec=True)
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            side_effect=[
                subprocess.CompletedProcess(args=['systemctl'], returncode=0),
                subprocess.CompletedProcess(
                    args=['hostname'], returncode=0, stdout='workstation\n'
                ),
                subprocess.CompletedProcess(
                    args=['hostname'],
                    returncode=0,
                    stdout='workstation.example.com\n',
                ),
            ],
        )
    )

    restart_args = self.parse_args(['localhost', 'restart-wprsd'])
    wprs.restart_wprsd(restart_args)
    self.assertEqual(mock_stop_wprsc.mock_calls, [mock.call(restart_args)])
    self.assertTrue(os.path.exists(local_sock))

    short_args = self.parse_args(
        ['--title-prefix-hostname=true', 'localhost', 'attach']
    )
    fqdn_args = self.parse_args(
        ['--title-prefix-fqdn=true', '127.0.0.1', 'attach']
    )
    self.assertEqual(
        wprs.get_title_prefix(short_args), ['--title-prefix=workstation: ']
    )
    self.assertEqual(
        wprs.get_title_prefix(fqdn_args),
        ['--title-prefix=workstation.example.com: '],
    )
    self.assertEqual(
        mock_run.mock_calls,
        [
            mock.call(
                ['systemctl', '--user', 'restart', 'wprsd.service'],
                env=dict(os.environ),
            ),
            mock.call(
                ['hostname', '-s'],
                env=os.environ,
                check=True,
                stdout=subprocess.PIPE,
                encoding='utf-8',
                errors='replace',
            ),
            mock.call(
                ['hostname', '-f'],
                env=os.environ,
                check=True,
                stdout=subprocess.PIPE,
                encoding='utf-8',
                errors='replace',
            ),
        ],
    )

  def test_session_record_v1_missing_transport_defaults_to_ssh_and_validates(
      self,
  ) -> None:
    legacy_v1_payload = {
        'version': 1,
        'destination': 'legacy-host',
        'destination_hash': 'abcdefabcdefabcdefabcdefabcdefab',
        'supervisor': 'detached',
        'unit_name': None,
        'pid': 1234,
        'log_file': None,
        'socket_path': os.path.join(self.runtime_dir, 'wprs_legacy.sock'),
        'control_socket_path': os.path.join(
            self.runtime_dir, 'wprsc-ctrl_legacy.sock'
        ),
        'wprsc_cmd': ['wprsc'],
        'wprsc_env': {'WAYLAND_DEBUG': '0', 'RUST_BACKTRACE': '1'},
        'ssh_tunnel_args': [],
        'started_at': '2026-12-06T22:00:00Z',
    }
    record = wprs.SessionRecord.from_dict(legacy_v1_payload)
    self.assertEqual(record.transport, 'ssh')

    # Verify legacy v1 file renders as `ssh` in `wprs list`.
    os.makedirs(wprs.sessions_dir(), exist_ok=True)
    legacy_path = os.path.join(
        wprs.sessions_dir(), 'legacy-host-abcdefabcdef.json'
    )
    with open(legacy_path, 'w', encoding='utf-8') as f:
      json.dump(legacy_v1_payload, f)

    self.enter_context(
        mock.patch.object(
            wprs, 'is_session_alive', autospec=True, return_value=False
        )
    )
    stdout_buf = io.StringIO()
    self.enter_context(mock.patch.object(sys, 'stdout', stdout_buf))
    self.assertEqual(wprs.main(['list']), 0)
    self.assertEqual(
        stdout_buf.getvalue().splitlines(),
        [
            'DESTINATION  TRANSPORT  STATUS   SUPERVISOR  TARGET    STARTED',
            'legacy-host  ssh        stopped  detached    pid=1234  2026-12-06T22:00:00Z',
        ],
    )

    for bad_transport in ('tcp', None, 42):
      bad_payload = dict(legacy_v1_payload, transport=bad_transport)
      with self.assertRaises(ValueError):
        wprs.SessionRecord.from_dict(bad_payload)

  def test_local_logs_resolves_across_local_aliases_without_ssh(self) -> None:
    self.enter_context(
        mock.patch.object(
            socket, 'gethostname', autospec=True, return_value='workstation'
        )
    )
    dest_hash = wprs.get_hashed_destination_params(
        self.parse_args(['localhost', 'attach'])
    )
    log_path = os.path.join(self.state_dir, 'wprs', 'local-wprsc.log')
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, 'w', encoding='utf-8') as f:
      f.write('hello local log\n')

    wprs.save_session_record(
        wprs.SessionRecord(
            version=1,
            destination='localhost',
            destination_hash=dest_hash,
            supervisor='detached',
            unit_name=None,
            pid=6060,
            log_file=log_path,
            socket_path=os.path.join(self.runtime_dir, 'wprs.sock'),
            control_socket_path=os.path.join(
                self.runtime_dir, f'wprsc-ctrl_{dest_hash}.sock'
            ),
            wprsc_cmd=['wprsc'],
            wprsc_env={'WAYLAND_DEBUG': '0', 'RUST_BACKTRACE': '1'},
            ssh_tunnel_args=[],
            started_at='2026-12-06T23:00:00Z',
            transport='local',
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(subprocess, 'run', autospec=True)
    )

    for alias in ('127.0.0.1', '::1', 'workstation'):
      stdout_buf = io.StringIO()
      self.enter_context(mock.patch.object(sys, 'stdout', stdout_buf))
      rc = wprs.main(['logs', '-n', '10', alias])
      self.assertEqual(rc, 0)
      self.assertEqual(stdout_buf.getvalue(), 'hello local log\n')

    self.assertEqual(mock_run.mock_calls, [])


class GtkPortalsTest(_WprsTestCase):

  def _run_local_env_probe(
      self,
      base_env: dict[str, str],
      extra_cli_args: Sequence[str] = (),
  ) -> tuple[str, str]:
    env = {
        'PATH': os.environ['PATH'],
        'XDG_RUNTIME_DIR': self.runtime_dir,
        'XCURSOR_SIZE': '24',
        **base_env,
    }
    self.enter_context(mock.patch.dict(os.environ, env, clear=True))
    out_file = os.path.join(self.runtime_dir, 'gtk_local_env.txt')
    args = self.parse_args([
        *extra_cli_args,
        'localhost',
        'run',
        '--',
        'sh',
        '-c',
        'printf "%s|%s" "${GTK_USE_PORTAL-UNSET}" "${GDK_DEBUG-UNSET}" > "$1"',
        '_',
        out_file,
    ])
    rc = wprs.start_remote_command(args, wprs.Capabilities(xwayland=False))
    self.assertEqual(rc, 0)
    with open(out_file, 'r', encoding='utf-8') as f:
      portal, gdk_debug = f.read().split('|', 1)

    return portal, gdk_debug

  def _remote_shells(self) -> list[tuple[str, str, str | None]]:
    shells: list[tuple[str, str, str | None]] = [('/bin/sh', '/bin/sh', None)]
    for name in ('dash', 'bash'):
      resolved = shutil.which(name)
      if resolved is not None:
        shim_dir = self.enter_context(tempfile.TemporaryDirectory())
        os.symlink(resolved, os.path.join(shim_dir, 'sh'))
        shells.append((name, resolved, shim_dir))

    return shells

  def test_cli_parses_disable_gtk_portals_option_forms(self) -> None:
    parsed_default = self.parse_args(['myhost', 'run', 'gedit'])
    self.assertTrue(parsed_default.disable_gtk_portals)

    parsed_eq_false = self.parse_args([
        '--disable-gtk-portals=false',
        'myhost',
        'run',
        '--',
        'gedit',
        '--new-window',
    ])
    self.assertFalse(parsed_eq_false.disable_gtk_portals)
    self.assertEqual(parsed_eq_false.subcommands, 'run')
    self.assertEqual(parsed_eq_false.destination, 'myhost')
    self.assertEqual(parsed_eq_false.remote_command, 'gedit')
    self.assertEqual(parsed_eq_false.argument, ['--new-window'])

    parsed_space_false = self.parse_args(
        ['--disable-gtk-portals', 'false', 'myhost', 'run', 'gedit', 'file.txt']
    )
    self.assertFalse(parsed_space_false.disable_gtk_portals)
    self.assertEqual(parsed_space_false.subcommands, 'run')
    self.assertEqual(parsed_space_false.destination, 'myhost')
    self.assertEqual(parsed_space_false.remote_command, 'gedit')
    self.assertEqual(parsed_space_false.argument, ['file.txt'])

    parsed_space_true = self.parse_args(
        ['--disable-gtk-portals', 'true', 'localhost', 'run', 'gedit']
    )
    self.assertTrue(parsed_space_true.disable_gtk_portals)
    self.assertEqual(parsed_space_true.destination, 'localhost')

    self.enter_context(mock.patch.object(sys, 'stderr', io.StringIO()))
    with self.assertRaises(SystemExit) as cm:
      self.parse_args(['--disable-gtk-portals=maybe', 'myhost', 'run', 'gedit'])

    self.assertEqual(cm.exception.code, 2)

  def test_append_gdk_debug_flag(self) -> None:
    cases: tuple[tuple[str | None, str], ...] = (
        (None, 'no-portals'),
        ('', 'no-portals'),
        ('   ', 'no-portals'),
        (',:; \t', 'no-portals'),
        ('vulkan', 'vulkan,no-portals'),
        ('gl-disable:vulkan', 'gl-disable:vulkan,no-portals'),
        (
            'gl-disable;vulkan opengl\tcairo',
            'gl-disable;vulkan opengl\tcairo,no-portals',
        ),
        ('no-portals', 'no-portals'),
        ('vulkan,no-portals', 'vulkan,no-portals'),
        ('vulkan:no-portals', 'vulkan:no-portals'),
        ('vulkan;no-portals,gl-disable', 'vulkan;no-portals,gl-disable'),
        ('vulkan no-portals', 'vulkan no-portals'),
        ('vulkan\tno-portals', 'vulkan\tno-portals'),
        ('no-portals-foo', 'no-portals-foo,no-portals'),
        ('foo-no-portals', 'foo-no-portals,no-portals'),
        ('no-portals-foo,no-portals', 'no-portals-foo,no-portals'),
        ('vulkan,', 'vulkan,no-portals'),
        ('vulkan:', 'vulkan,no-portals'),
        ('vulkan; ', 'vulkan,no-portals'),
        ('vulkan,,:', 'vulkan,no-portals'),
    )
    for existing, expected in cases:
      with self.subTest(existing=existing):
        self.assertEqual(
            wprs._append_gdk_debug_flag(existing, 'no-portals'), expected
        )

  def test_local_run_disables_gtk_portals_and_preserves_existing_gdk_debug(
      self,
  ) -> None:
    self.assertEqual(self._run_local_env_probe({}), ('0', 'no-portals'))
    self.assertEqual(
        self._run_local_env_probe(
            {'GDK_DEBUG': 'gl-disable:vulkan', 'GTK_USE_PORTAL': '1'}
        ),
        ('0', 'gl-disable:vulkan,no-portals'),
    )
    self.assertEqual(
        self._run_local_env_probe({'GDK_DEBUG': 'vulkan:no-portals'}),
        ('0', 'vulkan:no-portals'),
    )
    self.assertEqual(
        self._run_local_env_probe({'GDK_DEBUG': 'no-portals-extra'}),
        ('0', 'no-portals-extra,no-portals'),
    )

  def test_local_run_respects_disable_gtk_portals_false_and_env_overrides(
      self,
  ) -> None:
    self.assertEqual(
        self._run_local_env_probe({}, ('--disable-gtk-portals=false',)),
        ('UNSET', 'UNSET'),
    )
    self.assertEqual(
        self._run_local_env_probe(
            {'GTK_USE_PORTAL': '1', 'GDK_DEBUG': 'vulkan'},
            ('--disable-gtk-portals=false',),
        ),
        ('1', 'vulkan'),
    )
    self.assertEqual(
        self._run_local_env_probe(
            {'GDK_DEBUG': 'vulkan'},
            ('--additional-command-env-vars', 'GTK_USE_PORTAL=1 GDK_DEBUG=opengl'),
        ),
        ('1', 'opengl'),
    )
    self.assertEqual(
        self._run_local_env_probe(
            {},
            ('--additional-command-env-vars', '-u GDK_DEBUG GTK_USE_PORTAL=1'),
        ),
        ('1', 'UNSET'),
    )

  def test_start_remote_command_argv_for_disable_gtk_portals_true_and_false(
      self,
  ) -> None:
    self.enter_context(
        mock.patch.object(
            wprs, 'ssh_keepalive_args', autospec=True, return_value=()
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'remote_socket_dir', autospec=True, return_value='/run/user/42'
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs.secrets,
            'token_hex',
            autospec=True,
            return_value='0123456789abcdef',
        )
    )
    fake_proc = mock.create_autospec(subprocess.Popen, instance=True)
    fake_proc.poll.return_value = None
    fake_proc.wait.return_value = 0
    mock_popen = self.enter_context(
        mock.patch.object(
            subprocess, 'Popen', autospec=True, return_value=fake_proc
        )
    )

    args_on = self.parse_args([
        '--additional-command-env-vars',
        'GDK_DEBUG=opengl GTK_USE_PORTAL=1',
        'myhost',
        'run',
        'gedit',
    ])
    self.assertEqual(
        wprs.start_remote_command(args_on, wprs.Capabilities(xwayland=False)), 0
    )
    ssh_cmd_on = mock_popen.call_args.args[0]
    remote_argv_on = shlex.split(ssh_cmd_on[-1])
    self.assertEqual(
        remote_argv_on[:6],
        [
            'sh',
            '-c',
            wprs._REMOTE_RUN_OUTER,
            '_',
            '/run/user/42/wprs-cmd-0123456789abcdef.pid',
            wprs._REMOTE_RUN_INNER_NO_GTK_PORTALS,
        ],
    )
    self.assertEqual(remote_argv_on[6], 'env')
    self.assertIn('GTK_USE_PORTAL=0', remote_argv_on[7:])
    self.assertLess(
        remote_argv_on.index('GTK_USE_PORTAL=0'),
        remote_argv_on.index('GTK_USE_PORTAL=1'),
    )
    self.assertLess(
        remote_argv_on.index('GDK_DEBUG=opengl'),
        remote_argv_on.index('gedit'),
    )

    args_off = self.parse_args(
        ['--disable-gtk-portals=false', 'myhost', 'run', 'gedit']
    )
    self.assertEqual(
        wprs.start_remote_command(args_off, wprs.Capabilities(xwayland=False)),
        0,
    )
    ssh_cmd_off = mock_popen.call_args.args[0]
    remote_argv_off = shlex.split(ssh_cmd_off[-1])
    self.assertEqual(
        remote_argv_off[:6],
        [
            'sh',
            '-c',
            wprs._REMOTE_RUN_OUTER,
            '_',
            '/run/user/42/wprs-cmd-0123456789abcdef.pid',
            wprs._REMOTE_RUN_INNER,
        ],
    )
    self.assertNotIn('GTK_USE_PORTAL=0', remote_argv_off)
    self.assertNotIn('GDK_DEBUG', ssh_cmd_off[-1])

  def test_start_remote_command_live_posix_shells_disable_gtk_portals(
      self,
  ) -> None:
    cases: tuple[
        tuple[dict[str, str], tuple[str, ...], tuple[str, str]], ...
    ] = (
        ({}, (), ('0', 'no-portals')),
        ({'GDK_DEBUG': ''}, (), ('0', 'no-portals')),
        ({'GDK_DEBUG': ' , : ; \t '}, (), ('0', 'no-portals')),
        ({'GDK_DEBUG': 'vulkan'}, (), ('0', 'vulkan,no-portals')),
        (
            {'GDK_DEBUG': 'gl-disable:vulkan'},
            (),
            ('0', 'gl-disable:vulkan,no-portals'),
        ),
        ({'GDK_DEBUG': 'vulkan:'}, (), ('0', 'vulkan,no-portals')),
        ({'GDK_DEBUG': 'vulkan,'}, (), ('0', 'vulkan,no-portals')),
        ({'GDK_DEBUG': 'no-portals'}, (), ('0', 'no-portals')),
        ({'GDK_DEBUG': 'vulkan:no-portals'}, (), ('0', 'vulkan:no-portals')),
        (
            {'GDK_DEBUG': 'vulkan;no-portals,gl-disable'},
            (),
            ('0', 'vulkan;no-portals,gl-disable'),
        ),
        ({'GDK_DEBUG': 'vulkan no-portals'}, (), ('0', 'vulkan no-portals')),
        ({'GDK_DEBUG': 'vulkan\tno-portals'}, (), ('0', 'vulkan\tno-portals')),
        (
            {'GDK_DEBUG': 'no-portals-extra'},
            (),
            ('0', 'no-portals-extra,no-portals'),
        ),
        (
            {'GDK_DEBUG': 'extra-no-portals'},
            (),
            ('0', 'extra-no-portals,no-portals'),
        ),
        (
            {'GDK_DEBUG': 'vulkan'},
            (
                '--additional-command-env-vars',
                'GDK_DEBUG=opengl GTK_USE_PORTAL=1',
            ),
            ('1', 'opengl'),
        ),
        (
            {},
            (
                '--additional-command-env-vars',
                'GDK_DEBUG=opengl GTK_USE_PORTAL=1',
            ),
            ('1', 'opengl'),
        ),
        ({}, ('--disable-gtk-portals=false',), ('UNSET', 'UNSET')),
        (
            {'GDK_DEBUG': 'vulkan', 'GTK_USE_PORTAL': '1'},
            ('--disable-gtk-portals=false',),
            ('1', 'vulkan'),
        ),
    )
    remote_dir = self.enter_context(tempfile.TemporaryDirectory())
    out_file = os.path.join(remote_dir, 'gtk_remote_env.txt')
    pidfile = f'{remote_dir}/wprs-cmd-abcdef0123456789.pid'
    self.enter_context(
        mock.patch.object(
            wprs, 'ssh_keepalive_args', autospec=True, return_value=()
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'remote_socket_dir', autospec=True, return_value=remote_dir
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs.secrets,
            'token_hex',
            autospec=True,
            return_value='abcdef0123456789',
        )
    )
    real_popen = subprocess.Popen
    active_shell = '/bin/sh'
    active_env: dict[str, str] = {}

    def fake_popen(
        cmd: list[str], **_kwargs: object
    ) -> subprocess.Popen[bytes]:
      return real_popen([active_shell, '-c', cmd[-1]], env=active_env)

    self.enter_context(
        mock.patch.object(
            subprocess, 'Popen', autospec=True, side_effect=fake_popen
        )
    )
    base_path = os.environ['PATH']
    for shell_name, shell_path, shim_dir in self._remote_shells():
      child_path = f'{shim_dir}:{base_path}' if shim_dir is not None else base_path
      active_shell = shell_path
      for remote_env, extra_cli_args, expected in cases:
        with self.subTest(
            shell=shell_name,
            remote_env=remote_env,
            extra_cli_args=extra_cli_args,
        ):
          active_env = {'PATH': child_path, **remote_env}
          args = self.parse_args([
              *extra_cli_args,
              'myhost',
              'run',
              '--',
              'sh',
              '-c',
              (
                  'printf "%s|%s" "${GTK_USE_PORTAL-UNSET}"'
                  ' "${GDK_DEBUG-UNSET}" > "$1"'
              ),
              '_',
              out_file,
          ])
          rc = wprs.start_remote_command(
              args, wprs.Capabilities(xwayland=False)
          )
          self.assertEqual(rc, 0)
          self.assertFalse(os.path.exists(pidfile))
          with open(out_file, 'r', encoding='utf-8') as f:
            portal, gdk_debug = f.read().split('|', 1)

          self.assertEqual((portal, gdk_debug), expected)


class CapabilitiesAndXwaylandDisplayTest(_WprsTestCase):

  def test_capabilities_from_json_handles_full_rust_payload_and_compat(
      self,
  ) -> None:
    full_rust_json = json.dumps({
        'xwayland': True,
        'xwayland_display': 101,
        'xwayland_xauthority': '/run/user/1000/wprsd-xauth.xauth',
        'server_instance_id': [165] * 16,
        'remote_host_id': [60] * 16,
        'tile_cache_session_id': [90] * 16,
        'tile_cache_resumed': True,
        'local_shm': True,
        'supported_video_codecs': ['Av1'],
        'future_unknown_field': {'nested': [1, 2, 3]},
    })
    self.assertEqual(
        wprs.Capabilities.from_json(full_rust_json),
        wprs.Capabilities(
            xwayland=True,
            xwayland_display=101,
            xwayland_xauthority='/run/user/1000/wprsd-xauth.xauth',
        ),
    )

    display_zero_json = json.dumps({
        'xwayland': True,
        'xwayland_display': 0,
        'server_instance_id': [0] * 16,
    })
    self.assertEqual(
        wprs.Capabilities.from_json(display_zero_json),
        wprs.Capabilities(xwayland=True, xwayland_display=0),
    )

    null_display_json = json.dumps({
        'xwayland': False,
        'xwayland_display': None,
        'server_instance_id': [0] * 16,
        'remote_host_id': [0] * 16,
        'tile_cache_session_id': [0] * 16,
        'tile_cache_resumed': False,
        'local_shm': False,
        'supported_video_codecs': [],
    })
    self.assertEqual(
        wprs.Capabilities.from_json(null_display_json),
        wprs.Capabilities(xwayland=False, xwayland_display=None),
    )

    omitted_display_json = json.dumps({
        'xwayland': True,
        'server_instance_id': [1] * 16,
    })
    self.assertEqual(
        wprs.Capabilities.from_json(omitted_display_json),
        wprs.Capabilities(xwayland=True, xwayland_display=None),
    )

    self.assertIsNone(wprs.Capabilities.from_json('null'))

  def test_capabilities_from_json_rejects_malformed_values(self) -> None:
    invalid_payloads = (
        '[]',
        '123',
        '"ok"',
        '{}',
        json.dumps({'xwayland': 'true'}),
        json.dumps({'xwayland': 1}),
        json.dumps({'xwayland': True, 'xwayland_display': True}),
        json.dumps({'xwayland': True, 'xwayland_display': False}),
        json.dumps({'xwayland': True, 'xwayland_display': ':101'}),
        json.dumps({'xwayland': True, 'xwayland_display': -1}),
        json.dumps({'xwayland': True, 'xwayland_xauthority': 123}),
        json.dumps({'xwayland': True, 'xwayland_xauthority': ''}),
        json.dumps({'xwayland': True, 'xwayland_xauthority': '/tmp/bad\npath'}),
    )
    for payload in invalid_payloads:
      with self.subTest(payload=payload):
        with self.assertRaises(ValueError):
          wprs.Capabilities.from_json(payload)

  def test_query_capabilities_parses_full_rust_json_over_unix_socket(
      self,
  ) -> None:
    ctrl_sock_path = os.path.join(self.runtime_dir, 'wprsc-ctrl-caps.sock')
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_wprs_control_socket_path',
            autospec=True,
            return_value=ctrl_sock_path,
        )
    )
    full_caps_payload = json.dumps({
        'xwayland': True,
        'xwayland_display': 101,
        'server_instance_id': [1] * 16,
        'remote_host_id': [2] * 16,
        'tile_cache_session_id': [3] * 16,
        'tile_cache_resumed': False,
        'local_shm': True,
        'supported_video_codecs': ['Av1'],
    })
    responses = [
        json.dumps({'status': 'Ok', 'payload': full_caps_payload}),
        json.dumps({'status': 'Ok', 'payload': 'null'}),
    ]
    received_commands: list[str] = []

    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(ctrl_sock_path)
    server.listen(2)
    self.addCleanup(server.close)

    def serve() -> None:
      for resp_line in responses:
        conn, _ = server.accept()
        with conn:
          with conn.makefile('rw', encoding='utf-8') as fp:
            received_commands.append(fp.readline())
            fp.write(f'{resp_line}\n')
            fp.flush()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()

    args = self.parse_args(['myhost', 'attach'])
    caps = wprs.query_capabilities(args)
    caps_none = wprs.query_capabilities(args)
    thread.join(timeout=5)
    self.assertFalse(thread.is_alive())
    self.assertEqual(
        received_commands, ['{"cmd":"caps"}\n', '{"cmd":"caps"}\n']
    )
    self.assertEqual(
        caps, wprs.Capabilities(xwayland=True, xwayland_display=101)
    )
    self.assertIsNone(caps_none)

  def test_resolve_xwayland_display_precedence(self) -> None:
    default_args = self.parse_args(['myhost', 'run', 'xclock'])
    self.assertIsNone(default_args.wprsd_xwayland_display)
    self.assertEqual(
        wprs.resolve_xwayland_display(
            default_args,
            wprs.Capabilities(xwayland=True, xwayland_display=101),
        ),
        ':101',
    )
    self.assertEqual(
        wprs.resolve_xwayland_display(
            default_args,
            wprs.Capabilities(xwayland=True, xwayland_display=0),
        ),
        ':0',
    )
    self.assertEqual(
        wprs.resolve_xwayland_display(
            default_args,
            wprs.Capabilities(xwayland=True, xwayland_display=None),
        ),
        ':100',
    )
    self.assertEqual(wprs.resolve_xwayland_display(default_args, None), ':100')

    override_args = self.parse_args(
        ['--wprsd-xwayland-display=:105', 'myhost', 'run', 'xclock']
    )
    self.assertEqual(
        wprs.resolve_xwayland_display(
            override_args,
            wprs.Capabilities(xwayland=True, xwayland_display=101),
        ),
        ':105',
    )
    self.assertEqual(
        wprs.resolve_xwayland_display(override_args, None),
        ':105',
    )

  def test_run_local_selects_advertised_override_and_fallback_display(
      self,
  ) -> None:
    self.enter_context(
        mock.patch.dict(
            os.environ,
            {
                'PATH': os.environ['PATH'],
                'XDG_RUNTIME_DIR': self.runtime_dir,
                'XCURSOR_SIZE': '24',
                'DISPLAY': ':0',
            },
            clear=True,
        )
    )
    out_file = os.path.join(self.runtime_dir, 'local_xwayland_display.txt')
    cases = (
        ([], wprs.Capabilities(xwayland=True, xwayland_display=101), ':101'),
        (
            ['--wprsd-xwayland-display=:105'],
            wprs.Capabilities(xwayland=True, xwayland_display=101),
            ':105',
        ),
        ([], wprs.Capabilities(xwayland=True, xwayland_display=None), ':100'),
    )
    mock_attach = self.enter_context(
        mock.patch.object(wprs, 'attach', autospec=True)
    )
    for extra_cli, caps, expected_display in cases:
      with self.subTest(extra_cli=extra_cli, caps=caps):
        mock_attach.return_value = caps
        args = self.parse_args([
            *extra_cli,
            'localhost',
            'run',
            '--',
            'sh',
            '-c',
            'printf "%s" "$DISPLAY" > "$1"',
            '_',
            out_file,
        ])
        self.assertEqual(wprs.run(args), 0)
        with open(out_file, 'r', encoding='utf-8') as f:
          self.assertEqual(f.read(), expected_display)

  def test_run_remote_selects_advertised_override_and_fallback_display(
      self,
  ) -> None:
    remote_dir = self.enter_context(tempfile.TemporaryDirectory())
    out_file = os.path.join(remote_dir, 'remote_xwayland_display.txt')
    self.enter_context(
        mock.patch.object(
            wprs, 'ssh_keepalive_args', autospec=True, return_value=()
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'remote_socket_dir', autospec=True, return_value=remote_dir
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs.secrets,
            'token_hex',
            autospec=True,
            return_value='feedface01234567',
        )
    )
    real_popen = subprocess.Popen

    def fake_popen(
        cmd: list[str], **_kwargs: object
    ) -> subprocess.Popen[bytes]:
      return real_popen(['sh', '-c', cmd[-1]])

    self.enter_context(
        mock.patch.object(
            subprocess, 'Popen', autospec=True, side_effect=fake_popen
        )
    )
    mock_attach = self.enter_context(
        mock.patch.object(wprs, 'attach', autospec=True)
    )
    cases = (
        ([], wprs.Capabilities(xwayland=True, xwayland_display=101), ':101'),
        (
            ['--wprsd-xwayland-display=:105'],
            wprs.Capabilities(xwayland=True, xwayland_display=101),
            ':105',
        ),
        ([], wprs.Capabilities(xwayland=True, xwayland_display=None), ':100'),
    )
    for extra_cli, caps, expected_display in cases:
      with self.subTest(extra_cli=extra_cli, caps=caps):
        mock_attach.return_value = caps
        args = self.parse_args([
            *extra_cli,
            'myhost',
            'run',
            '--',
            'sh',
            '-c',
            'printf "%s" "$DISPLAY" > "$1"',
            '_',
            out_file,
        ])
        self.assertEqual(wprs.run(args), 0)
        with open(out_file, 'r', encoding='utf-8') as f:
          self.assertEqual(f.read(), expected_display)

  def test_run_local_and_remote_forward_xwayland_xauthority(self) -> None:
    xauth_path = '/run/user/1000/wprsd-xauth-101.xauth'
    caps = wprs.Capabilities(
        xwayland=True,
        xwayland_display=101,
        xwayland_xauthority=xauth_path,
    )
    default_args = self.parse_args(['myhost', 'run', 'xclock'])
    self.assertEqual(
        wprs.resolve_xwayland_xauthority(default_args, caps), xauth_path
    )
    matching_override = self.parse_args(
        ['--wprsd-xwayland-display=:101', 'myhost', 'run', 'xclock']
    )
    self.assertEqual(
        wprs.resolve_xwayland_xauthority(matching_override, caps), xauth_path
    )
    other_override = self.parse_args(
        ['--wprsd-xwayland-display=:105', 'myhost', 'run', 'xclock']
    )
    self.assertIsNone(wprs.resolve_xwayland_xauthority(other_override, caps))

    self.enter_context(
        mock.patch.dict(
            os.environ,
            {
                'PATH': os.environ['PATH'],
                'XDG_RUNTIME_DIR': self.runtime_dir,
                'XCURSOR_SIZE': '24',
                'DISPLAY': ':0',
                'XAUTHORITY': '/host/old.xauth',
            },
            clear=True,
        )
    )
    out_file = os.path.join(self.runtime_dir, 'xauth_env.txt')
    mock_attach = self.enter_context(
        mock.patch.object(wprs, 'attach', autospec=True, return_value=caps)
    )
    local_args = self.parse_args([
        'localhost',
        'run',
        '--',
        'sh',
        '-c',
        'printf "%s|%s" "$DISPLAY" "$XAUTHORITY" > "$1"',
        '_',
        out_file,
    ])
    self.assertEqual(wprs.run(local_args), 0)
    with open(out_file, 'r', encoding='utf-8') as f:
      self.assertEqual(f.read(), f':101|{xauth_path}')

    remote_dir = self.enter_context(tempfile.TemporaryDirectory())
    remote_out = os.path.join(remote_dir, 'remote_xauth.txt')
    self.enter_context(
        mock.patch.object(
            wprs, 'ssh_keepalive_args', autospec=True, return_value=()
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'remote_socket_dir', autospec=True, return_value=remote_dir
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs.secrets,
            'token_hex',
            autospec=True,
            return_value='feedface01234567',
        )
    )
    real_popen = subprocess.Popen

    def fake_popen(
        cmd: list[str], **_kwargs: object
    ) -> subprocess.Popen[bytes]:
      return real_popen(['sh', '-c', cmd[-1]])

    self.enter_context(
        mock.patch.object(
            subprocess, 'Popen', autospec=True, side_effect=fake_popen
        )
    )
    mock_attach.return_value = caps
    remote_args = self.parse_args([
        'myhost',
        'run',
        '--',
        'sh',
        '-c',
        'printf "%s|%s" "$DISPLAY" "$XAUTHORITY" > "$1"',
        '_',
        remote_out,
    ])
    self.assertEqual(wprs.run(remote_args), 0)
    with open(remote_out, 'r', encoding='utf-8') as f:
      self.assertEqual(f.read(), f':101|{xauth_path}')


class QueryCapabilitiesRetryAndErrorTest(_WprsTestCase):

  def _make_session(
      self,
      args: argparse.Namespace,
      ctrl_sock: str,
      *,
      supervisor: str = 'detached',
      unit_name: str | None = None,
      pid: int | None = 12345,
      log_file: str | None = None,
  ) -> Any:
    return wprs.SessionRecord(
        version=1,
        destination=args.destination,
        destination_hash='aaaa1111bbbb2222cccc3333dddd4444',
        supervisor=supervisor,
        unit_name=unit_name,
        pid=pid,
        log_file=log_file,
        socket_path=os.path.join(self.runtime_dir, 'wprs_test.sock'),
        control_socket_path=ctrl_sock,
        wprsc_cmd=['wprsc'],
        wprsc_env=wprs.wprsc_env(False),
        ssh_tunnel_args=[],
        started_at='2026-12-07T15:00:00Z',
    )

  def _create_stale_socket(self, path: str) -> None:
    stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
      stale.bind(path)
    finally:
      stale.close()

  def test_retries_file_not_found_and_connection_refused_until_socket_ready(
      self,
  ) -> None:
    ctrl_sock = os.path.join(self.runtime_dir, 'wprsc-ctrl-startup.sock')
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_wprs_control_socket_path',
            autospec=True,
            return_value=ctrl_sock,
        )
    )
    args = self.parse_args(['myhost', 'attach'])
    session = self._make_session(
        args,
        ctrl_sock,
        log_file=os.path.join(self.state_dir, 'wprs', 'wprsc-startup.log'),
    )
    mock_alive = self.enter_context(
        mock.patch.object(
            wprs, 'is_session_alive', autospec=True, return_value=True
        )
    )
    received_commands: list[str] = []
    threads: list[threading.Thread] = []

    def serve_once(server: socket.socket) -> None:
      conn, _ = server.accept()
      with conn:
        with conn.makefile('rw', encoding='utf-8') as fp:
          received_commands.append(fp.readline())
          payload = json.dumps({'xwayland': True, 'xwayland_display': 102})
          resp = json.dumps({'status': 'Ok', 'payload': payload})
          fp.write(f'{resp}\n')
          fp.flush()

    sleep_count = 0

    def advance_startup(_seconds: float) -> None:
      nonlocal sleep_count
      sleep_count += 1
      if sleep_count == 1:
        # Transition from FileNotFoundError to ConnectionRefusedError.
        self._create_stale_socket(ctrl_sock)
      elif sleep_count == 2:
        # Bind and listen so the next attempt succeeds.
        os.unlink(ctrl_sock)
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.settimeout(5.0)
        server.bind(ctrl_sock)
        server.listen(1)
        self.addCleanup(server.close)
        thread = threading.Thread(target=serve_once, args=(server,), daemon=True)
        thread.start()
        threads.append(thread)

    mock_sleep = self.enter_context(
        mock.patch.object(
            time, 'sleep', autospec=True, side_effect=advance_startup
        )
    )

    caps = wprs.query_capabilities(args, session=session)

    self.assertEqual(len(threads), 1)
    threads[0].join(timeout=5)
    self.assertFalse(threads[0].is_alive())
    self.assertEqual(received_commands, ['{"cmd":"caps"}\n'])
    self.assertEqual(
        caps, wprs.Capabilities(xwayland=True, xwayland_display=102)
    )
    self.assertEqual(mock_sleep.mock_calls, [mock.call(1), mock.call(1)])
    self.assertEqual(
        mock_alive.mock_calls, [mock.call(session), mock.call(session)]
    )

  def test_fails_fast_when_detached_wprsc_exits_before_binding_socket(
      self,
  ) -> None:
    ctrl_sock = os.path.join(self.runtime_dir, 'wprsc-ctrl-missing.sock')
    log_file = os.path.join(self.state_dir, 'wprs', 'wprsc-dead.log')
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_wprs_control_socket_path',
            autospec=True,
            return_value=ctrl_sock,
        )
    )
    args = self.parse_args(['myhost', 'attach'])
    session = self._make_session(
        args, ctrl_sock, supervisor='detached', log_file=log_file
    )
    mock_alive = self.enter_context(
        mock.patch.object(
            wprs, 'is_session_alive', autospec=True, return_value=False
        )
    )
    mock_sleep = self.enter_context(
        mock.patch.object(time, 'sleep', autospec=True)
    )

    with self.assertRaises(RuntimeError) as ctx:
      wprs.query_capabilities(args, session=session)

    err = ctx.exception
    msg = str(err)
    self.assertIn('wprsc exited before becoming ready', msg)
    self.assertIn('wprs logs myhost', msg)
    self.assertIn(log_file, msg)
    self.assertIsNone(err.__cause__)
    self.assertTrue(err.__suppress_context__)
    formatted = ''.join(traceback.format_exception(type(err), err, None))
    self.assertNotIn('FileNotFoundError', formatted)
    self.assertEqual(mock_sleep.mock_calls, [])
    self.assertEqual(mock_alive.mock_calls, [mock.call(session)])

    stderr_buf = io.StringIO()
    self.enter_context(mock.patch.object(wprs, '_print_stacktrace', False))
    self.enter_context(mock.patch.object(sys, 'stderr', stderr_buf))
    wprs.exception_handler(RuntimeError, err, None)
    self.assertEqual(stderr_buf.getvalue(), f'RuntimeError: {msg}\n')

  def test_fails_fast_when_systemd_wprsc_exits_with_stale_socket(self) -> None:
    ctrl_sock = os.path.join(self.runtime_dir, 'wprsc-ctrl-stale.sock')
    self._create_stale_socket(ctrl_sock)
    unit_name = 'wprs-wprsc-aaaa1111bbbb.service'
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_wprs_control_socket_path',
            autospec=True,
            return_value=ctrl_sock,
        )
    )
    args = self.parse_args(['myhost', 'attach'])
    session = self._make_session(
        args,
        ctrl_sock,
        supervisor='systemd',
        unit_name=unit_name,
        log_file=None,
    )
    mock_alive = self.enter_context(
        mock.patch.object(
            wprs, 'is_session_alive', autospec=True, return_value=False
        )
    )
    mock_sleep = self.enter_context(
        mock.patch.object(time, 'sleep', autospec=True)
    )

    with self.assertRaisesRegex(
        RuntimeError,
        re.escape('wprsc exited before becoming ready.')
        + '.*'
        + re.escape('wprs logs myhost')
        + '.*'
        + re.escape(unit_name),
    ):
      wprs.query_capabilities(args, session=session)

    self.assertEqual(mock_sleep.mock_calls, [])
    self.assertEqual(mock_alive.mock_calls, [mock.call(session)])

  def test_fails_fast_when_wprsc_crashes_after_accept_with_empty_eof(
      self,
  ) -> None:
    ctrl_sock = os.path.join(self.runtime_dir, 'wprsc-ctrl-eof-dead.sock')
    log_file = os.path.join(self.state_dir, 'wprs', 'wprsc-eof.log')
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_wprs_control_socket_path',
            autospec=True,
            return_value=ctrl_sock,
        )
    )
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.settimeout(5.0)
    server.bind(ctrl_sock)
    server.listen(1)
    self.addCleanup(server.close)

    def accept_and_drop() -> None:
      conn, _ = server.accept()
      with conn:
        with conn.makefile('r', encoding='utf-8') as fp:
          fp.readline()

    thread = threading.Thread(target=accept_and_drop, daemon=True)
    thread.start()

    args = self.parse_args(['myhost', 'attach'])
    session = self._make_session(
        args, ctrl_sock, supervisor='detached', log_file=log_file
    )
    mock_alive = self.enter_context(
        mock.patch.object(
            wprs, 'is_session_alive', autospec=True, return_value=False
        )
    )
    mock_sleep = self.enter_context(
        mock.patch.object(time, 'sleep', autospec=True)
    )

    with self.assertRaisesRegex(
        RuntimeError,
        re.escape('wprsc exited before becoming ready.')
        + '.*'
        + re.escape('wprs logs myhost')
        + '.*'
        + re.escape(log_file),
    ):
      wprs.query_capabilities(args, session=session)

    thread.join(timeout=5)
    self.assertFalse(thread.is_alive())
    self.assertEqual(mock_sleep.mock_calls, [])
    self.assertEqual(mock_alive.mock_calls, [mock.call(session)])

  def test_exhausts_retries_with_actionable_error_when_alive_wprsc_never_binds(
      self,
  ) -> None:
    ctrl_sock = os.path.join(self.runtime_dir, 'wprsc-ctrl-never-bound.sock')
    log_file = os.path.join(self.state_dir, 'wprs', 'wprsc-alive.log')
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_wprs_control_socket_path',
            autospec=True,
            return_value=ctrl_sock,
        )
    )
    args = self.parse_args(['myhost', 'attach'])
    session = self._make_session(
        args, ctrl_sock, supervisor='detached', log_file=log_file
    )
    mock_alive = self.enter_context(
        mock.patch.object(
            wprs, 'is_session_alive', autospec=True, return_value=True
        )
    )
    mock_sleep = self.enter_context(
        mock.patch.object(time, 'sleep', autospec=True)
    )

    with self.assertRaisesRegex(
        RuntimeError,
        re.escape(f'wprsc did not respond on control socket {ctrl_sock}')
        + '.*'
        + re.escape('No such file or directory')
        + '.*'
        + re.escape('wprs logs myhost')
        + '.*'
        + re.escape(log_file),
    ):
      wprs.query_capabilities(args, session=session)

    self.assertEqual(mock_sleep.mock_calls, [mock.call(1)] * 10)
    self.assertEqual(mock_alive.mock_calls, [mock.call(session)] * 11)

  def test_exhausts_retries_without_session_reports_connection_refused(
      self,
  ) -> None:
    ctrl_sock = os.path.join(self.runtime_dir, 'wprsc-ctrl-refused.sock')
    self._create_stale_socket(ctrl_sock)
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_wprs_control_socket_path',
            autospec=True,
            return_value=ctrl_sock,
        )
    )
    mock_sleep = self.enter_context(
        mock.patch.object(time, 'sleep', autospec=True)
    )
    args = self.parse_args(['myhost', 'attach'])

    with self.assertRaisesRegex(
        RuntimeError,
        re.escape(f'wprsc did not respond on control socket {ctrl_sock}')
        + '.*'
        + re.escape('Connection refused')
        + '.*'
        + re.escape('wprs logs myhost'),
    ):
      wprs.query_capabilities(args)

    self.assertEqual(mock_sleep.mock_calls, [mock.call(1)] * 10)

  def test_empty_eof_retries_and_exhausts_cleanly_when_server_stays_alive(
      self,
  ) -> None:
    ctrl_sock = os.path.join(self.runtime_dir, 'wprsc-ctrl-eof-alive.sock')
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_wprs_control_socket_path',
            autospec=True,
            return_value=ctrl_sock,
        )
    )
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.settimeout(5.0)
    server.bind(ctrl_sock)
    server.listen(16)
    self.addCleanup(server.close)

    def accept_and_drop_all() -> None:
      for _ in range(11):
        conn, _ = server.accept()
        with conn:
          with conn.makefile('r', encoding='utf-8') as fp:
            fp.readline()

    thread = threading.Thread(target=accept_and_drop_all, daemon=True)
    thread.start()

    args = self.parse_args(['myhost', 'attach'])
    session = self._make_session(args, ctrl_sock, supervisor='detached')
    self.enter_context(
        mock.patch.object(
            wprs, 'is_session_alive', autospec=True, return_value=True
        )
    )
    mock_sleep = self.enter_context(
        mock.patch.object(time, 'sleep', autospec=True)
    )

    with self.assertRaisesRegex(
        RuntimeError,
        re.escape(
            f'wprsc did not respond on control socket {ctrl_sock}'
            ' (Control socket closed before returning a response.).'
        )
        + '.*'
        + re.escape('wprs logs myhost'),
    ):
      wprs.query_capabilities(args, session=session)

    thread.join(timeout=5)
    self.assertFalse(thread.is_alive())
    self.assertEqual(mock_sleep.mock_calls, [mock.call(1)] * 10)

  def test_socket_timeout_raises_actionable_error_without_retrying(
      self,
  ) -> None:
    ctrl_sock = os.path.join(self.runtime_dir, 'wprsc-ctrl-hung.sock')
    unit_name = 'wprs-wprsc-hung1111bbbb.service'
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_wprs_control_socket_path',
            autospec=True,
            return_value=ctrl_sock,
        )
    )
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.settimeout(5.0)
    server.bind(ctrl_sock)
    server.listen(1)
    self.addCleanup(server.close)
    release = threading.Event()

    def accept_and_hang() -> None:
      conn, _ = server.accept()
      with conn:
        with conn.makefile('r', encoding='utf-8') as fp:
          fp.readline()
          release.wait(timeout=5.0)

    thread = threading.Thread(target=accept_and_hang, daemon=True)
    thread.start()
    self.addCleanup(thread.join, 5.0)
    self.addCleanup(release.set)

    real_socket = socket.socket
    recorded_timeouts: list[float | None] = []

    class _ShortTimeoutSocket(real_socket):

      def settimeout(self, value: float | None) -> None:
        recorded_timeouts.append(value)
        super().settimeout(0.05)

    self.enter_context(
        mock.patch.object(
            socket, 'socket', autospec=True, side_effect=_ShortTimeoutSocket
        )
    )
    args = self.parse_args(['myhost', 'attach'])
    session = self._make_session(
        args, ctrl_sock, supervisor='systemd', unit_name=unit_name
    )
    mock_alive = self.enter_context(
        mock.patch.object(
            wprs, 'is_session_alive', autospec=True, return_value=True
        )
    )
    mock_sleep = self.enter_context(
        mock.patch.object(time, 'sleep', autospec=True)
    )

    with self.assertRaisesRegex(
        RuntimeError,
        re.escape(f'wprsc did not respond on control socket {ctrl_sock}')
        + '.*'
        + re.escape('timed out')
        + '.*'
        + re.escape('wprs logs myhost')
        + '.*'
        + re.escape(unit_name),
    ):
      wprs.query_capabilities(args, session=session)

    release.set()
    thread.join(timeout=5)
    self.assertFalse(thread.is_alive())
    self.assertEqual(recorded_timeouts, [10.0])
    self.assertEqual(mock_sleep.mock_calls, [])
    self.assertEqual(mock_alive.mock_calls, [mock.call(session)])

  def test_socket_timeout_reports_exited_when_session_dies(self) -> None:
    ctrl_sock = os.path.join(self.runtime_dir, 'wprsc-ctrl-hung-dead.sock')
    log_file = os.path.join(self.state_dir, 'wprs', 'wprsc-hung-dead.log')
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_wprs_control_socket_path',
            autospec=True,
            return_value=ctrl_sock,
        )
    )
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.settimeout(5.0)
    server.bind(ctrl_sock)
    server.listen(1)
    self.addCleanup(server.close)
    release = threading.Event()

    def accept_and_hang() -> None:
      conn, _ = server.accept()
      with conn:
        with conn.makefile('r', encoding='utf-8') as fp:
          fp.readline()
          release.wait(timeout=5.0)

    thread = threading.Thread(target=accept_and_hang, daemon=True)
    thread.start()
    self.addCleanup(thread.join, 5.0)
    self.addCleanup(release.set)

    real_socket = socket.socket

    class _ShortTimeoutSocket(real_socket):

      def settimeout(self, value: float | None) -> None:
        super().settimeout(0.05)

    self.enter_context(
        mock.patch.object(
            socket, 'socket', autospec=True, side_effect=_ShortTimeoutSocket
        )
    )
    args = self.parse_args(['myhost', 'attach'])
    session = self._make_session(
        args, ctrl_sock, supervisor='detached', log_file=log_file
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'is_session_alive', autospec=True, return_value=False
        )
    )
    mock_sleep = self.enter_context(
        mock.patch.object(time, 'sleep', autospec=True)
    )

    with self.assertRaisesRegex(
        RuntimeError,
        re.escape('wprsc exited before becoming ready.')
        + '.*'
        + re.escape('wprs logs myhost')
        + '.*'
        + re.escape(log_file),
    ):
      wprs.query_capabilities(args, session=session)

    release.set()
    thread.join(timeout=5)
    self.assertFalse(thread.is_alive())
    self.assertEqual(mock_sleep.mock_calls, [])


def _sample_build_info(schema_hash: str = 'abc123def456') -> dict[str, Any]:
  return {
      'version': '0.1.0',
      'schema_hash': schema_hash,
      'simd_tier': 'avx2+aes',
      'features': ['av1', 'dbus'],
  }


def _sample_server_info(schema_hash: str = 'abc123def456') -> dict[str, Any]:
  return {
      'build': _sample_build_info(schema_hash),
      'pid': 2222,
      'wayland_display': 'wprs-0',
      'xwayland_backend': 'xwayland-xdg-shell',
      'xwayland_display': 100,
      'dmabuf_mode': 'auto',
      'dmabuf_backend': 'inactive',
      'dmabuf_explicit_sync': False,
      'connected': True,
      'compression_mode': 'Lossless',
      'effective_compression_mode': 'Lossless',
      'adaptive_hybrid_enabled': True,
      'adaptive_tier': None,
      'video_mode_enabled': True,
      'peer_supports_av1': True,
      'session_locked': False,
      'file_dnd_enabled': False,
      'in_flight_frames': 1,
      'max_in_flight_frames': 3,
      'deferred_surfaces': 0,
      'deferred_surface_ids': [],
      'surface_count': 2,
      'shadow_buffers': {
          'raw_surfaces': 1,
          'raw_bytes': 262144,
          'dormant_surfaces': 1,
          'dormant_compressed_bytes': 16384,
          'dormant_uncompressed_bytes': 262144,
      },
      'tile_cache': {
          'enabled': True,
          'entries': 12,
          'max_entries': 4096,
          'l2_bytes': 65536,
          'l2_budget_bytes': 67108864,
          'small_entries': 4,
          'main_entries': 8,
          'ghost_entries': 2,
          'hits': 30,
          'misses': 15,
          'puts': 12,
          'evictions': 1,
          'resumed': False,
          'committed_seq': 7,
      },
      'link_estimator': {
          'samples': 10,
          'min_rtt_ms': 4.2,
          'ewma_rtt_ms': 5.1,
          'queue_delay_ms': 0.9,
          'ewma_bps': 500_000_000,
          'target_framerate_hz': 60,
          'video_active_surfaces': 0,
      },
      'frame_counters': {
          'idle_refresh_frames': 2,
          'idle_refresh_tiles': 5,
          'video_frames_encoded': 0,
          'video_idle_lossless_refreshes': 0,
      },
      'local_shm': {
          'active': False,
          'pool_id': 0,
          'pool_size_bytes': 0,
          'frames_sent': 0,
          'partial_damage_frames': 0,
          'slot_reuses': 0,
          'pool_resizes': 0,
          'slots_busy': 0,
          'slots_released': 0,
          'speshka_fallbacks': 0,
      },
      'local_dmabuf': {
          'active': False,
          'supports_explicit_sync': False,
          'host_format_count': 0,
          'cached_buffers': 0,
          'cached_timelines': 0,
          'held_commits': 0,
          'frames_sent': 0,
          'buffers_imported': 0,
          'timelines_imported': 0,
          'buffers_released': 0,
          'gles_readbacks_dispatched': 0,
      },
      'log_levels': {
          'stderr': 'info,wprs::server=debug',
          'file': None,
      },
  }


def _sample_client_info(
    schema_hash: str = 'abc123def456',
    server_info: dict[str, Any] | None = None,
    server_info_error: str | None = None,
) -> dict[str, Any]:
  return {
      'build': _sample_build_info(schema_hash),
      'pid': 1111,
      'connected': True,
      'transport_closed': False,
      'local_fd_channel_active': False,
      'session_locked': False,
      'compression_mode': 'Lossless',
      'capabilities': {
          'xwayland': True,
          'xwayland_display': 100,
          'server_instance_id': [1] * 16,
          'remote_host_id': [2] * 16,
          'tile_cache_session_id': [3] * 16,
          'tile_cache_resumed': False,
          'local_shm': False,
          'supported_video_codecs': ['Av1'],
      },
      'tile_cache': {
          'enabled': True,
          'l1_entries': 6,
          'l1_bytes': 1572864,
          'l1_budget_bytes': 134217728,
          'l2_entries': 12,
          'l2_max_entries': 4096,
          'l2_bytes': 65536,
          'l2_budget_bytes': 67108864,
          'small_entries': 4,
          'main_entries': 8,
          'resumed': False,
          'last_applied_seq': 7,
      },
      'local_shm_pools': 0,
      'local_dmabuf_buffers': 0,
      'local_dmabuf_timelines': 0,
      'surfaces': [{
          'client_id': 1,
          'remote_surface_id': 42,
          'host_object_id': 19,
          'role': 'toplevel',
          'size': [1280, 720],
          'buffer_kind': 'compressed',
      }],
      'server_info': server_info,
      'server_info_error': server_info_error,
      'log_levels': {
          'stderr': 'info',
          'file': 'trace',
      },
      'debug_overlay': False,
  }


class InfoCommandTest(_WprsTestCase):

  def _start_fake_ctrl_server(
      self, sock_path: str, replies: Sequence[dict[str, str]]
  ) -> tuple[list[dict[str, Any]], threading.Thread]:
    received: list[dict[str, Any]] = []
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    os.chmod(sock_path, 0o600)
    srv.listen(len(replies))
    self.addCleanup(srv.close)

    def serve() -> None:
      for reply in replies:
        conn, _ = srv.accept()
        with conn:
          with conn.makefile('rw', encoding='utf-8') as fp:
            received.append(json.loads(fp.readline()))
            fp.write(json.dumps(reply) + '\n')
            fp.flush()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    self.addCleanup(thread.join, 5.0)
    return received, thread

  def test_info_cli_parsing_supports_both_orders_and_validates_watch(
      self,
  ) -> None:
    parsed_no_dest = self.parse_args(['info'])
    self.assertEqual(parsed_no_dest.subcommands, 'info')
    self.assertIsNone(parsed_no_dest.destination)
    self.assertFalse(parsed_no_dest.json)
    self.assertIsNone(parsed_no_dest.watch)

    parsed_dest_first = self.parse_args(['myhost', 'info', '--json', '--watch'])
    self.assertEqual(parsed_dest_first.subcommands, 'info')
    self.assertEqual(parsed_dest_first.destination, 'myhost')
    self.assertTrue(parsed_dest_first.json)
    self.assertEqual(parsed_dest_first.watch, 1.0)

    parsed_subcmd_first = self.parse_args(
        ['info', 'myhost', '--watch', '0.5', '--json']
    )
    self.assertEqual(parsed_subcmd_first.subcommands, 'info')
    self.assertEqual(parsed_subcmd_first.destination, 'myhost')
    self.assertEqual(parsed_subcmd_first.watch, 0.5)
    self.assertTrue(parsed_subcmd_first.json)

    # Host named after top-level `list` works in unambiguous subcommand-first
    # order, while `list info` is not rewritten away from the `list` subcommand.
    parsed_info_list_host = self.parse_args(['info', 'list'])
    self.assertEqual(parsed_info_list_host.subcommands, 'info')
    self.assertEqual(parsed_info_list_host.destination, 'list')
    with contextlib.redirect_stderr(io.StringIO()):
      with self.assertRaises(SystemExit):
        self.parse_args(['list', 'info'])

    for bad_argv in (
        ['info', '--watch', '0'],
        ['info', '--watch', '-1'],
        ['info', '--watch', 'nan'],
        ['info', 'myhost', '--watch', 'abc'],
    ):
      with self.subTest(argv=bad_argv):
        with contextlib.redirect_stderr(io.StringIO()):
          with self.assertRaises(SystemExit):
            self.parse_args(bad_argv)

  def test_info_no_destination_inspects_local_env_sockets_and_sessions(
      self,
  ) -> None:
    wprsd_ctrl = os.path.join(self.runtime_dir, 'wprsd-ctrl.sock')
    server_info = _sample_server_info('schema-local-1')
    received, thread = self._start_fake_ctrl_server(
        wprsd_ctrl, [{'status': 'Ok', 'payload': json.dumps(server_info)}]
    )

    self.enter_context(
        mock.patch.object(
            wprs,
            '_probe_local_binary',
            autospec=True,
            side_effect=lambda b: {
                'path': f'/usr/bin/{os.path.basename(b)}',
                'build_info': _sample_build_info('schema-local-1'),
                'error': None,
            },
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_resolve_local_wprsd_binary_path',
            autospec=True,
            return_value='/usr/bin/wprsd',
        )
    )
    mock_start_wprsc = self.enter_context(
        mock.patch.object(wprs, 'start_wprsc', autospec=True)
    )
    mock_start_tunnel = self.enter_context(
        mock.patch.object(wprs, 'start_ssh_tunnel', autospec=True)
    )

    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
      rc = wprs.main(['info', '--json'])

    thread.join(timeout=5)
    self.assertEqual(rc, 0)
    self.assertEqual(received, [{'cmd': 'info'}])
    self.assertEqual(mock_start_wprsc.mock_calls, [])
    self.assertEqual(mock_start_tunnel.mock_calls, [])

    payload = json.loads(stdout.getvalue())
    self.assertIsNone(payload['destination'])
    self.assertTrue(payload['schema_match'])
    self.assertEqual(payload['server_info']['pid'], 2222)
    self.assertEqual(
        payload['local']['sockets']['wprsd-ctrl.sock']['kind'], 'socket'
    )
    self.assertEqual(
        payload['local']['sockets']['wprsd-ctrl.sock']['mode'], '0600'
    )
    self.assertTrue(
        payload['local']['sockets']['wprsd-ctrl.sock']['owner_matches']
    )

  def test_info_local_destination_queries_both_sockets_and_degrades_cleanly(
      self,
  ) -> None:
    wprsd_ctrl = os.path.join(self.runtime_dir, 'wprsd-ctrl.sock')
    server_info = _sample_server_info('schema-a')
    received_srv, srv_thread = self._start_fake_ctrl_server(
        wprsd_ctrl, [{'status': 'Ok', 'payload': json.dumps(server_info)}]
    )

    # wprsc is stopped (no wprsc-ctrl.sock), wprsd is running locally.
    self.enter_context(
        mock.patch.object(
            wprs,
            '_probe_local_binary',
            autospec=True,
            side_effect=lambda b: {
                'path': f'/usr/bin/{os.path.basename(b)}',
                'build_info': _sample_build_info('schema-a'),
                'error': None,
            },
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_resolve_local_wprsd_binary_path',
            autospec=True,
            return_value='/usr/bin/wprsd',
        )
    )
    mock_start_wprsc = self.enter_context(
        mock.patch.object(wprs, 'start_wprsc', autospec=True)
    )

    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
      rc = wprs.main(['localhost', 'info'])

    srv_thread.join(timeout=5)
    self.assertEqual(rc, 0)
    self.assertEqual(received_srv, [{'cmd': 'info'}])
    self.assertEqual(mock_start_wprsc.mock_calls, [])

    text = stdout.getvalue()
    self.assertIn('wprs info: localhost (local)', text)
    self.assertIn('Client (wprsc)', text)
    self.assertIn('stopped / unreachable', text)
    self.assertIn('Server (wprsd)', text)
    self.assertIn('schema   OK', text)

  def test_info_remote_running_detects_schema_mismatch_and_watch_skips_ssh_repeat(
      self,
  ) -> None:
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value='remote1234567890',
        )
    )
    args = self.parse_args(['myhost', 'info'])
    ctrl_sock = wprs.get_wprs_control_socket_path(args)
    srv_info = _sample_server_info('server-schema-999')
    cli_info = _sample_client_info('client-schema-111', server_info=srv_info)
    received, thread = self._start_fake_ctrl_server(
        ctrl_sock,
        [
            {'status': 'Ok', 'payload': json.dumps(cli_info)},
            {'status': 'Ok', 'payload': json.dumps(cli_info)},
        ],
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_probe_local_binary',
            autospec=True,
            return_value={
                'path': '/usr/bin/wprsc',
                'build_info': _sample_build_info('client-schema-111'),
                'error': None,
            },
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_check_ssh_control_master_silent',
            autospec=True,
            return_value=True,
        )
    )
    probe_stdout = (
        'REMOTE_UID=1000\n'
        'REMOTE_SOCKET_DIR=/run/user/1000\n'
        'ENV_WAYLAND_DISPLAY=wprs-0\n'
        'ENV_DISPLAY=:100\n'
        'ENV_XDG_RUNTIME_DIR=/run/user/1000\n'
        'WPRSD_PATH=/usr/local/bin/wprsd\n'
        f'WPRSD_BUILD_INFO={json.dumps(_sample_build_info("server-schema-999"))}\n'
        'SOCK_wprs.sock=/run/user/1000/wprs.sock|socket|600|1000\n'
        'SOCK_wprsd-ctrl.sock=/run/user/1000/wprsd-ctrl.sock|socket|600|1000\n'
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(
                args=['ssh'], returncode=0, stdout=probe_stdout, stderr=''
            ),
        )
    )
    mock_sleep = self.enter_context(
        mock.patch.object(
            time,
            'sleep',
            autospec=True,
            side_effect=[None, KeyboardInterrupt()],
        )
    )
    mock_start_tunnel = self.enter_context(
        mock.patch.object(wprs, 'start_ssh_tunnel', autospec=True)
    )

    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
      rc = wprs.main(['myhost', 'info', '--json', '--watch', '0.25'])

    thread.join(timeout=5)
    self.assertEqual(rc, 0)
    self.assertEqual(mock_start_tunnel.mock_calls, [])
    self.assertEqual(
        received,
        [
            {'cmd': 'info', 'include_server': True},
            {'cmd': 'info', 'include_server': True},
        ],
    )
    # Single read-only SSH probe on tick 1 only (NOT repeated on tick 2).
    self.assertEqual(len(mock_run.mock_calls), 1)
    ssh_argv = mock_run.mock_calls[0].args[0]
    self.assertIn('BatchMode=yes', ssh_argv)
    self.assertIn('ControlMaster=no', ssh_argv)
    self.assertIn('ControlPersist=no', ssh_argv)
    self.assertEqual(mock_sleep.mock_calls, [mock.call(0.25), mock.call(0.25)])

    ndjson_lines = stdout.getvalue().strip().splitlines()
    self.assertEqual(len(ndjson_lines), 2)
    snap1 = json.loads(ndjson_lines[0])
    self.assertFalse(snap1['schema_match'])
    self.assertEqual(snap1['server_info']['pid'], 2222)
    self.assertEqual(snap1['remote']['sockets']['wprs.sock']['mode'], '0600')
    self.assertTrue(snap1['remote']['sockets']['wprs.sock']['owner_matches'])

    human = wprs.format_info_human(snap1)
    self.assertIn('MISMATCH!', human)
    self.assertIn('client-schema-111', human)
    self.assertIn('server-schema-999', human)
    self.assertIn('1280x720', human)
    self.assertIn('  log=stderr=info; file=trace', human)
    self.assertIn('  log=stderr=info,wprs::server=debug', human)
    self.assertIn('overlay=off', human)

    snap_overlay_on = dict(snap1)
    snap_overlay_on['client_info'] = dict(cli_info, debug_overlay=True)
    self.assertIn('overlay=on', wprs.format_info_human(snap_overlay_on))

    snap_overlay_absent = dict(snap1)
    cli_no_overlay = dict(cli_info)
    del cli_no_overlay['debug_overlay']
    snap_overlay_absent['client_info'] = cli_no_overlay
    self.assertNotIn('overlay=', wprs.format_info_human(snap_overlay_absent))

  def test_info_remote_stopped_recovers_remote_wprsd_and_handles_ssh_failure(
      self,
  ) -> None:
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value='remote-stopped-1',
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_probe_local_binary',
            autospec=True,
            return_value={
                'path': '/usr/bin/wprsc',
                'build_info': _sample_build_info('same-schema'),
                'error': None,
            },
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_check_ssh_control_master_silent',
            autospec=True,
            return_value=False,
        )
    )
    srv_info = _sample_server_info('same-schema')
    probe_stdout = (
        'REMOTE_UID=1000\n'
        'REMOTE_SOCKET_DIR=/run/user/1000\n'
        'WPRSD_PATH=/usr/bin/wprsd\n'
        f'WPRSD_BUILD_INFO={json.dumps(_sample_build_info("same-schema"))}\n'
        'SOCK_wprs.sock=/run/user/1000/wprs.sock|socket|600|1000\n'
        'SOCK_wprsd-ctrl.sock=/run/user/1000/wprsd-ctrl.sock|socket|600|1000\n'
        f'WPRSD_INFO={json.dumps(srv_info)}\n'
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(
                args=['ssh'], returncode=0, stdout=probe_stdout, stderr=''
            ),
        )
    )

    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
      rc = wprs.main(['info', 'myhost', '--json'])

    self.assertEqual(rc, 0)
    snap = json.loads(stdout.getvalue())
    self.assertIsNone(snap['client_info'])
    self.assertEqual(snap['server_info']['pid'], 2222)
    self.assertTrue(snap['schema_match'])

    # Unreachable SSH degrades cleanly with exit 0 and clear error field.
    mock_run.return_value = subprocess.CompletedProcess(
        args=['ssh'],
        returncode=255,
        stdout='',
        stderr='Permission denied (publickey).',
    )
    stdout2 = io.StringIO()
    with contextlib.redirect_stdout(stdout2):
      rc2 = wprs.main(['info', 'myhost', '--json'])

    self.assertEqual(rc2, 0)
    snap2 = json.loads(stdout2.getvalue())
    self.assertFalse(snap2['remote']['reachable'])
    self.assertIn('Permission denied', snap2['remote']['error'])
    self.assertIsNone(snap2['schema_match'])


class CtlCommandTest(_WprsTestCase):

  def test_ctl_cli_parsing_validation_and_both_orders(self) -> None:
    p1 = self.parse_args(['myhost', 'ctl', 'mode', 'lossless'])
    self.assertEqual(p1.subcommands, 'ctl')
    self.assertEqual(p1.destination, 'myhost')
    self.assertEqual(p1.ctl_action, 'mode')
    self.assertEqual(p1.compression_mode, 'lossless')

    p2 = self.parse_args(
        ['ctl', 'myhost', 'mode', 'hybrid', '--quality', '75', '--subsamp', '420']
    )
    self.assertEqual(p2.subcommands, 'ctl')
    self.assertEqual(p2.destination, 'myhost')
    self.assertEqual(p2.compression_mode, 'hybrid')
    self.assertEqual(p2.quality, 75)
    self.assertEqual(p2.subsamp, '420')
    self.assertIsNone(p2.adaptive)

    p3 = self.parse_args(['myhost', 'ctl', 'mode', 'hybrid', '--adaptive'])
    self.assertIs(p3.adaptive, True)
    p4 = self.parse_args(['ctl', 'myhost', 'mode', 'hybrid', '--no-adaptive'])
    self.assertIs(p4.adaptive, False)

    p5 = self.parse_args(['myhost', 'ctl', 'mode', 'av1'])
    self.assertEqual(p5.subcommands, 'ctl')
    self.assertEqual(p5.destination, 'myhost')
    self.assertEqual(p5.ctl_action, 'mode')
    self.assertEqual(p5.compression_mode, 'av1')

    p6 = self.parse_args(['ctl', 'myhost', 'mode', 'av1'])
    self.assertEqual(p6.compression_mode, 'av1')

    for bad_argv in (
        ['myhost', 'ctl'],
        ['myhost', 'ctl', 'mode', 'lossless', '--quality', '80'],
        ['myhost', 'ctl', 'mode', 'lossless', '--subsamp', '420'],
        ['myhost', 'ctl', 'mode', 'lossless', '--adaptive'],
        ['myhost', 'ctl', 'mode', 'lossless', '--no-adaptive'],
        ['myhost', 'ctl', 'mode', 'av1', '--quality', '80'],
        ['myhost', 'ctl', 'mode', 'av1', '--subsamp', '420'],
        ['myhost', 'ctl', 'mode', 'av1', '--adaptive'],
        ['myhost', 'ctl', 'mode', 'av1', '--no-adaptive'],
        ['myhost', 'ctl', 'mode', 'hybrid', '--adaptive', '--no-adaptive'],
        ['myhost', 'ctl', 'mode', 'hybrid', '--quality', '0'],
        ['myhost', 'ctl', 'mode', 'hybrid', '--quality', '101'],
        ['myhost', 'ctl', 'mode', 'hybrid', '--subsamp', '411'],
    ):
      with self.subTest(argv=bad_argv):
        with contextlib.redirect_stderr(io.StringIO()):
          with self.assertRaises(SystemExit):
            self.parse_args(bad_argv)

  def test_ctl_mode_sends_typed_json_requests_and_reports_active_mode(
      self,
  ) -> None:
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value='ctlhash123456',
        )
    )
    args = self.parse_args(['myhost', 'ctl', 'mode', 'lossless'])
    ctrl_sock = wprs.get_wprs_control_socket_path(args)

    received: list[dict[str, Any]] = []
    replies = [
        {'status': 'Ok', 'payload': '"Lossless"'},
        {
            'status': 'Ok',
            'payload': json.dumps(
                {'Hybrid': {'quality': 90, 'subsamp': 'Sub444'}}
            ),
        },
        {
            'status': 'Ok',
            'payload': json.dumps(
                {'Hybrid': {'quality': 80, 'subsamp': 'Sub420'}}
            ),
        },
        {
            'status': 'Ok',
            'payload': json.dumps(
                {'Hybrid': {'quality': 90, 'subsamp': 'Sub444'}}
            ),
        },
        {'status': 'Ok', 'payload': '"Video"'},
    ]
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(ctrl_sock)
    srv.listen(len(replies))
    self.addCleanup(srv.close)

    def serve() -> None:
      for reply in replies:
        conn, _ = srv.accept()
        with conn:
          with conn.makefile('rw', encoding='utf-8') as fp:
            received.append(json.loads(fp.readline()))
            fp.write(json.dumps(reply) + '\n')
            fp.flush()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    self.addCleanup(thread.join, 5.0)

    out1 = io.StringIO()
    with contextlib.redirect_stdout(out1):
      rc1 = wprs.main(['myhost', 'ctl', 'mode', 'lossless'])

    out2 = io.StringIO()
    with contextlib.redirect_stdout(out2):
      rc2 = wprs.main(['ctl', 'myhost', 'mode', 'hybrid'])

    out3 = io.StringIO()
    with contextlib.redirect_stdout(out3):
      rc3 = wprs.main([
          'myhost',
          'ctl',
          'mode',
          'hybrid',
          '--quality',
          '80',
          '--subsamp',
          '420',
          '--no-adaptive',
      ])

    out4 = io.StringIO()
    with contextlib.redirect_stdout(out4):
      rc4 = wprs.main(['ctl', 'myhost', 'mode', 'hybrid', '--adaptive'])

    out5 = io.StringIO()
    with contextlib.redirect_stdout(out5):
      rc5 = wprs.main(['ctl', 'myhost', 'mode', 'av1'])

    thread.join(timeout=5)
    self.assertEqual((rc1, rc2, rc3, rc4, rc5), (0, 0, 0, 0, 0))
    self.assertEqual(
        received,
        [
            {'cmd': 'set_compression_mode', 'mode': 'Lossless'},
            {
                'cmd': 'set_compression_mode',
                'mode': {'Hybrid': {'quality': 90, 'subsamp': 'Sub444'}},
            },
            {
                'cmd': 'set_compression_mode',
                'mode': {'Hybrid': {'quality': 80, 'subsamp': 'Sub420'}},
                'adaptive_hybrid': False,
            },
            {
                'cmd': 'set_compression_mode',
                'mode': {'Hybrid': {'quality': 90, 'subsamp': 'Sub444'}},
                'adaptive_hybrid': True,
            },
            {'cmd': 'set_compression_mode', 'mode': 'Video'},
        ],
    )
    self.assertIn('lossless', out1.getvalue())
    self.assertIn('quality=90, subsamp=444', out2.getvalue())
    self.assertIn('quality=80, subsamp=420', out3.getvalue())
    self.assertIn('adaptive=off', out3.getvalue())
    self.assertIn('adaptive=on', out4.getvalue())
    self.assertIn('av1', out5.getvalue())

  def test_info_formats_av1_mode_encoder_pool_and_video_only(self) -> None:
    self.assertEqual(wprs._format_compression_mode('Video'), 'av1')
    server_info = _sample_server_info()
    server_info['compression_mode'] = 'Video'
    server_info['effective_compression_mode'] = 'Video'
    server_info['av1_encoders_active'] = 2
    server_info['av1_encoders_max'] = 4
    server_info['client_video_only'] = True
    client_info = _sample_client_info(server_info=server_info)
    client_info['compression_mode'] = 'Video'
    rendered = wprs.format_info_human({
        'destination': 'myhost',
        'schema_match': True,
        'client_info': client_info,
        'server_info': server_info,
    })
    self.assertIn('mode=av1', rendered)
    self.assertIn('av1_encoders=2/4', rendered)
    self.assertIn('video_only=True', rendered)

  def test_ctl_mode_errors_clearly_when_session_is_not_attached(self) -> None:
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value='ctl-missing-sock',
        )
    )
    mock_start_wprsc = self.enter_context(
        mock.patch.object(wprs, 'start_wprsc', autospec=True)
    )
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
      rc = wprs.main(['myhost', 'ctl', 'mode', 'hybrid', '--quality', '85'])

    self.assertEqual(rc, 1)
    self.assertEqual(mock_start_wprsc.mock_calls, [])
    self.assertIn('wprs attach myhost', stderr.getvalue())

  def test_ctl_mode_treats_connection_refused_as_inactive_socket(self) -> None:
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value='ctl-stale-sock',
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_send_control_request',
            autospec=True,
            side_effect=ConnectionRefusedError('stale socket'),
        )
    )
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
      rc = wprs.main(['ctl', 'myhost', 'mode', 'lossless'])

    self.assertEqual(rc, 1)
    self.assertIn('No active wprsc control socket found', stderr.getvalue())
    self.assertIn('wprs attach myhost', stderr.getvalue())

  def test_info_ssh_probes_pass_double_dash_tunnel_args_and_no_persist(
      self,
  ) -> None:
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(
                args=['ssh'], returncode=0, stdout='', stderr=''
            ),
        )
    )
    args = self.parse_args(
        ['--additional-ssh-tunnel-args=-p 2222', 'info', 'myhost']
    )
    self.assertTrue(wprs._check_ssh_control_master_silent(args))
    check_argv = mock_run.call_args.args[0]
    self.assertIn('-p', check_argv)
    self.assertIn('2222', check_argv)
    self.assertEqual(check_argv[-2:], ['--', 'myhost'])

    mock_run.reset_mock()
    wprs._probe_remote_doctor(args, need_server_info=False, control_master_up=False)
    probe_argv = mock_run.call_args.args[0]
    self.assertIn('ControlMaster=no', probe_argv)
    self.assertIn('ControlPersist=no', probe_argv)
    self.assertIn('-p', probe_argv)
    self.assertIn('2222', probe_argv)
    dash_idx = probe_argv.index('--')
    self.assertEqual(probe_argv[dash_idx + 1], 'myhost')

  def test_ctl_log_level_cli_parsing_both_orders_and_validation(self) -> None:
    p1 = self.parse_args(['myhost', 'ctl', 'log-level', 'debug'])
    self.assertEqual(p1.subcommands, 'ctl')
    self.assertEqual(p1.destination, 'myhost')
    self.assertEqual(p1.ctl_action, 'log-level')
    self.assertEqual(p1.log_filter, 'debug')
    self.assertEqual(p1.log_target, 'all')
    self.assertEqual(p1.log_daemon, 'both')

    p2 = self.parse_args([
        'ctl',
        'myhost',
        'log-level',
        'info,wprs::server=debug,wprs::client::decode_worker=trace',
        '--target',
        'stderr',
        '--daemon',
        'server',
    ])
    self.assertEqual(p2.subcommands, 'ctl')
    self.assertEqual(p2.destination, 'myhost')
    self.assertEqual(p2.ctl_action, 'log-level')
    self.assertEqual(
        p2.log_filter,
        'info,wprs::server=debug,wprs::client::decode_worker=trace',
    )
    self.assertEqual(p2.log_target, 'stderr')
    self.assertEqual(p2.log_daemon, 'server')

    for bad_argv in (
        ['myhost', 'ctl', 'log-level'],
        ['myhost', 'ctl', 'log-level', 'debug', '--target', 'stdout'],
        ['myhost', 'ctl', 'log-level', 'debug', '--daemon', 'all'],
    ):
      with self.subTest(argv=bad_argv):
        with contextlib.redirect_stderr(io.StringIO()):
          with self.assertRaises(SystemExit):
            self.parse_args(bad_argv)

  def test_ctl_log_level_sends_requests_for_all_scopes_and_targets(
      self,
  ) -> None:
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value='ctlloghash123',
        )
    )
    args = self.parse_args(['myhost', 'ctl', 'log-level', 'debug'])
    ctrl_sock = wprs.get_wprs_control_socket_path(args)

    received: list[dict[str, Any]] = []
    replies = [
        {
            'status': 'Ok',
            'payload': json.dumps({
                'client': {'stderr': 'debug', 'file': 'debug'},
                'server': {'stderr': 'debug', 'file': None},
            }),
        },
        {
            'status': 'Ok',
            'payload': json.dumps({
                'client': {'stderr': 'info', 'file': 'trace'},
                'server': None,
            }),
        },
        {
            'status': 'Ok',
            'payload': json.dumps({
                'client': None,
                'server': {'stderr': 'info,wprs::server=debug', 'file': None},
            }),
        },
        {
            'status': 'Err',
            'payload': "Invalid log level 'deubg'.",
        },
    ]
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(ctrl_sock)
    srv.listen(len(replies))
    self.addCleanup(srv.close)

    def serve() -> None:
      for reply in replies:
        conn, _ = srv.accept()
        with conn:
          with conn.makefile('rw', encoding='utf-8') as fp:
            received.append(json.loads(fp.readline()))
            fp.write(json.dumps(reply) + '\n')
            fp.flush()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    self.addCleanup(thread.join, 5.0)

    out1 = io.StringIO()
    with contextlib.redirect_stdout(out1):
      rc1 = wprs.main(['myhost', 'ctl', 'log-level', 'debug'])

    out2 = io.StringIO()
    with contextlib.redirect_stdout(out2):
      rc2 = wprs.main([
          'ctl',
          'myhost',
          'log-level',
          'trace',
          '--target',
          'file',
          '--daemon',
          'client',
      ])

    out3 = io.StringIO()
    with contextlib.redirect_stdout(out3):
      rc3 = wprs.main([
          'myhost',
          'ctl',
          'log-level',
          'info,wprs::server=debug',
          '--target',
          'stderr',
          '--daemon',
          'server',
      ])

    err4 = io.StringIO()
    with contextlib.redirect_stderr(err4):
      rc4 = wprs.main(['myhost', 'ctl', 'log-level', 'deubg'])

    thread.join(timeout=5)
    self.assertEqual((rc1, rc2, rc3, rc4), (0, 0, 0, 1))
    self.assertEqual(
        received,
        [
            {
                'cmd': 'set_log_level',
                'filter': 'debug',
                'target': 'all',
                'scope': 'both',
            },
            {
                'cmd': 'set_log_level',
                'filter': 'trace',
                'target': 'file',
                'scope': 'client',
            },
            {
                'cmd': 'set_log_level',
                'filter': 'info,wprs::server=debug',
                'target': 'stderr',
                'scope': 'server',
            },
            {
                'cmd': 'set_log_level',
                'filter': 'deubg',
                'target': 'all',
                'scope': 'both',
            },
        ],
    )
    self.assertIn(
        'wprsc (stderr=debug; file=debug), wprsd (stderr=debug)',
        out1.getvalue(),
    )
    self.assertIn('wprsc (stderr=info; file=trace)', out2.getvalue())
    self.assertIn('wprsd (stderr=info,wprs::server=debug)', out3.getvalue())
    self.assertIn('deubg', err4.getvalue())

  def test_ctl_log_level_local_detached_wprsd_fallback_and_missing_errors(
      self,
  ) -> None:
    wprsd_ctrl = os.path.join(self.runtime_dir, 'wprsd-ctrl.sock')
    received: list[dict[str, Any]] = []
    replies = [
        {
            'status': 'Ok',
            'payload': json.dumps(
                {'stderr': 'info,wprs::server=trace', 'file': None}
            ),
        },
        {
            'status': 'Err',
            'payload': 'No --log-file is configured for this process.',
        },
    ]
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(wprsd_ctrl)
    srv.listen(len(replies))
    self.addCleanup(srv.close)

    def serve() -> None:
      for reply in replies:
        conn, _ = srv.accept()
        with conn:
          with conn.makefile('rw', encoding='utf-8') as fp:
            received.append(json.loads(fp.readline()))
            fp.write(json.dumps(reply) + '\n')
            fp.flush()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    self.addCleanup(thread.join, 5.0)

    # Local destination + `--daemon server` falls back to `wprsd-ctrl.sock`
    # when `wprsc-ctrl.sock` is absent.
    out1 = io.StringIO()
    with contextlib.redirect_stdout(out1):
      rc1 = wprs.main([
          'localhost',
          'ctl',
          'log-level',
          'info,wprs::server=trace',
          '--daemon',
          'server',
      ])

    err2 = io.StringIO()
    with contextlib.redirect_stderr(err2):
      rc2 = wprs.main([
          'ctl',
          'localhost',
          'log-level',
          'debug',
          '--target',
          'file',
          '--daemon',
          'server',
      ])

    thread.join(timeout=5)
    self.assertEqual((rc1, rc2), (0, 1))
    self.assertEqual(
        received,
        [
            {
                'cmd': 'set_log_level',
                'filter': 'info,wprs::server=trace',
                'target': 'all',
            },
            {
                'cmd': 'set_log_level',
                'filter': 'debug',
                'target': 'file',
            },
        ],
    )
    self.assertIn('wprsd (stderr=info,wprs::server=trace)', out1.getvalue())
    self.assertIn('--log-file', err2.getvalue())

    # Local `--daemon both` still requires an attached `wprsc-ctrl.sock`.
    err3 = io.StringIO()
    with contextlib.redirect_stderr(err3):
      rc3 = wprs.main(['localhost', 'ctl', 'log-level', 'debug'])

    self.assertEqual(rc3, 1)
    self.assertIn('wprs attach localhost', err3.getvalue())

    # When both local sockets are absent, `--daemon server` reports both paths.
    os.unlink(wprsd_ctrl)
    err4 = io.StringIO()
    with contextlib.redirect_stderr(err4):
      rc4 = wprs.main(
          ['localhost', 'ctl', 'log-level', 'debug', '--daemon', 'server']
      )

    self.assertEqual(rc4, 1)
    self.assertIn('wprsd-ctrl.sock', err4.getvalue())

  def test_ctl_log_level_server_falls_back_on_stale_connection_refused_socket(
      self,
  ) -> None:
    mock_send = self.enter_context(
        mock.patch.object(
            wprs,
            '_send_control_request',
            autospec=True,
            side_effect=[
                ConnectionRefusedError('stale socket'),
                '{"stderr":"debug","file":null}',
            ],
        )
    )
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
      rc = wprs.main(
          ['ctl', 'localhost', 'log-level', 'debug', '--daemon', 'server']
      )

    self.assertEqual(rc, 0)
    self.assertEqual(len(mock_send.mock_calls), 2)
    self.assertTrue(mock_send.mock_calls[1].args[0].endswith('wprsd-ctrl.sock'))
    self.assertIn('wprsd (stderr=debug)', stdout.getvalue())

  def test_ctl_debug_overlay_cli_parsing_both_orders_and_validation(
      self,
  ) -> None:
    p_default = self.parse_args(['myhost', 'ctl', 'debug-overlay'])
    self.assertEqual(p_default.subcommands, 'ctl')
    self.assertEqual(p_default.destination, 'myhost')
    self.assertEqual(p_default.ctl_action, 'debug-overlay')
    self.assertEqual(p_default.overlay_action, 'toggle')

    p_on = self.parse_args(['ctl', 'myhost', 'debug-overlay', 'on'])
    self.assertEqual(p_on.subcommands, 'ctl')
    self.assertEqual(p_on.destination, 'myhost')
    self.assertEqual(p_on.ctl_action, 'debug-overlay')
    self.assertEqual(p_on.overlay_action, 'on')

    p_off = self.parse_args(['myhost', 'ctl', 'debug-overlay', 'off'])
    self.assertEqual(p_off.overlay_action, 'off')

    p_toggle = self.parse_args(['ctl', 'myhost', 'debug-overlay', 'toggle'])
    self.assertEqual(p_toggle.overlay_action, 'toggle')

    for bad_argv in (
        ['myhost', 'ctl', 'debug-overlay', 'maybe'],
        ['ctl', 'myhost', 'debug-overlay', 'on', 'extra'],
    ):
      with self.subTest(argv=bad_argv):
        with contextlib.redirect_stderr(io.StringIO()):
          with self.assertRaises(SystemExit):
            self.parse_args(bad_argv)

  def test_ctl_debug_overlay_sends_requests_and_handles_errors(self) -> None:
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value='ctloverlayhash123',
        )
    )
    args = self.parse_args(['myhost', 'ctl', 'debug-overlay'])
    ctrl_sock = wprs.get_wprs_control_socket_path(args)

    received: list[dict[str, Any]] = []
    replies = [
        {'status': 'Ok', 'payload': json.dumps({'enabled': True})},
        {'status': 'Ok', 'payload': json.dumps({'enabled': False})},
        {'status': 'Ok', 'payload': json.dumps({'enabled': True})},
        {'status': 'Ok', 'payload': json.dumps({'enabled': False})},
        {'status': 'Err', 'payload': 'wprsc is shutting down.'},
    ]
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(ctrl_sock)
    srv.listen(len(replies))
    self.addCleanup(srv.close)

    def serve() -> None:
      for reply in replies:
        conn, _ = srv.accept()
        with conn:
          with conn.makefile('rw', encoding='utf-8') as fp:
            received.append(json.loads(fp.readline()))
            fp.write(json.dumps(reply) + '\n')
            fp.flush()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    self.addCleanup(thread.join, 5.0)

    out1 = io.StringIO()
    with contextlib.redirect_stdout(out1):
      rc1 = wprs.main(['myhost', 'ctl', 'debug-overlay', 'on'])

    out2 = io.StringIO()
    with contextlib.redirect_stdout(out2):
      rc2 = wprs.main(['ctl', 'myhost', 'debug-overlay', 'off'])

    out3 = io.StringIO()
    with contextlib.redirect_stdout(out3):
      rc3 = wprs.main(['myhost', 'ctl', 'debug-overlay'])

    out4 = io.StringIO()
    with contextlib.redirect_stdout(out4):
      rc4 = wprs.main(['ctl', 'myhost', 'debug-overlay', 'toggle'])

    err5 = io.StringIO()
    with contextlib.redirect_stderr(err5):
      rc5 = wprs.main(['myhost', 'ctl', 'debug-overlay', 'on'])

    thread.join(timeout=5)
    self.assertEqual((rc1, rc2, rc3, rc4, rc5), (0, 0, 0, 0, 1))
    self.assertEqual(
        received,
        [
            {'cmd': 'set_debug_overlay', 'action': 'on'},
            {'cmd': 'set_debug_overlay', 'action': 'off'},
            {'cmd': 'set_debug_overlay', 'action': 'toggle'},
            {'cmd': 'set_debug_overlay', 'action': 'toggle'},
            {'cmd': 'set_debug_overlay', 'action': 'on'},
        ],
    )
    self.assertEqual(out1.getvalue().strip(), 'debug-overlay: on')
    self.assertEqual(out2.getvalue().strip(), 'debug-overlay: off')
    self.assertEqual(out3.getvalue().strip(), 'debug-overlay: on')
    self.assertEqual(out4.getvalue().strip(), 'debug-overlay: off')
    self.assertIn('shutting down', err5.getvalue())

    # Missing control socket returns exit code 1 with an actionable attach hint.
    os.unlink(ctrl_sock)
    err_missing = io.StringIO()
    with contextlib.redirect_stderr(err_missing):
      rc_missing = wprs.main(['myhost', 'ctl', 'debug-overlay'])

    self.assertEqual(rc_missing, 1)
    self.assertIn('wprs attach myhost', err_missing.getvalue())

    # Stale socket (ConnectionRefusedError) also prints the attach hint.
    self.enter_context(
        mock.patch.object(
            wprs,
            '_send_control_request',
            autospec=True,
            side_effect=ConnectionRefusedError('stale socket'),
        )
    )
    err_stale = io.StringIO()
    with contextlib.redirect_stderr(err_stale):
      rc_stale = wprs.main(['myhost', 'ctl', 'debug-overlay'])

    self.assertEqual(rc_stale, 1)
    self.assertIn('wprs attach myhost', err_stale.getvalue())

  def test_ctl_fullscreen_cli_parsing_both_orders_and_validation(
      self,
  ) -> None:
    p_default = self.parse_args(['myhost', 'ctl', 'fullscreen'])
    self.assertEqual(p_default.subcommands, 'ctl')
    self.assertEqual(p_default.destination, 'myhost')
    self.assertEqual(p_default.ctl_action, 'fullscreen')
    self.assertEqual(p_default.fullscreen_action, 'toggle')
    self.assertFalse(p_default.json)

    p_on = self.parse_args(['ctl', 'myhost', 'fullscreen', 'on'])
    self.assertEqual(p_on.subcommands, 'ctl')
    self.assertEqual(p_on.destination, 'myhost')
    self.assertEqual(p_on.ctl_action, 'fullscreen')
    self.assertEqual(p_on.fullscreen_action, 'on')
    self.assertFalse(p_on.json)

    p_off_json = self.parse_args(
        ['myhost', 'ctl', 'fullscreen', 'off', '--json']
    )
    self.assertEqual(p_off_json.fullscreen_action, 'off')
    self.assertTrue(p_off_json.json)

    p_toggle = self.parse_args(['ctl', 'myhost', 'fullscreen', 'toggle'])
    self.assertEqual(p_toggle.fullscreen_action, 'toggle')

    for bad_argv in (
        ['myhost', 'ctl', 'fullscreen', 'maybe'],
        ['ctl', 'myhost', 'fullscreen', 'on', 'extra'],
    ):
      with self.subTest(argv=bad_argv):
        with contextlib.redirect_stderr(io.StringIO()):
          with self.assertRaises(SystemExit):
            self.parse_args(bad_argv)

  def test_ctl_fullscreen_sends_requests_human_json_and_errors(self) -> None:
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value='ctlfullscreenhash123',
        )
    )
    args = self.parse_args(['myhost', 'ctl', 'fullscreen'])
    ctrl_sock = wprs.get_wprs_control_socket_path(args)

    received: list[dict[str, Any]] = []
    replies = [
        {
            'status': 'Ok',
            'payload': json.dumps({'enabled': True, 'updated_toplevels': 2}),
        },
        {
            'status': 'Ok',
            'payload': json.dumps({'enabled': False, 'updated_toplevels': 1}),
        },
        {
            'status': 'Ok',
            'payload': json.dumps({'enabled': True, 'updated_toplevels': 0}),
        },
        {
            'status': 'Ok',
            'payload': json.dumps({'enabled': False, 'updated_toplevels': 3}),
        },
        {'status': 'Err', 'payload': 'wprsc is shutting down.'},
    ]
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(ctrl_sock)
    srv.listen(len(replies))
    self.addCleanup(srv.close)

    def serve() -> None:
      for reply in replies:
        conn, _ = srv.accept()
        with conn:
          with conn.makefile('rw', encoding='utf-8') as fp:
            received.append(json.loads(fp.readline()))
            fp.write(json.dumps(reply) + '\n')
            fp.flush()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    self.addCleanup(thread.join, 5.0)

    out1 = io.StringIO()
    with contextlib.redirect_stdout(out1):
      rc1 = wprs.main(['myhost', 'ctl', 'fullscreen', 'on'])

    out2 = io.StringIO()
    with contextlib.redirect_stdout(out2):
      rc2 = wprs.main(['myhost', 'ctl', 'fullscreen', 'off'])

    out3 = io.StringIO()
    with contextlib.redirect_stdout(out3):
      rc3 = wprs.main(['myhost', 'ctl', 'fullscreen'])

    out4 = io.StringIO()
    with contextlib.redirect_stdout(out4):
      rc4 = wprs.main(['ctl', 'myhost', 'fullscreen', 'toggle', '--json'])

    err5 = io.StringIO()
    with contextlib.redirect_stderr(err5):
      rc5 = wprs.main(['myhost', 'ctl', 'fullscreen', 'on'])

    thread.join(timeout=5)
    self.assertEqual((rc1, rc2, rc3, rc4, rc5), (0, 0, 0, 0, 1))
    self.assertEqual(
        received,
        [
            {'cmd': 'set_fullscreen', 'action': 'on'},
            {'cmd': 'set_fullscreen', 'action': 'off'},
            {'cmd': 'set_fullscreen', 'action': 'toggle'},
            {'cmd': 'set_fullscreen', 'action': 'toggle'},
            {'cmd': 'set_fullscreen', 'action': 'on'},
        ],
    )
    self.assertEqual(out1.getvalue().strip(), 'fullscreen: on (2 windows)')
    self.assertEqual(out2.getvalue().strip(), 'fullscreen: off (1 window)')
    self.assertEqual(out3.getvalue().strip(), 'fullscreen: on (0 windows)')
    self.assertEqual(
        json.loads(out4.getvalue().strip()),
        {'enabled': False, 'updated_toplevels': 3},
    )
    self.assertIn('shutting down', err5.getvalue())

    os.unlink(ctrl_sock)
    err_missing = io.StringIO()
    with contextlib.redirect_stderr(err_missing):
      rc_missing = wprs.main(['myhost', 'ctl', 'fullscreen'])

    self.assertEqual(rc_missing, 1)
    self.assertIn('wprs attach myhost', err_missing.getvalue())

  def test_format_info_human_displays_fullscreen_and_ungrab_fields(
      self,
  ) -> None:
    snap = {
        'destination': 'myhost',
        'schema_match': True,
        'client_info': {
            'pid': 1234,
            'connected': True,
            'transport_closed': False,
            'local_fd_channel_active': False,
            'session_locked': False,
            'compression_mode': 'Lossless',
            'debug_overlay': False,
            'fullscreen': True,
            'ungrab_chord': 'Ctrl+Alt+Shift+G',
            'shortcuts_inhibited_toplevels': 1,
            'escaped_toplevels': 2,
            'capabilities': None,
            'surfaces': [],
            'tile_cache': {},
        },
        'server_info': None,
    }
    rendered = wprs.format_info_human(snap)
    self.assertIn('fullscreen=on', rendered)
    self.assertIn(
        '  ungrab_chord=Ctrl+Alt+Shift+G  inhibited=1  escaped=2', rendered
    )

    legacy = dict(snap)
    legacy['client_info'] = {
        k: v
        for k, v in snap['client_info'].items()
        if k
        not in (
            'fullscreen',
            'ungrab_chord',
            'shortcuts_inhibited_toplevels',
            'escaped_toplevels',
        )
    }
    legacy_rendered = wprs.format_info_human(legacy)
    self.assertNotIn('fullscreen=', legacy_rendered)
    self.assertNotIn('ungrab_chord=', legacy_rendered)

  def test_ctl_fullscreen_treats_connection_refused_as_inactive_socket(
      self,
  ) -> None:
    self.enter_context(
        mock.patch.object(
            wprs,
            '_send_control_request',
            autospec=True,
            side_effect=ConnectionRefusedError('stale socket'),
        )
    )
    stderr_buf = io.StringIO()
    with contextlib.redirect_stderr(stderr_buf):
      rc = wprs.main(['ctl', 'localhost', 'fullscreen', 'on'])

    self.assertEqual(rc, 1)
    self.assertIn('No active wprsc control socket found', stderr_buf.getvalue())

  def test_ctl_record_wire_cli_parsing_both_orders_and_validation(self) -> None:
    p_start = self.parse_args(
        ['ctl', 'myhost', 'record-wire', 'start', '/tmp/session.wprst']
    )
    self.assertEqual(p_start.subcommands, 'ctl')
    self.assertEqual(p_start.destination, 'myhost')
    self.assertEqual(p_start.ctl_action, 'record-wire')
    self.assertEqual(p_start.record_wire_action, 'start')
    self.assertEqual(p_start.record_wire_path, '/tmp/session.wprst')

    p_start_dest_first = self.parse_args(
        ['myhost', 'ctl', 'record-wire', 'start', '/tmp/s2.wprst']
    )
    self.assertEqual(p_start_dest_first.destination, 'myhost')
    self.assertEqual(p_start_dest_first.record_wire_action, 'start')
    self.assertEqual(p_start_dest_first.record_wire_path, '/tmp/s2.wprst')

    p_stop = self.parse_args(['ctl', 'myhost', 'record-wire', 'stop'])
    self.assertEqual(p_stop.record_wire_action, 'stop')

    p_status = self.parse_args(['myhost', 'ctl', 'record-wire', 'status'])
    self.assertEqual(p_status.record_wire_action, 'status')

    for bad_argv in (
        ['ctl', 'myhost', 'record-wire'],
        ['ctl', 'myhost', 'record-wire', 'start'],
        ['ctl', 'myhost', 'record-wire', 'start', ''],
        ['ctl', 'myhost', 'record-wire', 'start', '   '],
        ['ctl', 'myhost', 'record-wire', 'start', '/tmp/bad\x00.wprst'],
        ['ctl', 'myhost', 'record-wire', 'bogus'],
    ):
      with self.subTest(argv=bad_argv):
        with contextlib.redirect_stderr(io.StringIO()):
          with self.assertRaises(SystemExit):
            self.parse_args(bad_argv)

  def test_ctl_record_wire_sends_requests_and_info_formats_active(
      self,
  ) -> None:
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value='ctlrecordwirehash123',
        )
    )
    args = self.parse_args(['ctl', 'myhost', 'record-wire', 'status'])
    ctrl_sock = wprs.get_wprs_control_socket_path(args)

    active_status = {
        'active': True,
        'path': '/tmp/cap.wprst',
        'frames_recorded': 12,
        'video_frames_recorded': 2,
        'bytes_written': 4096,
        'dropped_frames': 0,
        'awaiting_sync': False,
        'last_error': None,
    }
    stopped_status = {
        'active': False,
        'path': '/tmp/cap.wprst',
        'frames_recorded': 20,
        'video_frames_recorded': 2,
        'bytes_written': 8192,
        'dropped_frames': 0,
        'awaiting_sync': False,
        'last_error': None,
    }
    received: list[dict[str, Any]] = []
    replies = [
        {'status': 'Ok', 'payload': json.dumps(active_status)},
        {'status': 'Ok', 'payload': json.dumps({'wire_record': active_status})},
        {'status': 'Ok', 'payload': json.dumps(stopped_status)},
        {'status': 'Ok', 'payload': json.dumps({'wire_record': None})},
        {'status': 'Err', 'payload': 'Wire recording is not active.'},
    ]
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(ctrl_sock)
    srv.listen(len(replies))
    self.addCleanup(srv.close)

    def serve() -> None:
      for reply in replies:
        conn, _ = srv.accept()
        with conn:
          with conn.makefile('rw', encoding='utf-8') as fp:
            received.append(json.loads(fp.readline()))
            fp.write(json.dumps(reply) + '\n')
            fp.flush()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    self.addCleanup(thread.join, 5.0)

    out1 = io.StringIO()
    with contextlib.redirect_stdout(out1):
      rc1 = wprs.main(
          ['ctl', 'myhost', 'record-wire', 'start', '/tmp/cap.wprst']
      )

    out2 = io.StringIO()
    with contextlib.redirect_stdout(out2):
      rc2 = wprs.main(['myhost', 'ctl', 'record-wire', 'status'])

    out3 = io.StringIO()
    with contextlib.redirect_stdout(out3):
      rc3 = wprs.main(['ctl', 'myhost', 'record-wire', 'stop'])

    out4 = io.StringIO()
    with contextlib.redirect_stdout(out4):
      rc4 = wprs.main(['ctl', 'myhost', 'record-wire', 'status'])

    err5 = io.StringIO()
    with contextlib.redirect_stderr(err5):
      rc5 = wprs.main(['ctl', 'myhost', 'record-wire', 'stop'])

    thread.join(timeout=5)
    self.assertEqual((rc1, rc2, rc3, rc4, rc5), (0, 0, 0, 0, 1))
    self.assertEqual(
        received,
        [
            {'cmd': 'start_wire_record', 'path': '/tmp/cap.wprst'},
            {'cmd': 'info', 'include_server': False},
            {'cmd': 'stop_wire_record'},
            {'cmd': 'info', 'include_server': False},
            {'cmd': 'stop_wire_record'},
        ],
    )
    self.assertIn('active', out1.getvalue())
    self.assertIn('path=/tmp/cap.wprst', out1.getvalue())
    self.assertIn('frames=12', out2.getvalue())
    self.assertIn('stopped', out3.getvalue())
    self.assertIn('frames=20', out3.getvalue())
    self.assertEqual(out4.getvalue().strip(), 'wire-record: inactive')
    self.assertIn('not active', err5.getvalue())

    # format_info_human surfaces active wire recording and omits stopped/None.
    base_snapshot = {
        'destination': 'myhost',
        'transport': 'ssh',
        'client_info': {
            'pid': 100,
            'connected': True,
            'transport_closed': False,
            'local_fd_channel_active': False,
            'session_locked': False,
            'compression_mode': 'Lossless',
            'debug_overlay': False,
            'wire_record': active_status,
        },
        'server_info': None,
        'doctor': {},
    }
    rendered_active = wprs.format_info_human(base_snapshot)
    self.assertIn('wire_record: active', rendered_active)
    self.assertIn('path=/tmp/cap.wprst', rendered_active)

    base_snapshot['client_info']['wire_record'] = stopped_status
    rendered_stopped = wprs.format_info_human(base_snapshot)
    self.assertNotIn('wire_record:', rendered_stopped)

    # Missing control socket returns exit code 1 with an actionable attach hint.
    os.unlink(ctrl_sock)
    err_missing = io.StringIO()
    with contextlib.redirect_stderr(err_missing):
      rc_missing = wprs.main(['ctl', 'myhost', 'record-wire', 'status'])

    self.assertEqual(rc_missing, 1)
    self.assertIn('wprs attach myhost', err_missing.getvalue())

    # Relative path on `record-wire start` resolves against the caller's CWD,
    # and stale `ConnectionRefusedError` sockets print the attach hint.
    sent_payloads: list[dict[str, Any]] = []

    def _capture_send(
        _sock: str, payload: dict[str, Any], timeout_s: float = 10.0
    ) -> str:
      del timeout_s
      sent_payloads.append(payload)
      return json.dumps(active_status)

    mock_send = self.enter_context(
        mock.patch.object(
            wprs,
            '_send_control_request',
            autospec=True,
            side_effect=_capture_send,
        )
    )
    out_rel = io.StringIO()
    with contextlib.redirect_stdout(out_rel):
      rc_rel = wprs.main(
          ['ctl', 'myhost', 'record-wire', 'start', 'rel_dir/trace.wprst']
      )

    self.assertEqual(rc_rel, 0)
    self.assertEqual(
        sent_payloads,
        [{
            'cmd': 'start_wire_record',
            'path': os.path.abspath('rel_dir/trace.wprst'),
        }],
    )

    mock_send.side_effect = ConnectionRefusedError('stale socket')
    err_stale = io.StringIO()
    with contextlib.redirect_stderr(err_stale):
      rc_stale = wprs.main(['ctl', 'myhost', 'record-wire', 'status'])

    self.assertEqual(rc_stale, 1)
    self.assertIn('wprs attach myhost', err_stale.getvalue())


class ExportAppsTest(_WprsTestCase):

  def setUp(self) -> None:
    super().setUp()
    self._real_run = subprocess.run
    self._real_popen = subprocess.Popen
    self.data_home = self.enter_context(tempfile.TemporaryDirectory())
    self.enter_context(
        mock.patch.dict(
            os.environ,
            {'XDG_DATA_HOME': self.data_home},
            clear=False,
        )
    )

  def _available_shells(self) -> list[tuple[str, str]]:
    shells = [('/bin/sh', '/bin/sh')]
    for name in ('dash', 'bash'):
      resolved = shutil.which(name)
      if resolved is not None:
        shells.append((name, resolved))

    return shells

  def _write_text(self, path: str, content: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
      f.write(content)

  def _write_bytes(self, path: str, payload: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
      f.write(payload)

  def _read_text(self, path: str) -> str:
    with open(path, 'r', encoding='utf-8') as f:
      return f.read()

  def _make_remote_tree(self) -> dict[str, str]:
    root = self.enter_context(tempfile.TemporaryDirectory())
    tree = {
        'root': root,
        'sys_apps': os.path.join(root, 'sys_apps'),
        'user_data': os.path.join(root, 'user_data'),
        'user_apps': os.path.join(root, 'user_data', 'applications'),
        'user_icons': os.path.join(root, 'user_data', 'icons'),
        'sys_icons': os.path.join(root, 'sys_icons'),
        'sys_pixmaps': os.path.join(root, 'sys_pixmaps'),
    }
    for key in (
        'sys_apps',
        'user_apps',
        'user_icons',
        'sys_icons',
        'sys_pixmaps',
    ):
      os.makedirs(tree[key], exist_ok=True)

    return tree

  def _patch_remote_ssh(
      self,
      remote_tree: dict[str, str],
      *,
      shell_path: str = '/bin/sh',
  ) -> tuple[mock.MagicMock, list[list[str]]]:
    real_popen = self._real_popen
    captured_ssh_cmds: list[list[str]] = []

    def fake_popen(cmd: list[str], **kwargs: Any) -> subprocess.Popen[Any]:
      if cmd and cmd[0] == 'ssh':
        captured_ssh_cmds.append(list(cmd))
        remote_argv = shlex.split(cmd[-1])
        self.assertEqual(remote_argv[:2], ['sh', '-c'])
        script = remote_argv[2]
        env = {
            'PATH': os.environ['PATH'],
            'HOME': remote_tree['root'],
            'XDG_DATA_HOME': remote_tree['user_data'],
        }
        if script == wprs._REMOTE_DISCOVER_DESKTOP_SCRIPT:
          local_cmd = [
              shell_path,
              '-c',
              script,
              '_',
              remote_tree['sys_apps'],
              remote_tree['user_apps'],
          ]
        elif script == wprs._REMOTE_FETCH_ICONS_SCRIPT:
          icon_args = remote_argv[6:]
          local_cmd = [
              shell_path,
              '-c',
              script,
              '_',
              remote_tree['sys_icons'],
              remote_tree['sys_pixmaps'],
              *icon_args,
          ]
        else:
          raise AssertionError(f'Unexpected remote shell command: {cmd!r}')

        return real_popen(
            local_cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

      return real_popen(cmd, **kwargs)

    def fake_run(
        cmd: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[Any]:
      del kwargs
      return subprocess.CompletedProcess(
          args=cmd, returncode=0, stdout=b'', stderr=b''
      )

    self.enter_context(
        mock.patch.object(
            subprocess, 'run', autospec=True, side_effect=fake_run
        )
    )
    mock_popen = self.enter_context(
        mock.patch.object(
            subprocess, 'Popen', autospec=True, side_effect=fake_popen
        )
    )
    return mock_popen, captured_ssh_cmds

  def test_cli_parsing_both_orders_flags_and_mutual_exclusion(self) -> None:
    p1 = self.parse_args(['export-apps', 'myhost', '--list'])
    self.assertEqual(p1.subcommands, 'export-apps')
    self.assertEqual(p1.destination, 'myhost')
    self.assertTrue(p1.list)
    self.assertIsNone(p1.apps)
    self.assertFalse(p1.all)
    self.assertFalse(p1.remove_all)
    self.assertFalse(p1.include_hidden)
    self.assertFalse(p1.no_icons)
    self.assertIsNone(p1.wprs_path)

    p2 = self.parse_args([
        '--additional-ssh-command-args=-p 2222',
        'myhost',
        'export-apps',
        '--apps',
        'firefox,org.kde.konsole',
        '--apps',
        'gimp',
        '--include-hidden',
        '--no-icons',
        '--wprs-path',
        '/opt/bin/wprs',
    ])
    self.assertEqual(p2.subcommands, 'export-apps')
    self.assertEqual(p2.destination, 'myhost')
    self.assertEqual(p2.additional_ssh_command_args, ['-p', '2222'])
    self.assertEqual(p2.apps, ['firefox,org.kde.konsole', 'gimp'])
    self.assertEqual(
        wprs._parse_apps_flag(p2.apps),
        ['firefox', 'org.kde.konsole', 'gimp'],
    )
    self.assertTrue(p2.include_hidden)
    self.assertTrue(p2.no_icons)
    self.assertEqual(p2.wprs_path, '/opt/bin/wprs')

    p3 = self.parse_args(['myhost', 'export-apps', '--all'])
    self.assertEqual(p3.subcommands, 'export-apps')
    self.assertEqual(p3.destination, 'myhost')
    self.assertTrue(p3.all)

    p4 = self.parse_args(['export-apps', 'myhost', '--remove-all'])
    self.assertTrue(p4.remove_all)

    bad_invocations = (
        ['export-apps'],
        ['export-apps', 'myhost', '--list', '--all'],
        ['export-apps', 'myhost', '--list', '--apps', 'firefox'],
        ['export-apps', 'myhost', '--list', '--remove-all'],
        ['export-apps', 'myhost', '--apps', 'firefox', '--all'],
        ['export-apps', 'myhost', '--apps', 'firefox', '--remove-all'],
        ['export-apps', 'myhost', '--all', '--remove-all'],
        ['export-apps', 'myhost', '--apps', ''],
        ['export-apps', 'myhost', '--apps', ' , '],
        ['export-apps', 'myhost', '--wprs-path', ''],
        ['export-apps', 'myhost', '--wprs-path', '/bin/wprs\nExec=evil'],
        ['export-apps', 'bad\nhost', '--list'],
    )
    for bad_argv in bad_invocations:
      with self.subTest(argv=bad_argv):
        with contextlib.redirect_stderr(io.StringIO()):
          with self.assertRaises(SystemExit):
            self.parse_args(bad_argv)

  def test_parse_and_format_desktop_exec_quoting_escapes_and_field_codes(
      self,
  ) -> None:
    self.assertEqual(
        wprs.parse_desktop_exec('/usr/bin/firefox %u'),
        ['/usr/bin/firefox'],
    )
    self.assertEqual(
        wprs.parse_desktop_exec(
            '"/opt/My App/bin/app" "--msg=hi \\"there\\" \\$HOME \\`id\\` \\\\bs"'
            ' --file=%f --pct=100%% %%f %F %u %U %d %D %n %N %i %c %k %v %m'
        ),
        [
            '/opt/My App/bin/app',
            '--msg=hi "there" $HOME `id` \\bs',
            '--file=',
            '--pct=100%',
            '%f',
        ],
    )
    self.assertEqual(
        wprs.parse_desktop_exec('app "%U" "" --flag="%f"'),
        ['app', '', '--flag='],
    )
    self.assertEqual(wprs.parse_desktop_exec('%f %U %i %c %k'), [])

    for bad_exec in ('"/unterminated', 'app trailing\\', 'app "bad\\'):
      with self.subTest(bad_exec=bad_exec):
        with self.assertRaises(ValueError):
          wprs.parse_desktop_exec(bad_exec)

    nasty_argv = [
        '/opt/My Bin/wprs',
        'dev-host',
        'run',
        '--',
        '/opt/App Dir/launch',
        '--arg=hi "there" $HOME `id` \\path',
        "it's",
        '100%',
        '%u',
        '%%f',
        '',
        '; rm -rf /',
        '$(whoami)',
    ]
    formatted = wprs.format_desktop_exec(nasty_argv)
    self.assertEqual(wprs.parse_desktop_exec(formatted), nasty_argv)

    # Full desktop-file string escaping layer roundtrips back to exact argv.
    desktop_escaped = wprs._escape_desktop_string(formatted)
    desktop_unescaped = wprs._unescape_desktop_string(desktop_escaped)
    self.assertEqual(wprs.parse_desktop_exec(desktop_unescaped), nasty_argv)

    with self.assertRaises(ValueError):
      wprs.format_desktop_exec([])

    for bad_arg in ('foo\nbar', 'foo\rbar', 'foo\x00bar'):
      with self.subTest(bad_arg=bad_arg):
        with self.assertRaises(ValueError):
          wprs.format_desktop_exec(['app', bad_arg])

  def test_desktop_entry_parsing_precedence_actions_hidden_and_sanitization(
      self,
  ) -> None:
    records = [
        (
            'system',
            'firefox.desktop',
            (
                '\ufeff# Header comment\n'
                '[Desktop Entry]\n'
                'Type=Application\n'
                'Name=Firefox\n'
                'Name[fr]=Renard\n'
                'GenericName=Web Browser\n'
                'Comment=Browse the web\n'
                'Exec=/usr/bin/firefox %u\n'
                'Icon=firefox\n'
                'Categories=Network;WebBrowser;\n'
                'Keywords=web;browser;\n'
                'StartupWMClass=firefox\n'
                'Terminal=false\n'
                '\n'
                '[Desktop Action new-window]\n'
                'Name=New Window\n'
                'Exec=/usr/bin/firefox --new-window\n'
                'Terminal=true\n'
            ),
        ),
        (
            'system',
            'masked.desktop',
            (
                '[Desktop Entry]\n'
                'Type=Application\n'
                'Name=Masked App\n'
                'Exec=/usr/bin/masked\n'
            ),
        ),
        (
            'user',
            'masked.desktop',
            '[Desktop Entry]\nHidden=true\n',
        ),
        (
            'system',
            'overridden.desktop',
            (
                '[Desktop Entry]\n'
                'Type=Application\n'
                'Name=System Name\n'
                'Exec=/usr/bin/old\n'
            ),
        ),
        (
            'user',
            'overridden.desktop',
            (
                '[Desktop Entry]\n'
                'Type=Application\n'
                'Name=alpha override\n'
                'Exec=/usr/local/bin/new --flag %F\n'
                'Terminal=true\n'
            ),
        ),
        (
            'system',
            'nodisplay.desktop',
            (
                '[Desktop Entry]\n'
                'Type=Application\n'
                'Name=Background Helper\n'
                'Exec=/usr/bin/helper\n'
                'NoDisplay=true\n'
            ),
        ),
        (
            'system',
            'kde4/kate.desktop',
            (
                '[Desktop Entry]\n'
                'Type=Application\n'
                'Name=Kate\n'
                'Exec=/usr/bin/kate -b %U\n'
            ),
        ),
        (
            'system',
            'link.desktop',
            (
                '[Desktop Entry]\n'
                'Type=Link\n'
                'Name=Docs\n'
                'URL=https://example.com\n'
            ),
        ),
        (
            'system',
            'empty-exec.desktop',
            (
                '[Desktop Entry]\n'
                'Type=Application\n'
                'Name=Empty Exec\n'
                'Exec=%u %F\n'
            ),
        ),
        (
            'user',
            'wprs-old-exported.desktop',
            (
                '[Desktop Entry]\n'
                'Type=Application\n'
                'Name=Already Exported\n'
                'Exec=/usr/bin/wprs other run -- foo\n'
                'X-Wprs-Exported=true\n'
            ),
        ),
        (
            'system',
            'inject.desktop',
            (
                '[Desktop Entry]\n'
                'Type=Application\n'
                'Name=Safe\\nExec=pwned\\r\n'
                'GenericName=Gen\\nBad=1\n'
                'Comment=Hello\\r\\nWorld\n'
                'Categories=Utility;\\nHidden=true\n'
                'Keywords=key;\\r\\nEvil=1\n'
                'StartupWMClass=wm\\nclass\n'
                'Exec=/usr/bin/safe\n'
                'Icon=safe\\nicon\n'
            ),
        ),
    ]

    visible = wprs.parse_discovered_desktop_records(records, include_hidden=False)
    self.assertEqual(
        [app.app_id for app in visible],
        ['overridden', 'firefox', 'kde4-kate', 'inject'],
    )
    by_id = {app.app_id: app for app in visible}
    self.assertEqual(by_id['firefox'].name, 'Firefox')
    self.assertEqual(by_id['firefox'].exec_argv, ('/usr/bin/firefox',))
    self.assertFalse(by_id['firefox'].terminal)
    self.assertEqual(by_id['overridden'].name, 'alpha override')
    self.assertEqual(
        by_id['overridden'].exec_argv, ('/usr/local/bin/new', '--flag')
    )
    self.assertTrue(by_id['overridden'].terminal)
    self.assertEqual(by_id['kde4-kate'].exec_argv, ('/usr/bin/kate', '-b'))

    # Rendered .desktop must never allow newline/NUL key injection.
    rendered = wprs.render_exported_desktop_entry(
        by_id['inject'],
        destination='devbox',
        wprs_path='/usr/bin/wprs',
        icon_path=None,
    )
    parsed_back = wprs._parse_desktop_entry_group(rendered)
    self.assertIsNotNone(parsed_back)
    assert parsed_back is not None
    self.assertNotIn('Bad', parsed_back)
    self.assertNotIn('Evil', parsed_back)
    self.assertNotIn('Hidden', parsed_back)
    self.assertEqual(
        parsed_back['Exec'],
        '/usr/bin/wprs devbox run -- /usr/bin/safe',
    )
    self.assertEqual(parsed_back['Name'], 'SafeExec=pwned (devbox)')

    with_hidden = wprs.parse_discovered_desktop_records(
        records, include_hidden=True
    )
    self.assertIn('nodisplay', {app.app_id for app in with_hidden})
    self.assertNotIn('masked', {app.app_id for app in with_hidden})

  def test_rendered_desktop_entry_passes_desktop_file_validate(self) -> None:
    validator = shutil.which('desktop-file-validate')
    if validator is None:
      self.skipTest('desktop-file-validate is not installed on this host.')

    app = wprs.RemoteDesktopApp(
        app_id='org.example.editor',
        name='Code Editor',
        exec_argv=(
            '/usr/bin/env',
            'FOO=bar baz',
            '/opt/My App/editor',
            '--msg=hi "there" $HOME \\bs',
            '100%',
        ),
        generic_name='Text Editor',
        comment='Edit files remotely',
        categories='Development;TextEditor;',
        keywords='code;text;',
        startup_wm_class='code-editor',
        terminal=False,
    )
    icon_file = os.path.join(
        self.data_home,
        'icons',
        'wprs',
        'devbox',
        'wprs-devbox-org.example.editor.svg',
    )
    rendered = wprs.render_exported_desktop_entry(
        app,
        destination='devbox',
        wprs_path='/usr/bin/env',
        icon_path=icon_file,
    )
    out_path = os.path.join(
        self.data_home, 'applications', 'wprs-devbox-org.example.editor.desktop'
    )
    self._write_text(out_path, rendered)
    proc = self._real_run(
        [validator, out_path],
        env=os.environ,
        capture_output=True,
        text=True,
    )
    self.assertEqual(
        proc.returncode,
        0,
        msg=f'desktop-file-validate failed: {proc.stdout}\n{proc.stderr}',
    )

  def test_posix_shells_desktop_discovery_script(self) -> None:
    remote_tree = self._make_remote_tree()
    sys_apps = remote_tree['sys_apps']
    user_apps = remote_tree['user_apps']

    # Normal entry, space-containing nested path, sibling after subdir, no
    # trailing newline, literal framing header inside Comment=, UTF-8 content,
    # symlink to regular file, symlink dir loop, broken symlink, oversized file.
    self._write_text(
        os.path.join(sys_apps, 'a_first.desktop'),
        '[Desktop Entry]\nType=Application\nName=First\nExec=/usr/bin/first\n'
        'Comment=Contains WPRS_DESKTOP_ENTRY system 1 1 marker\n',
    )
    self._write_text(
        os.path.join(sys_apps, 'sub dir', 'my app.desktop'),
        '[Desktop Entry]\nType=Application\nName=Ümlaut App\n'
        'Exec="/opt/My App/run" %U',  # intentionally no trailing newline
    )
    self._write_text(
        os.path.join(sys_apps, 'z_after_sub.desktop'),
        '[Desktop Entry]\nType=Application\nName=After Subdir\n'
        'Exec=/usr/bin/after\n',
    )
    self._write_text(
        os.path.join(sys_apps, 'not_a_desktop.txt'),
        'ignored\n',
    )
    target_outside = os.path.join(remote_tree['root'], 'linked.desktop')
    self._write_text(
        target_outside,
        '[Desktop Entry]\nType=Application\nName=Linked\nExec=/usr/bin/linked\n',
    )
    os.symlink(target_outside, os.path.join(sys_apps, 'linked.desktop'))
    os.symlink(
        os.path.join(remote_tree['root'], 'does_not_exist.desktop'),
        os.path.join(sys_apps, 'broken.desktop'),
    )
    os.symlink(sys_apps, os.path.join(sys_apps, 'loop_dir'))
    self._write_bytes(
        os.path.join(sys_apps, 'oversized.desktop'),
        b'[Desktop Entry]\nType=Application\nName=Huge\nExec=/bin/true\n#'
        + (b'A' * (wprs._MAX_DESKTOP_FILE_BYTES + 128))
        + b'\n',
    )
    self._write_text(
        os.path.join(user_apps, 'a_first.desktop'),
        '[Desktop Entry]\nType=Application\nName=First User Override\n'
        'Exec=/usr/local/bin/first\n',
    )

    for shell_name, shell_path in self._available_shells():
      with self.subTest(shell=shell_name):
        proc = self._real_run(
            [
                shell_path,
                '-c',
                wprs._REMOTE_DISCOVER_DESKTOP_SCRIPT,
                '_',
                sys_apps,
            ],
            env={
                'PATH': os.environ['PATH'],
                'HOME': remote_tree['root'],
                'XDG_DATA_HOME': remote_tree['user_data'],
            },
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        records = wprs.parse_desktop_stream(proc.stdout)
        apps = wprs.parse_discovered_desktop_records(records)
        by_id = {app.app_id: app for app in apps}
        self.assertEqual(
            set(by_id),
            {'a_first', 'sub dir-my app', 'z_after_sub', 'linked'},
        )
        self.assertEqual(by_id['a_first'].name, 'First User Override')
        self.assertEqual(
            by_id['a_first'].exec_argv, ('/usr/local/bin/first',)
        )
        self.assertEqual(by_id['sub dir-my app'].name, 'Ümlaut App')
        self.assertEqual(
            by_id['sub dir-my app'].exec_argv, ('/opt/My App/run',)
        )
        self.assertNotIn('oversized', by_id)

    # Also verify unset/relative XDG_DATA_HOME falls back to $HOME/.local/share.
    home_override_dir = os.path.join(
        remote_tree['root'], '.local', 'share', 'applications'
    )
    self._write_text(
        os.path.join(home_override_dir, 'home_only.desktop'),
        '[Desktop Entry]\nType=Application\nName=Home Only\nExec=/bin/home\n',
    )
    for shell_name, shell_path in self._available_shells():
      with self.subTest(shell=shell_name, xdg_data_home='relative'):
        proc = self._real_run(
            [
                shell_path,
                '-c',
                wprs._REMOTE_DISCOVER_DESKTOP_SCRIPT,
                '_',
                sys_apps,
            ],
            env={
                'PATH': os.environ['PATH'],
                'HOME': remote_tree['root'],
                'XDG_DATA_HOME': 'relative/not-abs',
            },
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        apps = wprs.parse_discovered_desktop_records(
            wprs.parse_desktop_stream(proc.stdout)
        )
        self.assertIn('home_only', {app.app_id for app in apps})

  def test_posix_shells_icon_resolution_script(self) -> None:
    remote_tree = self._make_remote_tree()
    sys_icons = remote_tree['sys_icons']
    sys_pixmaps = remote_tree['sys_pixmaps']
    user_icons = remote_tree['user_icons']

    # 1. Scalable SVG beats 48x48 PNG.
    self._write_bytes(
        os.path.join(sys_icons, 'hicolor', '48x48', 'apps', 'prio.png'),
        b'SMALL_PNG',
    )
    self._write_bytes(
        os.path.join(sys_icons, 'hicolor', 'scalable', 'apps', 'prio.svg'),
        b'<svg>SCALABLE</svg>',
    )
    # 2. 256x256 PNG beats 48x48 PNG, and binary content with NUL/newlines/
    # header text streams intact.
    binary_png = b'\x89PNG\r\n\x1a\n\x00WPRS_ICON_ENTRY 0 png 1\nDATA'
    self._write_bytes(
        os.path.join(sys_icons, 'Adwaita', '48x48', 'apps', 'org.kde.konsole.png'),
        b'SMALLER',
    )
    self._write_bytes(
        os.path.join(sys_icons, 'breeze', '256x256', 'apps', 'org.kde.konsole.png'),
        binary_png,
    )
    # 3. Pixmaps fallback (including xpm) and user icon override.
    self._write_bytes(os.path.join(sys_pixmaps, 'legacy.xpm'), b'XPM_DATA')
    self._write_bytes(
        os.path.join(sys_icons, 'hicolor', 'scalable', 'apps', 'userwin.svg'),
        b'<svg>SYS</svg>',
    )
    self._write_bytes(
        os.path.join(user_icons, 'hicolor', 'scalable', 'apps', 'userwin.svg'),
        b'<svg>USER</svg>',
    )
    # 4. Absolute path with space, symlink icon, disallowed ext, oversized icon.
    abs_icon = os.path.join(remote_tree['root'], 'my app', 'app icon.png')
    self._write_bytes(abs_icon, b'ABS_PNG')
    symlink_target = os.path.join(remote_tree['root'], 'real_sym.svg')
    self._write_bytes(symlink_target, b'<svg>SYM</svg>')
    sym_dir = os.path.join(sys_icons, 'hicolor', 'scalable', 'apps')
    os.makedirs(sym_dir, exist_ok=True)
    os.symlink(symlink_target, os.path.join(sym_dir, 'symapp.svg'))

    bad_ext_path = os.path.join(remote_tree['root'], 'secret.txt')
    self._write_bytes(bad_ext_path, b'SECRET')

    huge_abs = os.path.join(remote_tree['root'], 'huge.png')
    self._write_bytes(huge_abs, b'X' * (wprs._MAX_ICON_FILE_BYTES + 1))

    # Oversized scalable falls back to valid 48x48 PNG.
    self._write_bytes(
        os.path.join(sys_icons, 'hicolor', 'scalable', 'apps', 'fallback.svg'),
        b'Y' * (wprs._MAX_ICON_FILE_BYTES + 1),
    )
    self._write_bytes(
        os.path.join(sys_icons, 'hicolor', '48x48', 'apps', 'fallback.png'),
        b'FALLBACK_PNG',
    )

    icon_queries = [
        'prio',
        'org.kde.konsole',
        'legacy',
        'userwin',
        abs_icon,
        'symapp',
        'fallback',
        'missing_icon',
        bad_ext_path,
        huge_abs,
        '../traversal',
    ]

    for shell_name, shell_path in self._available_shells():
      with self.subTest(shell=shell_name):
        proc = self._real_run(
            [
                shell_path,
                '-c',
                wprs._REMOTE_FETCH_ICONS_SCRIPT,
                '_',
                sys_icons,
                sys_pixmaps,
                *icon_queries,
            ],
            env={
                'PATH': os.environ['PATH'],
                'HOME': remote_tree['root'],
                'XDG_DATA_HOME': remote_tree['user_data'],
            },
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        parsed = wprs.parse_icon_stream(proc.stdout, len(icon_queries))
        self.assertEqual(
            parsed,
            {
                0: ('svg', b'<svg>SCALABLE</svg>'),
                1: ('png', binary_png),
                2: ('xpm', b'XPM_DATA'),
                3: ('svg', b'<svg>USER</svg>'),
                4: ('png', b'ABS_PNG'),
                5: ('svg', b'<svg>SYM</svg>'),
                6: ('png', b'FALLBACK_PNG'),
            },
        )

  def test_end_to_end_export_reexport_unselect_remove_all_and_isolation(
      self,
  ) -> None:
    remote_tree = self._make_remote_tree()
    sys_apps = remote_tree['sys_apps']
    sys_icons = remote_tree['sys_icons']

    self._write_text(
        os.path.join(sys_apps, 'firefox.desktop'),
        '[Desktop Entry]\nType=Application\nName=Firefox\n'
        'Comment=Web Browser\nExec=/usr/bin/firefox %u\nIcon=firefox\n'
        'Categories=Network;\nTerminal=false\n',
    )
    self._write_text(
        os.path.join(sys_apps, 'org.kde.konsole.desktop'),
        '[Desktop Entry]\nType=Application\nName=Konsole\n'
        'Exec=/usr/bin/konsole --workdir %f\nIcon=konsole\nTerminal=true\n',
    )
    self._write_text(
        os.path.join(sys_apps, 'removed-later.desktop'),
        '[Desktop Entry]\nType=Application\nName=Ephemeral\n'
        'Exec=/usr/bin/ephemeral\nIcon=ephemeral\n',
    )
    self._write_bytes(
        os.path.join(sys_icons, 'hicolor', '48x48', 'apps', 'firefox.png'),
        b'FIREFOX_PNG',
    )
    self._write_bytes(
        os.path.join(sys_icons, 'hicolor', 'scalable', 'apps', 'konsole.svg'),
        b'<svg>KONSOLE</svg>',
    )
    self._write_bytes(
        os.path.join(sys_icons, 'hicolor', '48x48', 'apps', 'ephemeral.png'),
        b'EPHEMERAL_PNG',
    )

    # Pre-create an unrelated user .desktop file and a launcher for another host.
    apps_dir = os.path.join(self.data_home, 'applications')
    unrelated_path = os.path.join(apps_dir, 'my-custom.desktop')
    self._write_text(
        unrelated_path,
        '[Desktop Entry]\nType=Application\nName=Custom\nExec=/bin/true\n',
    )
    other_host_path = os.path.join(apps_dir, 'wprs-otherhost-firefox.desktop')
    self._write_text(
        other_host_path,
        '[Desktop Entry]\nType=Application\nName=Firefox (otherhost)\n'
        'Exec=/usr/bin/wprs otherhost run -- /usr/bin/firefox\n'
        'X-Wprs-Exported=true\nX-Wprs-Destination=otherhost\n'
        'X-Wprs-App-Id=firefox\n',
    )

    _, ssh_cmds = self._patch_remote_ssh(remote_tree)
    self.enter_context(
        mock.patch.object(
            shutil,
            'which',
            autospec=True,
            side_effect=lambda name: (
                '/usr/bin/update-desktop-database'
                if name == 'update-desktop-database'
                else ('/usr/local/bin/wprs' if name == 'wprs' else None)
            ),
        )
    )

    # 1. --list discovers via 1 SSH call and modifies zero files.
    out_list = io.StringIO()
    with contextlib.redirect_stdout(out_list):
      rc = wprs.main(['devbox', 'export-apps', '--list'])

    self.assertEqual(rc, 0)
    self.assertEqual(len(ssh_cmds), 1)
    self.assertEqual(
        out_list.getvalue().splitlines(),
        [
            '[ ] Ephemeral (removed-later)',
            '[ ] Firefox (firefox)',
            '[ ] Konsole (org.kde.konsole)',
        ],
    )
    self.assertEqual(
        sorted(os.listdir(apps_dir)),
        ['my-custom.desktop', 'wprs-otherhost-firefox.desktop'],
    )

    # 2. --apps with unknown app ID errors loudly and modifies zero files.
    ssh_cmds.clear()
    err_unknown = io.StringIO()
    with contextlib.redirect_stderr(err_unknown):
      rc_bad = wprs.main(
          ['export-apps', 'devbox', '--apps', 'firefox,does-not-exist']
      )

    self.assertEqual(rc_bad, 1)
    self.assertIn('does-not-exist', err_unknown.getvalue())
    self.assertEqual(
        sorted(os.listdir(apps_dir)),
        ['my-custom.desktop', 'wprs-otherhost-firefox.desktop'],
    )

    # 3. --all exports all 3 apps with icons in 2 SSH calls (discover + icons).
    ssh_cmds.clear()
    out_all = io.StringIO()
    with contextlib.redirect_stdout(out_all):
      rc_all = wprs.main(['export-apps', 'devbox', '--all'])

    self.assertEqual(rc_all, 0)
    self.assertEqual(len(ssh_cmds), 2)

    ff_desktop = os.path.join(apps_dir, 'wprs-devbox-firefox.desktop')
    konsole_desktop = os.path.join(
        apps_dir, 'wprs-devbox-org.kde.konsole.desktop'
    )
    eph_desktop = os.path.join(apps_dir, 'wprs-devbox-removed-later.desktop')
    icons_dir = os.path.join(self.data_home, 'icons', 'wprs', 'devbox')
    ff_png = os.path.join(icons_dir, 'wprs-devbox-firefox.png')
    konsole_svg = os.path.join(icons_dir, 'wprs-devbox-org.kde.konsole.svg')
    eph_png = os.path.join(icons_dir, 'wprs-devbox-removed-later.png')

    for path in (
        ff_desktop,
        konsole_desktop,
        eph_desktop,
        ff_png,
        konsole_svg,
        eph_png,
    ):
      self.assertTrue(os.path.isfile(path), msg=f'Missing {path}')
      self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o644)

    ff_parsed = wprs._parse_desktop_entry_group(self._read_text(ff_desktop))
    assert ff_parsed is not None
    self.assertEqual(ff_parsed['Name'], 'Firefox (devbox)')
    self.assertEqual(
        ff_parsed['Exec'],
        '/usr/local/bin/wprs devbox run -- /usr/bin/firefox',
    )
    self.assertEqual(ff_parsed['Icon'], ff_png)
    self.assertEqual(ff_parsed['X-Wprs-Exported'], 'true')
    self.assertEqual(ff_parsed['X-Wprs-Destination'], 'devbox')
    self.assertEqual(ff_parsed['X-Wprs-App-Id'], 'firefox')
    self.assertEqual(ff_parsed['X-Wprs-Icon-File'], ff_png)
    self.assertEqual(ff_parsed['StartupNotify'], 'false')
    self.assertEqual(ff_parsed['Terminal'], 'false')

    # 4. --list now marks all 3 exported apps as [x].
    out_list2 = io.StringIO()
    with contextlib.redirect_stdout(out_list2):
      self.assertEqual(wprs.main(['export-apps', 'devbox', '--list']), 0)

    self.assertEqual(
        out_list2.getvalue().splitlines(),
        [
            '[x] Ephemeral (removed-later)',
            '[x] Firefox (firefox)',
            '[x] Konsole (org.kde.konsole)',
        ],
    )

    # 5. Uninstall `removed-later` on remote, upgrade firefox icon from PNG to
    # SVG, and re-export only `firefox`: konsole + uninstalled removed-later
    # launchers AND their icons AND stale firefox.png must all be cleaned up.
    os.unlink(os.path.join(sys_apps, 'removed-later.desktop'))
    self._write_bytes(
        os.path.join(sys_icons, 'hicolor', 'scalable', 'apps', 'firefox.svg'),
        b'<svg>FIREFOX_NEW</svg>',
    )
    out_sub = io.StringIO()
    with contextlib.redirect_stdout(out_sub):
      self.assertEqual(
          wprs.main(['devbox', 'export-apps', '--apps', 'firefox']),
          0,
      )

    ff_svg = os.path.join(icons_dir, 'wprs-devbox-firefox.svg')
    self.assertTrue(os.path.isfile(ff_desktop))
    self.assertTrue(os.path.isfile(ff_svg))
    self.assertFalse(os.path.exists(ff_png))
    self.assertFalse(os.path.exists(konsole_desktop))
    self.assertFalse(os.path.exists(konsole_svg))
    self.assertFalse(os.path.exists(eph_desktop))
    self.assertFalse(os.path.exists(eph_png))

    # 6. Re-export with --no-icons uses only 1 SSH call and removes old icon.
    ssh_cmds.clear()
    with contextlib.redirect_stdout(io.StringIO()):
      self.assertEqual(
          wprs.main(
              ['devbox', 'export-apps', '--apps', 'firefox', '--no-icons']
          ),
          0,
      )

    self.assertEqual(len(ssh_cmds), 1)
    self.assertFalse(os.path.exists(ff_svg))
    ff_no_icon = wprs._parse_desktop_entry_group(self._read_text(ff_desktop))
    assert ff_no_icon is not None
    self.assertNotIn('Icon', ff_no_icon)
    self.assertNotIn('X-Wprs-Icon-File', ff_no_icon)

    # 7. --remove-all deletes remaining devbox launcher with ZERO SSH calls and
    # leaves unrelated and otherhost launchers intact.
    ssh_cmds.clear()
    out_rm = io.StringIO()
    with contextlib.redirect_stdout(out_rm):
      self.assertEqual(wprs.main(['devbox', 'export-apps', '--remove-all']), 0)

    self.assertEqual(ssh_cmds, [])
    self.assertFalse(os.path.exists(ff_desktop))
    self.assertFalse(os.path.exists(icons_dir))
    self.assertTrue(os.path.isfile(unrelated_path))
    self.assertTrue(os.path.isfile(other_host_path))

  def test_slug_collisions_and_icon_path_safety(self) -> None:
    remote_tree = self._make_remote_tree()
    sys_apps = remote_tree['sys_apps']
    sys_icons = remote_tree['sys_icons']
    # Two distinct app IDs that sanitize to the same slug `foo_bar`.
    self._write_text(
        os.path.join(sys_apps, 'foo+bar.desktop'),
        '[Desktop Entry]\nType=Application\nName=Foo Plus\n'
        'Exec=/usr/bin/foo-plus\nIcon=foo\n',
    )
    self._write_text(
        os.path.join(sys_apps, 'foo_bar.desktop'),
        '[Desktop Entry]\nType=Application\nName=Foo Under\n'
        'Exec=/usr/bin/foo-under\nIcon=foo\n',
    )
    self._write_bytes(
        os.path.join(sys_icons, 'hicolor', 'scalable', 'apps', 'foo.svg'),
        b'<svg>FOO</svg>',
    )
    self._patch_remote_ssh(remote_tree)

    with contextlib.redirect_stdout(io.StringIO()):
      self.assertEqual(
          wprs.main([
              'alice@dev',
              'export-apps',
              '--all',
              '--wprs-path',
              '/usr/bin/wprs',
          ]),
          0,
      )

    # Second host sanitizing to the same host_slug (`alice_dev`) must not
    # clobber `alice@dev`'s launchers or icons.
    with contextlib.redirect_stdout(io.StringIO()):
      self.assertEqual(
          wprs.main([
              'alice_dev',
              'export-apps',
              '--all',
              '--wprs-path',
              '/usr/bin/wprs',
          ]),
          0,
      )

    launchers_at = wprs.scan_exported_launchers('alice@dev')
    launchers_under = wprs.scan_exported_launchers('alice_dev')
    self.assertEqual(
        {rec.app_id for rec in launchers_at}, {'foo+bar', 'foo_bar'}
    )
    self.assertEqual(
        {rec.app_id for rec in launchers_under}, {'foo+bar', 'foo_bar'}
    )
    self.assertTrue(
        {rec.desktop_path for rec in launchers_at}.isdisjoint(
            {rec.desktop_path for rec in launchers_under}
        )
    )
    self.assertTrue(
        {rec.icon_path for rec in launchers_at}.isdisjoint(
            {rec.icon_path for rec in launchers_under}
        )
    )

    # Removing `alice_dev` leaves `alice@dev` launchers and icons intact.
    with contextlib.redirect_stdout(io.StringIO()):
      self.assertEqual(
          wprs.main(['alice_dev', 'export-apps', '--remove-all']), 0
      )

    self.assertEqual(wprs.scan_exported_launchers('alice_dev'), [])
    for rec in launchers_at:
      self.assertTrue(os.path.isfile(rec.desktop_path))
      assert rec.icon_path is not None
      self.assertTrue(os.path.isfile(rec.icon_path))

    # Tampered X-Wprs-Icon-File outside $XDG_DATA_HOME/icons/wprs is never
    # unlinked on --remove-all.
    outside_file = os.path.join(self.runtime_dir, 'keep-me.png')
    self._write_bytes(outside_file, b'KEEP')
    tampered_desktop = os.path.join(
        self.data_home, 'applications', 'wprs-tamper-app.desktop'
    )
    self._write_text(
        tampered_desktop,
        '[Desktop Entry]\nType=Application\nName=Tamper (tamper)\n'
        'Exec=/usr/bin/wprs tamper run -- /bin/true\n'
        'X-Wprs-Exported=true\nX-Wprs-Destination=tamper\n'
        f'X-Wprs-App-Id=app\nX-Wprs-Icon-File={outside_file}\n',
    )
    with contextlib.redirect_stdout(io.StringIO()):
      self.assertEqual(wprs.main(['tamper', 'export-apps', '--remove-all']), 0)

    self.assertFalse(os.path.exists(tampered_desktop))
    self.assertTrue(os.path.isfile(outside_file))

  def test_local_destination_discovers_and_copies_without_ssh(self) -> None:
    local_sys_apps = self.enter_context(tempfile.TemporaryDirectory())
    local_sys_icons = self.enter_context(tempfile.TemporaryDirectory())
    local_sys_pixmaps = self.enter_context(tempfile.TemporaryDirectory())
    self.enter_context(
        mock.patch.object(wprs, '_SYSTEM_APPLICATIONS_DIR', local_sys_apps)
    )
    self.enter_context(
        mock.patch.object(wprs, '_SYSTEM_ICONS_ROOT', local_sys_icons)
    )
    self.enter_context(
        mock.patch.object(wprs, '_SYSTEM_PIXMAPS_DIR', local_sys_pixmaps)
    )
    self._write_text(
        os.path.join(local_sys_apps, 'localapp.desktop'),
        '[Desktop Entry]\nType=Application\nName=Local App\n'
        'Exec=/usr/bin/localapp %U\nIcon=localicon\n',
    )
    self._write_bytes(
        os.path.join(
            local_sys_icons, 'hicolor', 'scalable', 'apps', 'localicon.svg'
        ),
        b'<svg>LOCAL</svg>',
    )
    # Existing exported launcher in local XDG_DATA_HOME/applications must be
    # skipped during local discovery.
    self._write_text(
        os.path.join(
            self.data_home, 'applications', 'wprs-localhost-localapp.desktop'
        ),
        '[Desktop Entry]\nType=Application\nName=Local App (localhost)\n'
        'Exec=/usr/bin/wprs localhost run -- /usr/bin/localapp\n'
        'X-Wprs-Exported=true\nX-Wprs-Destination=localhost\n'
        'X-Wprs-App-Id=localapp\n',
    )

    self.enter_context(
        mock.patch.object(
            shutil,
            'which',
            autospec=True,
            side_effect=lambda name: (
                '/usr/bin/wprs' if name == 'wprs' else None
            ),
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(subprocess, 'run', autospec=True)
    )
    mock_popen = self.enter_context(
        mock.patch.object(subprocess, 'Popen', autospec=True)
    )

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
      rc = wprs.main(['localhost', 'export-apps', '--all'])

    self.assertEqual(rc, 0)
    self.assertEqual(mock_run.mock_calls, [])
    self.assertEqual(mock_popen.mock_calls, [])
    launchers = wprs.scan_exported_launchers('localhost')
    self.assertEqual([rec.app_id for rec in launchers], ['localapp'])
    assert launchers[0].icon_path is not None
    self.assertTrue(os.path.isfile(launchers[0].icon_path))

  def test_text_interactive_selector_toggles_ranges_filter_and_cancel(
      self,
  ) -> None:
    apps = [
        wprs.RemoteDesktopApp(
            app_id='calc', name='Calculator', exec_argv=('/usr/bin/calc',)
        ),
        wprs.RemoteDesktopApp(
            app_id='firefox',
            name='Firefox',
            exec_argv=('/usr/bin/firefox',),
            comment='Web Browser',
        ),
        wprs.RemoteDesktopApp(
            app_id='gimp', name='GIMP', exec_argv=('/usr/bin/gimp',)
        ),
        wprs.RemoteDesktopApp(
            app_id='konsole', name='Konsole', exec_argv=('/usr/bin/konsole',)
        ),
    ]

    # Toggle individual + range + invalid input recovery + blank Enter confirm.
    out1 = io.StringIO()
    selected1 = wprs.prompt_interactive_app_selection(
        apps,
        initial_selected={'firefox'},
        stdin=io.StringIO('99\n1,3-4\n2\n\n'),
        stdout=out1,
    )
    self.assertEqual(selected1, {'calc', 'gimp', 'konsole'})
    self.assertIn('[x] Firefox (firefox)', out1.getvalue())
    self.assertIn("Invalid selection: '99'.", out1.getvalue())

    # Filter with `s <query>`, `all` adds only visible, `none` removes only
    # visible while preserving hidden selections, and `done` confirms.
    out2 = io.StringIO()
    selected2 = wprs.prompt_interactive_app_selection(
        apps,
        initial_selected={'calc'},
        stdin=io.StringIO('s browser\nall\ndone\n'),
        stdout=out2,
    )
    self.assertEqual(selected2, {'calc', 'firefox'})

    selected3 = wprs.prompt_interactive_app_selection(
        apps,
        initial_selected={'calc', 'firefox'},
        stdin=io.StringIO('s browser\nnone\ns\ndone\n'),
        stdout=io.StringIO(),
    )
    self.assertEqual(selected3, {'calc'})

    # Explicit cancel (`q`, `cancel`) and EOF return None.
    for cancel_input in ('q\n', 'cancel\n', ''):
      with self.subTest(cancel_input=cancel_input):
        result = wprs.prompt_interactive_app_selection(
            apps,
            initial_selected={'firefox'},
            stdin=io.StringIO(cancel_input),
            stdout=io.StringIO(),
        )
        self.assertIsNone(result)

  def test_curses_selector_keybindings_and_fallback(self) -> None:
    apps = [
        wprs.RemoteDesktopApp(
            app_id='calc', name='Calculator', exec_argv=('/usr/bin/calc',)
        ),
        wprs.RemoteDesktopApp(
            app_id='firefox',
            name='Firefox',
            exec_argv=('/usr/bin/firefox',),
            comment='Web Browser',
        ),
        wprs.RemoteDesktopApp(
            app_id='konsole', name='Konsole', exec_argv=('/usr/bin/konsole',)
        ),
    ]

    class _FakeScreen:

      def __init__(self, keys: Sequence[int]) -> None:
        self._keys = list(keys)

      def keypad(self, _flag: bool) -> None:
        pass

      def getmaxyx(self) -> tuple[int, int]:
        return (24, 80)

      def erase(self) -> None:
        pass

      def addstr(
          self, _y: int, _x: int, _text: str, _attr: int = 0
      ) -> None:
        pass

      def refresh(self) -> None:
        pass

      def getch(self) -> int:
        return self._keys.pop(0)

    self.enter_context(
        mock.patch.object(
            wprs.curses, 'curs_set', autospec=True, return_value=0
        )
    )

    # Move down with `j`, toggle Firefox off, search `/kon`, select all visible
    # with `a`, confirm with Enter -> {'konsole'}.
    keys_apply = [
        ord('j'),
        ord(' '),
        ord('/'),
        ord('k'),
        ord('o'),
        ord('x'),
        127,
        ord('n'),
        10,
        ord('a'),
        10,
    ]
    chosen = wprs._run_curses_app_selector(
        _FakeScreen(keys_apply), apps, {'firefox'}, 'devbox'
    )
    self.assertEqual(chosen, {'konsole'})

    # Pressing `q` cancels and returns None.
    cancelled = wprs._run_curses_app_selector(
        _FakeScreen([ord('q')]), apps, {'firefox'}, 'devbox'
    )
    self.assertIsNone(cancelled)

  def test_stream_parsers_reject_malformed_input_and_wprs_path_fallback(
      self,
  ) -> None:
    for bad_desktop in (
        b'WPRS_DESKTOP_ENTRY system 3 4',  # missing trailing newline
        b'BOGUS HEADER\n',
        b'WPRS_DESKTOP_ENTRY badscope 3 4\nabc\n1234\n',
        b'WPRS_DESKTOP_ENTRY system x 4\nabc\n1234\n',
        b'WPRS_DESKTOP_ENTRY system 3 0\nabc\n\n',
        b'WPRS_DESKTOP_ENTRY system 3 10\nabc\nshort\n',
        b'WPRS_DESKTOP_ENTRY system 3 4\nabcX1234\n',
    ):
      with self.subTest(bad_desktop=bad_desktop):
        with self.assertRaises(ValueError):
          wprs.parse_desktop_stream(bad_desktop)

    for bad_icon in (
        b'WPRS_ICON_ENTRY 0 png 3',  # missing newline
        b'WRONG 0 png 3\nabc\n',
        b'WPRS_ICON_ENTRY 5 png 3\nabc\n',  # out-of-range idx
        b'WPRS_ICON_ENTRY 0 exe 3\nabc\n',  # disallowed ext
        b'WPRS_ICON_ENTRY 0 png 0\n\n',
        b'WPRS_ICON_ENTRY 0 png 10\nabc\n',  # truncated
    ):
      with self.subTest(bad_icon=bad_icon):
        with self.assertRaises(ValueError):
          wprs.parse_icon_stream(bad_icon, 2)

    # _resolve_export_wprs_path prefers explicit, then PATH, then sys.argv[0].
    self.assertEqual(
        wprs._resolve_export_wprs_path('/custom/wprs'), '/custom/wprs'
    )
    self.enter_context(
        mock.patch.object(shutil, 'which', autospec=True, return_value=None)
    )
    self.enter_context(mock.patch.object(sys, 'argv', ['./wprs']))
    self.assertEqual(
        wprs._resolve_export_wprs_path(None), os.path.abspath('./wprs')
    )

    # SSH failure during discovery exits 1 with stderr detail.
    self.enter_context(
        mock.patch.object(
            wprs,
            '_run_bounded_command_stdout',
            autospec=True,
            side_effect=subprocess.CalledProcessError(
                255, ['ssh'], stderr=b'Connection refused\n'
            ),
        )
    )
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
      rc = wprs.main(['badhost', 'export-apps', '--list'])

    self.assertEqual(rc, 1)
    self.assertIn('Connection refused', err.getvalue())

  def test_interactive_export_apps_preselects_cancels_and_applies_delta(
      self,
  ) -> None:
    remote_tree = self._make_remote_tree()
    sys_apps = remote_tree['sys_apps']
    self._write_text(
        os.path.join(sys_apps, 'alpha.desktop'),
        '[Desktop Entry]\nType=Application\nName=Alpha\nExec=/usr/bin/alpha\n',
    )
    self._write_text(
        os.path.join(sys_apps, 'beta.desktop'),
        '[Desktop Entry]\nType=Application\nName=Beta\nExec=/usr/bin/beta\n',
    )
    self._patch_remote_ssh(remote_tree)
    self.enter_context(
        mock.patch.object(
            shutil,
            'which',
            autospec=True,
            side_effect=lambda name: (
                '/usr/bin/wprs' if name == 'wprs' else None
            ),
        )
    )

    # Seed `alpha` as already exported.
    with contextlib.redirect_stdout(io.StringIO()):
      self.assertEqual(
          wprs.main(['devbox', 'export-apps', '--apps', 'alpha']), 0
      )

    # Interactive cancel leaves `alpha` untouched.
    self.enter_context(mock.patch.object(sys, 'stdin', io.StringIO('q\n')))
    out_cancel = io.StringIO()
    with contextlib.redirect_stdout(out_cancel):
      self.assertEqual(wprs.main(['devbox', 'export-apps']), 0)

    self.assertIn('[x] Alpha (alpha)', out_cancel.getvalue())
    self.assertIn('Cancelled', out_cancel.getvalue())
    self.assertEqual(
        [rec.app_id for rec in wprs.scan_exported_launchers('devbox')],
        ['alpha'],
    )

    # Interactive toggle `1,2` unselects `alpha` and selects `beta`, then `done`.
    self.enter_context(
        mock.patch.object(sys, 'stdin', io.StringIO('1,2\ndone\n'))
    )
    out_apply = io.StringIO()
    with contextlib.redirect_stdout(out_apply):
      self.assertEqual(wprs.main(['devbox', 'export-apps']), 0)

    self.assertEqual(
        [rec.app_id for rec in wprs.scan_exported_launchers('devbox')],
        ['beta'],
    )

  def test_export_apps_ssh_uses_non_persisting_mux_tunnel_args_and_double_dash(
      self,
  ) -> None:
    captured_cmds: list[list[str]] = []

    def _capture(cmd: Sequence[str], *, max_stdout_bytes: int) -> bytes:
      del max_stdout_bytes
      captured_cmds.append(list(cmd))
      return b''

    self.enter_context(
        mock.patch.object(
            wprs,
            '_run_bounded_command_stdout',
            autospec=True,
            side_effect=_capture,
        )
    )
    args = self.parse_args([
        '--additional-ssh-tunnel-args=-p 2222 -J bastion',
        '--additional-ssh-command-args=-o ForwardAgent=no',
        'export-apps',
        'myhost',
        '--list',
    ])
    wprs._discover_remote_desktop_entries(args)
    wprs._fetch_remote_icons(args, ['firefox'])

    self.assertEqual(len(captured_cmds), 2)
    for argv in captured_cmds:
      self.assertIn('ControlMaster=no', argv)
      self.assertIn('ControlPersist=no', argv)
      self.assertIn('-p', argv)
      self.assertIn('2222', argv)
      self.assertIn('-J', argv)
      self.assertIn('bastion', argv)
      self.assertIn('ForwardAgent=no', argv)
      dash_idx = argv.index('--')
      self.assertEqual(argv[dash_idx + 1], 'myhost')

  def test_export_apps_bounds_remote_stdout_and_entry_counts(self) -> None:
    # Incremental stdout cap kills and reaps an oversized remote stream.
    oversized_cmd = [
        sys.executable,
        '-c',
        'import sys; sys.stdout.buffer.write(b"X" * 4096)',
    ]
    with self.assertRaises(ValueError):
      wprs._run_bounded_command_stdout(oversized_cmd, max_stdout_bytes=1024)

    # Exact-limit stream succeeds cleanly.
    exact_cmd = [
        sys.executable,
        '-c',
        'import sys; sys.stdout.buffer.write(b"OK")',
    ]
    self.assertEqual(
        wprs._run_bounded_command_stdout(exact_cmd, max_stdout_bytes=2), b'OK'
    )

    # Desktop entry count cap rejects > _MAX_EXPORT_DESKTOP_ENTRIES records.
    one_desktop = b'WPRS_DESKTOP_ENTRY system 9 1\na.desktop\nx\n'
    too_many_desktops = one_desktop * (wprs._MAX_EXPORT_DESKTOP_ENTRIES + 1)
    with self.assertRaises(ValueError):
      wprs.parse_desktop_stream(too_many_desktops)

    # Icon stream rejects oversized total payload and duplicate-index floods.
    one_icon = b'WPRS_ICON_ENTRY 0 png 1\nx\n'
    with self.assertRaises(ValueError):
      wprs.parse_icon_stream(one_icon * 3, icon_count=2)

  def test_curses_selector_eof_and_signal_handler_restoration(self) -> None:
    class _EofScreen:

      def __init__(self, keys: Sequence[int]) -> None:
        self._keys = list(keys)

      def keypad(self, _flag: bool) -> None:
        pass

      def getmaxyx(self) -> tuple[int, int]:
        return (24, 80)

      def erase(self) -> None:
        pass

      def addstr(
          self, _y: int, _x: int, _text: str, _attr: int = 0
      ) -> None:
        pass

      def refresh(self) -> None:
        pass

      def getch(self) -> int:
        return self._keys.pop(0) if self._keys else -1

    app = wprs.RemoteDesktopApp(
        app_id='org.example.App', name='App', exec_argv=('/usr/bin/app',)
    )
    self.enter_context(
        mock.patch.object(
            wprs.curses, 'curs_set', autospec=True, return_value=0
        )
    )

    # EOF (-1) in both normal mode and search mode exits immediately (no spin).
    self.assertIsNone(
        wprs._run_curses_app_selector(_EofScreen([-1]), [app], set(), 'devbox')
    )
    self.assertIsNone(
        wprs._run_curses_app_selector(
            _EofScreen([ord('/'), -1]), [app], set(), 'devbox'
        )
    )

    # SIGTERM inside curses.wrapper triggers KeyboardInterrupt, returns None,
    # and restores the previous SIGTERM handler.
    orig_sigterm = signal.getsignal(signal.SIGTERM)
    self.enter_context(
        mock.patch.object(sys.stdin, 'isatty', autospec=True, return_value=True)
    )
    self.enter_context(
        mock.patch.object(
            sys.stdout, 'isatty', autospec=True, return_value=True
        )
    )
    self.enter_context(
        mock.patch.dict(os.environ, {'TERM': 'xterm-256color'}, clear=False)
    )

    def _trigger_sigterm(_fn: Any, *_args: Any) -> None:
      handler = signal.getsignal(signal.SIGTERM)
      assert callable(handler)
      handler(signal.SIGTERM, None)

    self.enter_context(
        mock.patch.object(
            wprs.curses,
            'wrapper',
            autospec=True,
            side_effect=_trigger_sigterm,
        )
    )
    self.assertIsNone(
        wprs.select_apps_interactively([app], set(), destination='devbox')
    )
    self.assertIs(signal.getsignal(signal.SIGTERM), orig_sigterm)

  def test_write_file_atomic_cleans_temp_file_on_keyboard_interrupt(
      self,
  ) -> None:
    target = os.path.join(self.data_home, 'applications', 'wprs-test.desktop')
    self.enter_context(
        mock.patch.object(
            os, 'replace', autospec=True, side_effect=KeyboardInterrupt
        )
    )
    with self.assertRaises(KeyboardInterrupt):
      wprs._write_file_atomic(target, b'[Desktop Entry]\n', mode=0o644)

    apps_dir = os.path.dirname(target)
    leftovers = [name for name in os.listdir(apps_dir) if name.endswith('.tmp')]
    self.assertEqual(leftovers, [])


class DirectTransportTest(_WprsTestCase):

  def test_is_direct_transport_destination_and_hashing(self) -> None:
    mock_run = self.enter_context(
        mock.patch.object(subprocess, 'run', autospec=True)
    )

    for valid in (
        'unix:///tmp/wprs.sock',
        'UNIX:///tmp/Foo.sock',
        'tcp://127.0.0.1:4444',
        'TCP://[::1]:4444',
        'vsock://3:4444',
        'VSOCK://host:4444',
    ):
      args = self.parse_args([valid, 'attach'])
      self.assertTrue(wprs.is_direct_transport_destination(args), valid)
      self.assertFalse(wprs.is_local_destination(args), valid)

    for invalid in (
        'localhost',
        '127.0.0.1',
        'devbox.example',
        'alice@devbox',
        'http://example.com:80',
        'unix://',
        'tcp://',
        'vsock://',
        'tcp://127.0.0.1:4444\n',
        'tcp://127.0.0.1 4444',
        'unix:///tmp/\x00wprs.sock',
    ):
      args = argparse.Namespace(
          destination=invalid,
          additional_ssh_tunnel_args=[],
          additional_ssh_command_args=[],
      )
      self.assertFalse(wprs.is_direct_transport_destination(args), invalid)

    none_args = argparse.Namespace(
        destination=None,
        additional_ssh_tunnel_args=[],
        additional_ssh_command_args=[],
    )
    self.assertFalse(wprs.is_direct_transport_destination(none_args))

    tcp_lower = self.parse_args(['tcp://127.0.0.1:4444', 'attach'])
    tcp_upper = self.parse_args(['TCP://127.0.0.1:4444', 'attach'])
    self.assertEqual(
        wprs.get_hashed_destination_params(tcp_lower),
        wprs.get_hashed_destination_params(tcp_upper),
    )
    self.assertEqual(
        wprs.get_wprs_socket_path(tcp_upper), 'tcp://127.0.0.1:4444'
    )

    unix_upper_path = self.parse_args(['UNIX:///tmp/Foo.sock', 'attach'])
    unix_lower_path = self.parse_args(['unix:///tmp/foo.sock', 'attach'])
    self.assertNotEqual(
        wprs.get_hashed_destination_params(unix_upper_path),
        wprs.get_hashed_destination_params(unix_lower_path),
    )
    self.assertEqual(
        wprs.get_wprs_socket_path(unix_upper_path), 'unix:///tmp/Foo.sock'
    )
    self.assertEqual(mock_run.mock_calls, [])

  def test_allow_insecure_tcp_cli_parsing_and_forwarding(self) -> None:
    default_args = self.parse_args(['tcp://127.0.0.1:4444', 'attach'])
    self.assertFalse(default_args.allow_insecure_tcp)

    for argv in (
        ['--allow-insecure-tcp=true', 'tcp://10.0.0.2:4444', 'attach'],
        ['--allow-insecure-tcp', 'true', 'attach', 'tcp://10.0.0.2:4444'],
    ):
      parsed = self.parse_args(argv)
      self.assertTrue(parsed.allow_insecure_tcp)
      self.assertEqual(parsed.subcommands, 'attach')
      self.assertEqual(parsed.destination, 'tcp://10.0.0.2:4444')

    disabled = self.parse_args(
        ['--allow-insecure-tcp=false', 'tcp://10.0.0.2:4444', 'attach']
    )
    self.assertFalse(disabled.allow_insecure_tcp)

    self.enter_context(
        mock.patch.object(
            wprs, 'has_systemd_user', autospec=True, return_value=False
        )
    )
    fake_proc = mock.create_autospec(subprocess.Popen, instance=True)
    fake_proc.pid = 81234
    mock_popen = self.enter_context(
        mock.patch.object(
            subprocess, 'Popen', autospec=True, return_value=fake_proc
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(subprocess, 'run', autospec=True)
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'query_capabilities',
            autospec=True,
            return_value=wprs.Capabilities(xwayland=False),
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'is_session_alive', autospec=True, return_value=True
        )
    )

    wprs.attach(
        self.parse_args(
            ['--allow-insecure-tcp=true', 'tcp://10.0.0.2:4444', 'attach']
        )
    )
    self.assertEqual(mock_run.mock_calls, [])
    self.assertEqual(len(mock_popen.mock_calls), 1)
    cmd = mock_popen.call_args.args[0]
    self.assertIn('--socket=tcp://10.0.0.2:4444', cmd)
    self.assertIn('--allow-insecure-tcp', cmd)

  def test_direct_attach_tcp_and_vsock_skips_ssh_and_records_direct(
      self,
  ) -> None:
    self.enter_context(
        mock.patch.object(
            wprs, 'has_systemd_user', autospec=True, return_value=False
        )
    )
    fake_proc = mock.create_autospec(subprocess.Popen, instance=True)
    fake_proc.pid = 82345
    mock_popen = self.enter_context(
        mock.patch.object(
            subprocess, 'Popen', autospec=True, return_value=fake_proc
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(subprocess, 'run', autospec=True)
    )
    expected_caps = wprs.Capabilities(xwayland=True, xwayland_display=100)
    self.enter_context(
        mock.patch.object(
            wprs, 'query_capabilities', autospec=True, return_value=expected_caps
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'is_session_alive', autospec=True, return_value=True
        )
    )

    for dest in ('tcp://127.0.0.1:4444', 'vsock://3:4444'):
      args = self.parse_args(['--title-prefix=vm1', dest, 'attach'])
      caps = wprs.attach(args)
      self.assertEqual(caps, expected_caps)
      dest_hash = wprs.get_hashed_destination_params(args)
      expected_ctrl = os.path.join(
          self.runtime_dir, f'wprsc-ctrl_{dest_hash}.sock'
      )
      self.assertEqual(
          mock_popen.call_args.args[0],
          [
              'wprsc',
              '--title-prefix=vm1: ',
              f'--socket={dest}',
              f'--control-socket={expected_ctrl}',
          ],
      )

    self.assertEqual(mock_run.mock_calls, [])
    sessions = wprs.load_all_sessions()
    self.assertEqual(len(sessions), 2)
    by_dest = {rec.destination: rec for _, rec in sessions}
    for dest in ('tcp://127.0.0.1:4444', 'vsock://3:4444'):
      record = by_dest[dest]
      self.assertEqual(record.transport, 'direct')
      self.assertEqual(record.ssh_tunnel_args, [])
      self.assertEqual(record.socket_path, dest)

    for flag in ('--title-prefix-hostname=true', '--title-prefix-fqdn=true'):
      bad_args = self.parse_args([flag, 'tcp://127.0.0.1:4444', 'attach'])
      with self.assertRaisesRegex(
          RuntimeError,
          re.escape(
              '--title-prefix-hostname and --title-prefix-fqdn are not'
              ' supported for direct transport'
          ),
      ):
        wprs.attach(bad_args)

    self.assertEqual(mock_run.mock_calls, [])

  def test_direct_attach_unix_validates_socket_existence(self) -> None:
    mock_run = self.enter_context(
        mock.patch.object(subprocess, 'run', autospec=True)
    )
    missing_path = os.path.join(self.runtime_dir, 'missing-direct.sock')
    args_missing = self.parse_args([f'unix://{missing_path}', 'attach'])
    with self.assertRaisesRegex(
        FileNotFoundError,
        re.escape(f'Direct Unix socket not found at {missing_path}.'),
    ):
      wprs.attach(args_missing)

    self.assertEqual(mock_run.mock_calls, [])

    existing_path = os.path.join(self.runtime_dir, 'direct-wprs.sock')
    with open(existing_path, 'w', encoding='utf-8') as fp:
      fp.write('')

    self.enter_context(
        mock.patch.object(
            wprs, 'has_systemd_user', autospec=True, return_value=False
        )
    )
    fake_proc = mock.create_autospec(subprocess.Popen, instance=True)
    fake_proc.pid = 83456
    mock_popen = self.enter_context(
        mock.patch.object(
            subprocess, 'Popen', autospec=True, return_value=fake_proc
        )
    )
    expected_caps = wprs.Capabilities(xwayland=False)
    self.enter_context(
        mock.patch.object(
            wprs, 'query_capabilities', autospec=True, return_value=expected_caps
        )
    )

    args_ok = self.parse_args([f'unix://{existing_path}', 'attach'])
    self.assertEqual(wprs.attach(args_ok), expected_caps)
    self.assertEqual(mock_run.mock_calls, [])
    self.assertIn(
        f'--socket=unix://{existing_path}', mock_popen.call_args.args[0]
    )

  def test_direct_detach_and_detach_all_skip_ssh_and_preserve_target_socket(
      self,
  ) -> None:
    unix_sock = os.path.join(self.runtime_dir, 'direct-target.sock')
    with open(unix_sock, 'w', encoding='utf-8') as fp:
      fp.write('')

    unix_dest = f'unix://{unix_sock}'
    unix_args = self.parse_args([unix_dest, 'detach'])
    unix_hash = wprs.get_hashed_destination_params(unix_args)
    unix_ctrl = wprs.get_wprs_control_socket_path(unix_args)
    with open(unix_ctrl, 'w', encoding='utf-8') as fp:
      fp.write('')

    wprs.save_session_record(
        wprs.SessionRecord(
            version=1,
            destination=unix_dest,
            destination_hash=unix_hash,
            supervisor='detached',
            unit_name=None,
            pid=91001,
            log_file=None,
            socket_path=unix_dest,
            control_socket_path=unix_ctrl,
            wprsc_cmd=['wprsc', f'--socket={unix_dest}'],
            wprsc_env={},
            ssh_tunnel_args=[],
            started_at='2026-12-08T00:00:00Z',
            transport='direct',
        )
    )

    mock_stop_wprsc = self.enter_context(
        mock.patch.object(wprs, 'stop_session_wprsc', autospec=True)
    )
    mock_stop_ssh = self.enter_context(
        mock.patch.object(wprs, 'stop_ssh_tunnel', autospec=True)
    )
    mock_stop_ssh_for = self.enter_context(
        mock.patch.object(wprs, '_stop_ssh_tunnel_for', autospec=True)
    )
    mock_run = self.enter_context(
        mock.patch.object(subprocess, 'run', autospec=True)
    )

    wprs.detach(unix_args)
    self.assertEqual(len(mock_stop_wprsc.mock_calls), 1)
    self.assertEqual(mock_stop_ssh.mock_calls, [])
    self.assertEqual(mock_run.mock_calls, [])
    self.assertTrue(os.path.exists(unix_sock))
    self.assertFalse(os.path.exists(unix_ctrl))
    self.assertEqual(wprs.load_all_sessions(), [])

    # Now test `detach_all()` with direct TCP, direct Unix, and SSH sessions.
    tcp_ctrl = os.path.join(self.runtime_dir, 'wprsc-ctrl-tcp.sock')
    unix_ctrl2 = os.path.join(self.runtime_dir, 'wprsc-ctrl-unix2.sock')
    ssh_sock = os.path.join(self.runtime_dir, 'wprs-ssh.sock')
    ssh_ctrl = os.path.join(self.runtime_dir, 'wprsc-ctrl-ssh.sock')
    for path in (tcp_ctrl, unix_ctrl2, ssh_sock, ssh_ctrl):
      with open(path, 'w', encoding='utf-8') as fp:
        fp.write('')

    wprs.save_session_record(
        wprs.SessionRecord(
            version=1,
            destination='tcp://127.0.0.1:4444',
            destination_hash='tcp111',
            supervisor='detached',
            unit_name=None,
            pid=91002,
            log_file=None,
            socket_path='tcp://127.0.0.1:4444',
            control_socket_path=tcp_ctrl,
            wprsc_cmd=['wprsc', '--socket=tcp://127.0.0.1:4444'],
            wprsc_env={},
            ssh_tunnel_args=[],
            started_at='2026-12-08T00:00:00Z',
            transport='direct',
        )
    )
    wprs.save_session_record(
        wprs.SessionRecord(
            version=1,
            destination=unix_dest,
            destination_hash='unix222',
            supervisor='detached',
            unit_name=None,
            pid=91003,
            log_file=None,
            socket_path=unix_dest,
            control_socket_path=unix_ctrl2,
            wprsc_cmd=['wprsc', f'--socket={unix_dest}'],
            wprsc_env={},
            ssh_tunnel_args=[],
            started_at='2026-12-08T00:00:00Z',
            transport='direct',
        )
    )
    wprs.save_session_record(
        wprs.SessionRecord(
            version=1,
            destination='remote.example',
            destination_hash='ssh333',
            supervisor='detached',
            unit_name=None,
            pid=91004,
            log_file=None,
            socket_path=ssh_sock,
            control_socket_path=ssh_ctrl,
            wprsc_cmd=['wprsc', f'--socket={ssh_sock}'],
            wprsc_env={},
            ssh_tunnel_args=['-p', '2222'],
            started_at='2026-12-08T00:00:00Z',
            transport='ssh',
        )
    )

    self.assertEqual(wprs.detach_all(), 0)
    self.assertEqual(
        mock_stop_ssh_for.mock_calls,
        [mock.call('remote.example', ssh_sock, ['-p', '2222'])],
    )
    self.assertTrue(os.path.exists(unix_sock))
    self.assertFalse(os.path.exists(tcp_ctrl))
    self.assertFalse(os.path.exists(unix_ctrl2))
    self.assertFalse(os.path.exists(ssh_sock))
    self.assertFalse(os.path.exists(ssh_ctrl))
    self.assertEqual(wprs.load_all_sessions(), [])

  def test_direct_info_queries_local_control_socket_without_ssh(self) -> None:
    self.enter_context(
        mock.patch.object(
            wprs,
            '_probe_local_binary',
            autospec=True,
            return_value={
                'path': '/usr/bin/wprsc',
                'build_info': {
                    'version': '0.1.0',
                    'schema_hash': 'abcd1234',
                },
                'error': None,
            },
        )
    )
    mock_ssh_check = self.enter_context(
        mock.patch.object(wprs, '_check_ssh_control_master_silent', autospec=True)
    )
    mock_remote_probe = self.enter_context(
        mock.patch.object(wprs, '_probe_remote_doctor', autospec=True)
    )

    tcp_args = self.parse_args(['info', 'tcp://127.0.0.1:4444'])
    ctrl_sock = wprs.get_wprs_control_socket_path(tcp_args)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.settimeout(5.0)
    server.bind(ctrl_sock)
    server.listen(1)
    self.addCleanup(server.close)

    def serve_info() -> None:
      conn, _ = server.accept()
      with conn:
        with conn.makefile('rw', encoding='utf-8') as fp:
          _ = fp.readline()
          info_payload = {
              'pid': 4242,
              'connected': True,
              'transport_closed': False,
              'build': {'version': '0.1.0', 'schema_hash': 'abcd1234'},
              'server_info': {
                  'pid': 5353,
                  'build': {
                      'version': '0.1.0',
                      'schema_hash': 'abcd1234',
                  },
              },
              'server_info_error': None,
          }
          resp = {
              'status': 'Ok',
              'payload': json.dumps(info_payload),
          }
          fp.write(f'{json.dumps(resp)}\n')
          fp.flush()

    worker = threading.Thread(target=serve_info, daemon=True)
    worker.start()

    snapshot, remote = wprs.collect_info_snapshot(tcp_args)
    worker.join(timeout=5)
    self.assertFalse(worker.is_alive())

    self.assertIsNone(remote)
    self.assertEqual(snapshot['transport'], 'direct')
    self.assertIsNone(snapshot['remote'])
    self.assertTrue(snapshot['schema_match'])
    self.assertEqual(snapshot['client_info']['pid'], 4242)
    self.assertEqual(snapshot['server_info']['pid'], 5353)
    self.assertNotIn('wprs.sock', snapshot['local']['sockets'])
    self.assertEqual(
        snapshot['local']['sockets']['wprsc-ctrl.sock']['kind'], 'socket'
    )
    self.assertEqual(mock_ssh_check.mock_calls, [])
    self.assertEqual(mock_remote_probe.mock_calls, [])

    # For `unix://`, `wprs.sock` is inspected on the local filesystem without SSH.
    direct_unix_path = os.path.join(self.runtime_dir, 'info-direct.sock')
    unix_srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    unix_srv.bind(direct_unix_path)
    self.addCleanup(unix_srv.close)

    unix_args = self.parse_args(['info', f'unix://{direct_unix_path}'])
    unix_snapshot, unix_remote = wprs.collect_info_snapshot(unix_args)
    self.assertIsNone(unix_remote)
    self.assertEqual(unix_snapshot['transport'], 'direct')
    self.assertEqual(
        unix_snapshot['local']['sockets']['wprs.sock']['kind'], 'socket'
    )
    self.assertEqual(
        unix_snapshot['local']['sockets']['wprs.sock']['path'], direct_unix_path
    )
    self.assertEqual(mock_ssh_check.mock_calls, [])
    self.assertEqual(mock_remote_probe.mock_calls, [])

  def test_direct_transport_rejected_on_ssh_subcommands(self) -> None:
    mock_run = self.enter_context(
        mock.patch.object(subprocess, 'run', autospec=True)
    )
    mock_popen = self.enter_context(
        mock.patch.object(subprocess, 'Popen', autospec=True)
    )

    for dest in (
        'tcp://127.0.0.1:4444',
        'unix:///tmp/wprs.sock',
        'vsock://3:4444',
        f'quic://{"a" * 64}@127.0.0.1:4443',
    ):
      run_args = self.parse_args([dest, 'run', 'foot'])
      with self.assertRaisesRegex(
          RuntimeError,
          re.escape("Subcommand 'run' is not supported for direct transport"),
      ):
        wprs.run(run_args)

      restart_args = self.parse_args([dest, 'restart-wprsd'])
      with self.assertRaisesRegex(
          RuntimeError,
          re.escape(
              "Subcommand 'restart-wprsd' is not supported for direct transport"
          ),
      ):
        wprs.restart_wprsd(restart_args)

      for extra in (['--list'], ['--remove-all']):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
          rc = wprs.main([dest, 'export-apps', *extra])

        self.assertEqual(rc, 1)
        self.assertIn(
            "Subcommand 'export-apps' is not supported for direct transport",
            err.getvalue(),
        )

    self.assertEqual(mock_run.mock_calls, [])
    self.assertEqual(mock_popen.mock_calls, [])

  def test_direct_detach_without_session_record_skips_ssh_tunnel(self) -> None:
    mock_stop_ssh = self.enter_context(
        mock.patch.object(wprs, 'stop_ssh_tunnel', autospec=True)
    )
    mock_stop_wprsc = self.enter_context(
        mock.patch.object(wprs, 'stop_wprsc', autospec=True)
    )
    wprs.detach(self.parse_args(['tcp://127.0.0.1:4444', 'detach']))
    self.assertEqual(len(mock_stop_wprsc.mock_calls), 1)
    self.assertEqual(mock_stop_ssh.mock_calls, [])

  def test_quic_direct_transport_parsing_canonicalization_and_attach(
      self,
  ) -> None:
    server_id = '0123456789abcdef' * 4
    raw_dest = (
        f'QUIC://{server_id.upper()}@MyHost.Example:4443'
        '?relay=https://Relay.Example.Com/Path&mdns=true'
    )
    expected_canonical = (
        f'quic://{server_id}@myhost.example:4443'
        '?relay=https://Relay.Example.Com/Path&mdns=true'
    )
    args = self.parse_args([raw_dest, 'attach'])
    self.assertTrue(wprs.is_direct_transport_destination(args))
    self.assertFalse(wprs.is_local_destination(args))
    self.assertEqual(
        wprs._canonical_direct_destination(raw_dest), expected_canonical
    )
    self.assertEqual(wprs.get_wprs_socket_path(args), expected_canonical)

    # Whitespace in quic:// destinations is rejected as non-direct.
    bad_args = self.parse_args([f'quic://{server_id}@host :4443', 'attach'])
    self.assertFalse(wprs.is_direct_transport_destination(bad_args))

    mock_ssh = self.enter_context(
        mock.patch.object(wprs, 'start_ssh_tunnel', autospec=True)
    )
    mock_start_wprsc = self.enter_context(
        mock.patch.object(
            wprs,
            'start_wprsc',
            autospec=True,
            side_effect=lambda a, cmd, wd: wprs.SessionRecord(
                version=1,
                destination=a.destination,
                destination_hash=wprs.get_hashed_destination_params(a),
                supervisor='detached',
                unit_name=None,
                pid=999,
                log_file=None,
                socket_path=expected_canonical,
                control_socket_path=wprs.get_wprs_control_socket_path(a),
                wprsc_cmd=list(cmd),
                wprsc_env={},
                ssh_tunnel_args=[],
                started_at='2026-01-01T00:00:00Z',
                transport='direct',
            ),
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'query_capabilities',
            autospec=True,
            return_value=wprs.Capabilities(xwayland=False),
        )
    )

    caps = wprs.attach(args)
    self.assertEqual(caps, wprs.Capabilities(xwayland=False))
    self.assertEqual(mock_ssh.mock_calls, [])
    self.assertEqual(len(mock_start_wprsc.mock_calls), 1)
    launched_cmd = mock_start_wprsc.call_args.args[1]
    self.assertIn(f'--socket={expected_canonical}', launched_cmd)

  def test_quic_cli_flags_and_argv_normalization(self) -> None:
    parsed_short = self.parse_args(['--quic', 'myhost', 'attach'])
    self.assertEqual(parsed_short.subcommands, 'attach')
    self.assertEqual(parsed_short.destination, 'myhost')
    self.assertEqual(parsed_short.transport, 'quic')
    self.assertTrue(parsed_short.quic_fallback)

    parsed_long = self.parse_args([
        '--transport=quic',
        '--quic-fallback=false',
        'myhost',
        'attach',
    ])
    self.assertEqual(parsed_long.subcommands, 'attach')
    self.assertEqual(parsed_long.destination, 'myhost')
    self.assertEqual(parsed_long.transport, 'quic')
    self.assertFalse(parsed_long.quic_fallback)

    parsed_auto = self.parse_args(['--transport', 'auto', 'myhost', 'run', 'foot'])
    self.assertEqual(parsed_auto.subcommands, 'run')
    self.assertEqual(parsed_auto.destination, 'myhost')
    self.assertEqual(parsed_auto.transport, 'auto')
    self.assertEqual(parsed_auto.remote_command, 'foot')

    # `--quic` and `--transport` are mutually exclusive.
    with contextlib.redirect_stderr(io.StringIO()):
      with self.assertRaises(SystemExit):
        self.parse_args(['--quic', '--transport=ssh', 'myhost', 'attach'])

  def test_quic_uri_builder_and_addr_rewriting(self) -> None:
    server_id = 'ab' * 32
    self.assertEqual(
        wprs._extract_wprsc_quic_key_args(
            ['--title-prefix=hi', '--quic-key', '/a/key', '--quic-key=/b/key']
        ),
        ['--quic-key=/b/key'],
    )
    self.assertEqual(
        wprs._extract_wprsc_quic_key_args(['--quic-key', '/a/key']),
        ['--quic-key', '/a/key'],
    )

    # By default, all remote direct_addrs hosts are pinned to ssh_hostname (SSRF guard)
    # and deduplicated; explicit allow_remote_hosts=True preserves distinct literal hosts.
    self.assertEqual(
        wprs._rewrite_quic_direct_addrs(
            ['0.0.0.0:4443', '[::]:4443', '10.0.0.5:4443', '169.254.169.254:4443'],
            'devbox.example.com',
        ),
        ['devbox.example.com:4443'],
    )
    self.assertEqual(
        wprs._rewrite_quic_direct_addrs(
            ['0.0.0.0:4443', '[::]:4443', '10.0.0.5:4443'],
            'devbox.example.com',
            allow_remote_hosts=True,
        ),
        ['devbox.example.com:4443', '10.0.0.5:4443'],
    )
    # Raw IPv6 SSH hostname is bracketed cleanly.
    self.assertEqual(
        wprs._rewrite_quic_direct_addrs(['[::]:4443'], '2001:db8::42'),
        ['[2001:db8::42]:4443'],
    )

    # Remote relay_url is stripped by default and included only with allow_remote_relay=True.
    uri_no_relay = wprs._build_quic_endpoint_uri(
        {
            'endpoint_id': server_id.upper(),
            'direct_addrs': ['0.0.0.0:4443'],
            'relay_url': 'https://relay.example.com',
            'mdns': True,
        },
        'devbox.example.com',
    )
    self.assertEqual(
        uri_no_relay,
        f'quic://{server_id}@devbox.example.com:4443?mdns=true',
    )
    uri = wprs._build_quic_endpoint_uri(
        {
            'endpoint_id': server_id.upper(),
            'direct_addrs': ['0.0.0.0:4443'],
            'relay_url': 'https://relay.example.com',
            'mdns': True,
        },
        'devbox.example.com',
        allow_remote_relay=True,
    )
    self.assertEqual(
        uri,
        f'quic://{server_id}@devbox.example.com:4443'
        '?relay=https://relay.example.com&mdns=true',
    )

    # Bare ID with mDNS only is valid; empty addrs + no relay/mDNS raises.
    self.assertEqual(
        wprs._build_quic_endpoint_uri(
            {
                'endpoint_id': server_id,
                'direct_addrs': [],
                'relay_url': None,
                'mdns': True,
            },
            'devbox.example.com',
        ),
        f'quic://{server_id}?mdns=true',
    )
    with self.assertRaises(ValueError):
      wprs._build_quic_endpoint_uri(
          {
              'endpoint_id': server_id,
              'direct_addrs': [],
              'relay_url': None,
              'mdns': False,
          },
          'devbox.example.com',
      )

    # Parser handles both `QUIC_BOOTSTRAP=` and `QUIC_BOOTSTRAP_ERR=`.
    rdir, host, payload, err = wprs._parse_remote_attach_quic_output(
        'DIR=/run/user/1000\nHOST=devbox\n'
        + f'QUIC_BOOTSTRAP={json.dumps({"endpoint_id": server_id})}\n',
        expect_host=True,
    )
    self.assertEqual((rdir, host, payload, err), ('/run/user/1000', 'devbox', {'endpoint_id': server_id}, None))

    rdir2, host2, payload2, err2 = wprs._parse_remote_attach_quic_output(
        'DIR=/run/user/1000\nQUIC_BOOTSTRAP_ERR=QUIC disabled\n',
        expect_host=False,
    )
    self.assertEqual((rdir2, host2, payload2, err2), ('/run/user/1000', None, None, 'QUIC disabled'))

  def test_attach_quic_bootstrap_with_fallback_and_strict_modes(self) -> None:
    client_id = '11' * 32
    server_id = '22' * 32
    ssh_cfg = wprs._ResolvedSshConfig(
        destination_hash='quichash123456',
        keepalive_args=(),
        hostname='10.20.30.40',
    )
    self.enter_context(
        mock.patch.object(
            wprs, '_resolve_ssh_config', autospec=True, return_value=ssh_cfg
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'check_ssh_tunnel', autospec=True, return_value=True
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_probe_local_wprsc_quic_id',
            autospec=True,
            return_value=(client_id, None),
        )
    )
    mock_bootstrap = self.enter_context(
        mock.patch.object(
            wprs,
            '_prepare_remote_attach_with_quic_bootstrap',
            autospec=True,
            return_value=(
                '/run/user/1000',
                {
                    'endpoint_id': server_id,
                    'direct_addrs': ['0.0.0.0:4443'],
                    'relay_url': None,
                    'mdns': False,
                    'expires_in_s': 300,
                },
                None,
            ),
        )
    )
    mock_forward = self.enter_context(
        mock.patch.object(wprs, 'forward_sockets', autospec=True)
    )
    mock_maybe_start = self.enter_context(
        mock.patch.object(
            wprs,
            'maybe_start_wprsc',
            autospec=True,
            return_value=wprs.Capabilities(xwayland=True, xwayland_display=100),
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, '_validate_required_helper_binaries', autospec=True
        )
    )
    mock_start_audio = self.enter_context(
        mock.patch.object(wprs, 'maybe_start_audiofwd', autospec=True)
    )

    # 1. Default `--quic` (`--quic-fallback=true`): forwards fallback SSH socket
    #    and passes both `--socket=quic://...` and `--fallback-socket=...`.
    args_fb = self.parse_args(['--quic', 'myhost', 'attach'])
    caps = wprs.attach(args_fb)
    self.assertEqual(
        caps, wprs.Capabilities(xwayland=True, xwayland_display=100)
    )
    expected_uri = f'quic://{server_id}@10.20.30.40:4443'
    self.assertEqual(
        mock_bootstrap.mock_calls, [mock.call(args_fb, client_id)]
    )
    self.assertEqual(mock_forward.mock_calls, [mock.call(args_fb)])
    self.assertEqual(
        mock_maybe_start.mock_calls,
        [
            mock.call(
                args_fb,
                socket_override=expected_uri,
                fallback_socket=wprs.get_wprs_socket_path(args_fb),
                transport_override='quic',
            )
        ],
    )
    self.assertEqual(mock_start_audio.mock_calls, [mock.call(args_fb)])

    # 2. `--quic --quic-fallback=false --audio-forwarding=false`:
    #    skips SSH socket forwarding completely and omits `--fallback-socket`.
    mock_bootstrap.reset_mock()
    mock_forward.reset_mock()
    mock_maybe_start.reset_mock()
    mock_start_audio.reset_mock()
    args_strict = self.parse_args([
        '--quic',
        '--quic-fallback=false',
        '--audio-forwarding=false',
        'myhost',
        'attach',
    ])
    wprs.attach(args_strict)
    self.assertEqual(mock_forward.mock_calls, [])
    self.assertEqual(mock_start_audio.mock_calls, [])
    self.assertEqual(
        mock_maybe_start.mock_calls,
        [
            mock.call(
                args_strict,
                socket_override=expected_uri,
                transport_override='quic',
            )
        ],
    )

    # 3. `--quic --quic-fallback=false` with default audio forwarding forwards
    #    ONLY audiofwd (`forward_wprs_socket=False`) and starts audiofwd.
    mock_forward.reset_mock()
    mock_maybe_start.reset_mock()
    mock_start_audio.reset_mock()
    args_audio = self.parse_args([
        '--quic',
        '--quic-fallback=false',
        'myhost',
        'attach',
    ])
    wprs.attach(args_audio)
    self.assertEqual(
        mock_forward.mock_calls,
        [mock.call(args_audio, forward_wprs_socket=False)],
    )
    self.assertEqual(mock_start_audio.mock_calls, [mock.call(args_audio)])

  def test_attach_quic_falls_back_or_errors_on_local_or_remote_failure(
      self,
  ) -> None:
    ssh_cfg = wprs._ResolvedSshConfig(
        destination_hash='quicfbhash1234',
        keepalive_args=(),
        hostname='10.20.30.40',
    )
    self.enter_context(
        mock.patch.object(
            wprs, '_resolve_ssh_config', autospec=True, return_value=ssh_cfg
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'check_ssh_tunnel', autospec=True, return_value=True
        )
    )
    mock_prepare_ssh = self.enter_context(
        mock.patch.object(
            wprs,
            'prepare_remote_attach',
            autospec=True,
            return_value='/run/user/1000',
        )
    )
    mock_forward = self.enter_context(
        mock.patch.object(wprs, 'forward_sockets', autospec=True)
    )
    mock_maybe_start = self.enter_context(
        mock.patch.object(
            wprs, 'maybe_start_wprsc', autospec=True, return_value=None
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, '_validate_required_helper_binaries', autospec=True
        )
    )
    mock_start_audio = self.enter_context(
        mock.patch.object(wprs, 'maybe_start_audiofwd', autospec=True)
    )

    mock_probe = self.enter_context(
        mock.patch.object(
            wprs,
            '_probe_local_wprsc_quic_id',
            autospec=True,
            return_value=(None, 'Local wprsc built without quic feature.'),
        )
    )
    mock_bootstrap = self.enter_context(
        mock.patch.object(
            wprs,
            '_prepare_remote_attach_with_quic_bootstrap',
            autospec=True,
            return_value=('/run/user/1000', None, 'QUIC not listening'),
        )
    )

    # 1. Local wprsc missing `quic` feature: `--transport=auto` falls back to SSH,
    #    while `--quic --quic-fallback=false` raises loudly.
    err_buf = io.StringIO()
    args_auto = self.parse_args(['--transport=auto', 'myhost', 'attach'])
    with contextlib.redirect_stderr(err_buf):
      wprs.attach(args_auto)

    self.assertIn('falling back to SSH', err_buf.getvalue())
    self.assertEqual(mock_prepare_ssh.mock_calls, [mock.call(args_auto)])
    self.assertEqual(mock_forward.mock_calls, [mock.call(args_auto)])
    self.assertEqual(mock_maybe_start.mock_calls, [mock.call(args_auto)])
    self.assertEqual(mock_start_audio.mock_calls, [mock.call(args_auto)])
    self.assertEqual(mock_bootstrap.mock_calls, [])

    mock_start_audio.reset_mock()
    args_strict = self.parse_args([
        '--quic',
        '--quic-fallback=false',
        'myhost',
        'attach',
    ])
    with self.assertRaisesRegex(RuntimeError, 'local wprsc QUIC probe failed'):
      wprs.attach(args_strict)

    self.assertEqual(mock_start_audio.mock_calls, [])

    # 2. Remote `quic_bootstrap` failure: `--quic` (default fallback=true) falls
    #    back to SSH without re-running `prepare_remote_attach`; strict fails.
    mock_prepare_ssh.reset_mock()
    mock_forward.reset_mock()
    mock_maybe_start.reset_mock()
    mock_probe.return_value = ('33' * 32, None)

    err_buf2 = io.StringIO()
    args_fb = self.parse_args(['--quic', 'myhost', 'attach'])
    with contextlib.redirect_stderr(err_buf2):
      wprs.attach(args_fb)

    self.assertIn('QUIC not listening', err_buf2.getvalue())
    self.assertEqual(mock_prepare_ssh.mock_calls, [])
    self.assertEqual(mock_forward.mock_calls, [mock.call(args_fb)])
    self.assertEqual(mock_maybe_start.mock_calls, [mock.call(args_fb)])
    self.assertEqual(mock_start_audio.mock_calls, [mock.call(args_fb)])

    mock_start_audio.reset_mock()
    args_strict2 = self.parse_args([
        '--quic',
        '--quic-fallback=false',
        'myhost',
        'attach',
    ])
    with self.assertRaisesRegex(RuntimeError, 'QUIC not listening'):
      wprs.attach(args_strict2)

    self.assertEqual(mock_start_audio.mock_calls, [])

  def test_detach_all_cleans_up_quic_session_and_fallback_socket(self) -> None:
    dest_hash = 'quicdetach123456'
    fallback_sock = os.path.join(wprs.socket_dir(), f'wprs_{dest_hash}.sock')
    ctrl_sock = os.path.join(wprs.socket_dir(), f'wprsc-ctrl_{dest_hash}.sock')
    for path in (fallback_sock, ctrl_sock):
      with open(path, 'w', encoding='utf-8') as f:
        f.write('')

    record = wprs.SessionRecord(
        version=1,
        destination='myhost',
        destination_hash=dest_hash,
        supervisor='detached',
        unit_name=None,
        pid=4321,
        log_file=None,
        socket_path=f'quic://{"44" * 32}@10.0.0.5:4443',
        control_socket_path=ctrl_sock,
        wprsc_cmd=['wprsc', f'--fallback-socket={fallback_sock}'],
        wprsc_env={},
        ssh_tunnel_args=['-p', '2222'],
        started_at='2026-01-01T00:00:00Z',
        transport='quic',
    )
    session_path = wprs.save_session_record(record)
    mock_stop_wprsc = self.enter_context(
        mock.patch.object(wprs, 'stop_session_wprsc', autospec=True)
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess([], 0),
        )
    )

    rc = wprs.detach_all()
    self.assertEqual(rc, 0)
    self.assertEqual(mock_stop_wprsc.mock_calls, [mock.call(record)])
    self.assertEqual(len(mock_run.mock_calls), 1)
    ssh_exit_cmd = mock_run.call_args.args[0]
    self.assertIn('-O', ssh_exit_cmd)
    self.assertIn('exit', ssh_exit_cmd)
    self.assertFalse(os.path.exists(fallback_sock))
    self.assertFalse(os.path.exists(ctrl_sock))
    self.assertFalse(os.path.exists(session_path))

  def test_quic_bootstrap_ssrf_injection_and_port_validation(self) -> None:
    server_id = 'cd' * 32
    # Empty bracketed IPv6, invalid ports, and Unicode superscript digits fail (L20).
    for bad_addr in ('[]:4433', '1.2.3.4:0', '1.2.3.4:99999', '1.2.3.4:²', '::1:4443'):
      with self.assertRaises(ValueError):
        wprs._rewrite_quic_direct_addrs([bad_addr], 'myhost.example')

    # Query delimiter injection / whitespace / control chars are rejected even when
    # allow_remote_relay=False (I16).
    for injected in (
        'https://relay.example.com&mdns=true',
        'https://relay.example.com?foo=1',
        'https://relay.example.com/a b',
        'https://relay.example.com/a\nb',
    ):
      with self.assertRaises(ValueError):
        wprs._build_quic_endpoint_uri(
            {
                'endpoint_id': server_id,
                'direct_addrs': ['0.0.0.0:4443'],
                'relay_url': injected,
                'mdns': False,
            },
            'myhost.example',
        )

    # Relay-only bootstrap fails loudly unless --quic-allow-remote-relay is enabled.
    with self.assertRaisesRegex(
        ValueError, re.escape('--quic-allow-remote-relay')
    ):
      wprs._build_quic_endpoint_uri(
          {
              'endpoint_id': server_id,
              'direct_addrs': [],
              'relay_url': 'https://relay.example.com',
              'mdns': False,
          },
          'myhost.example',
      )

    # Even with allow_remote_relay=True, reject non-https, loopback, link-local,
    # and private IP relay URLs.
    for unsafe_relay in (
        'http://relay.example.com',
        'https://127.0.0.1:443',
        'https://[::1]:443',
        'https://localhost/relay',
        'https://169.254.169.254/latest',
        'https://10.0.0.1/relay',
        'https://192.168.1.1/relay',
        'https://user:pass@relay.example.com',
        'https://relay.example.com#frag',
    ):
      with self.assertRaises(ValueError):
        wprs._build_quic_endpoint_uri(
            {
                'endpoint_id': server_id,
                'direct_addrs': [],
                'relay_url': unsafe_relay,
                'mdns': False,
            },
            'myhost.example',
            allow_remote_relay=True,
        )

    # Relay-only public https:// succeeds when opted in.
    self.assertEqual(
        wprs._build_quic_endpoint_uri(
            {
                'endpoint_id': server_id,
                'direct_addrs': [],
                'relay_url': 'https://relay.example.com',
                'mdns': False,
            },
            'myhost.example',
            allow_remote_relay=True,
        ),
        f'quic://{server_id}?relay=https://relay.example.com',
    )

  def test_parse_remote_attach_quic_output_handles_multiline_error_and_noise(
      self,
  ) -> None:
    server_id = 'ef' * 32
    # Raw multi-line error (L16) returns (dir, None, None, err) instead of raising.
    out = 'banner noise\nDIR=/run/user/1000\nQUIC_BOOTSTRAP_ERR=Failed:\nCaused by: in use\n'
    remote_dir, host, payload, err = wprs._parse_remote_attach_quic_output(
        out, expect_host=False
    )
    self.assertEqual(remote_dir, '/run/user/1000')
    self.assertIsNone(host)
    self.assertIsNone(payload)
    self.assertIn('Failed:', err or '')
    self.assertIn('Caused by: in use', err or '')

    # JSON-encoded multi-line error from updated remote snippet is decoded cleanly.
    encoded_err = json.dumps('Line one\nLine two')
    out_json = f'DIR=/run/user/1000\nHOST=devbox\nQUIC_BOOTSTRAP_ERR={encoded_err}\n'
    remote_dir2, host2, payload2, err2 = wprs._parse_remote_attach_quic_output(
        out_json, expect_host=True
    )
    self.assertEqual(remote_dir2, '/run/user/1000')
    self.assertEqual(host2, 'devbox')
    self.assertIsNone(payload2)
    self.assertEqual(err2, 'Line one Line two')

    # Stray stdout lines before DIR= do not break valid QUIC_BOOTSTRAP=.
    out_ok = (
        'welcome motd\nDIR=/run/user/1000\n'
        f'QUIC_BOOTSTRAP={json.dumps({"endpoint_id": server_id})}\n'
    )
    self.assertEqual(
        wprs._parse_remote_attach_quic_output(out_ok, expect_host=False),
        ('/run/user/1000', None, {'endpoint_id': server_id}, None),
    )

  def test_strict_quic_bootstrap_uses_oneshot_ssh_without_control_persist(
      self,
  ) -> None:
    client_id = '55' * 32
    server_id = '66' * 32
    ssh_cfg = wprs._ResolvedSshConfig(
        destination_hash='quiconeshot1234',
        keepalive_args=('-o', 'ServerAliveInterval=15'),
        hostname='198.51.100.10',
    )
    self.enter_context(
        mock.patch.object(
            wprs, '_resolve_ssh_config', autospec=True, return_value=ssh_cfg
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'check_ssh_tunnel', autospec=True, return_value=False
        )
    )
    mock_start_tunnel = self.enter_context(
        mock.patch.object(wprs, 'start_ssh_tunnel', autospec=True)
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_probe_local_wprsc_quic_id',
            autospec=True,
            return_value=(client_id, None),
        )
    )
    bootstrap_json = json.dumps({
        'endpoint_id': server_id,
        'direct_addrs': ['0.0.0.0:4443'],
        'relay_url': None,
        'mdns': False,
        'expires_in_s': 300,
    })
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(
                [], 0, stdout=f'DIR=/run/user/1000\nQUIC_BOOTSTRAP={bootstrap_json}\n'
            ),
        )
    )
    mock_maybe_start = self.enter_context(
        mock.patch.object(
            wprs, 'maybe_start_wprsc', autospec=True, return_value=None
        )
    )

    args = self.parse_args([
        '--transport=quic',
        '--quic-fallback=false',
        '--audio-forwarding=false',
        'myhost',
        'attach',
    ])
    wprs.attach(args)
    self.assertEqual(mock_start_tunnel.mock_calls, [])
    self.assertEqual(len(mock_run.mock_calls), 1)
    ssh_cmd = mock_run.call_args.args[0]
    self.assertIn('ControlMaster=no', ssh_cmd)
    self.assertIn('ControlPersist=no', ssh_cmd)
    self.assertNotIn('ControlPersist=yes', ssh_cmd)
    dd_idx = ssh_cmd.index('--')
    self.assertEqual(ssh_cmd[dd_idx + 1], 'myhost')
    self.assertEqual(len(mock_maybe_start.mock_calls), 1)

  def test_response_from_json_and_info_snapshot_quic_transport(self) -> None:
    # L21: ignore unknown keys, raise ValueError (not TypeError) on invalid inputs.
    resp = wprs.Response.from_json('{"status":"Ok","payload":"hi","extra":1}')
    self.assertEqual(resp, wprs.Response(status='Ok', payload='hi'))
    for bad in ('[]', 'null', '{"status":1,"payload":"x"}', '{"status":"Ok"}'):
      with self.assertRaises(ValueError):
        wprs.Response.from_json(bad)

    dest = 'quichost'
    dest_hash = 'c' * 64
    self.enter_context(
        mock.patch.object(
            wprs,
            '_resolve_ssh_config',
            autospec=True,
            return_value=wprs._ResolvedSshConfig(
                destination_hash=dest_hash,
                keepalive_args=(),
                hostname='198.51.100.10',
            ),
        )
    )
    args = self.parse_args([dest, 'info'])
    wprs.save_session_record(
        wprs.SessionRecord(
            version=1,
            destination=dest,
            destination_hash=dest_hash,
            supervisor='detached',
            unit_name=None,
            pid=os.getpid(),
            log_file='/tmp/w.log',
            socket_path=f'quic://{"0" * 64}@198.51.100.10:4443',
            control_socket_path=os.path.join(
                wprs.socket_dir(), f'wprsc-ctrl_{dest_hash}.sock'
            ),
            wprsc_cmd=['wprsc'],
            wprsc_env={},
            ssh_tunnel_args=[],
            started_at='2026-01-01T00:00:00Z',
            transport='quic',
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_probe_local_binary',
            autospec=True,
            return_value={
                'path': '/usr/bin/wprsc',
                'build_info': None,
                'error': None,
            },
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_check_ssh_control_master_silent',
            autospec=True,
            return_value=False,
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_probe_remote_doctor',
            autospec=True,
            return_value=None,
        )
    )
    snapshot, _ = wprs.collect_info_snapshot(args, allow_remote_probe=False)
    self.assertEqual(snapshot['transport'], 'quic')


class FidofwdAndLauncherConfigTest(_WprsTestCase):

  def _make_fake_fidofwd_bin(self, name: str = 'fidofwd') -> str:
    bin_dir = self.enter_context(tempfile.TemporaryDirectory())
    path = os.path.join(bin_dir, name)
    with open(path, 'w', encoding='utf-8') as f:
      f.write('#!/bin/sh\nexit 0\n')

    os.chmod(path, 0o755)
    return path

  def _write_json(self, path: str, payload: object) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
      json.dump(payload, f)

    return path

  def test_fido_defaults_disabled_and_no_forwards_or_spawns(self) -> None:
    args = self.parse_args(['myhost', 'attach'])
    self.assertFalse(args.fido_forwarding)
    self.assertEqual(args.fidofwd_path, 'fidofwd')
    self.assertEqual(args.fidofwd_remote_socket, '/run/fidofwd/fidofwd.sock')
    self.assertEqual(args.fidofwd_args, [])
    self.assertIsNone(args.config_file)

    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value='defhash123456',
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'remote_socket_dir',
            autospec=True,
            return_value='/run/user/1000',
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(args=['ssh'], returncode=0),
        )
    )
    mock_start_fido = self.enter_context(
        mock.patch.object(wprs, 'maybe_start_fidofwd', autospec=True)
    )
    self.enter_context(
        mock.patch.object(
            wprs, '_validate_required_helper_binaries', autospec=True
        )
    )
    mock_start_audio = self.enter_context(
        mock.patch.object(wprs, 'maybe_start_audiofwd', autospec=True)
    )

    wprs.forward_sockets(args)
    wprs.cancel_socket_forwards(args)
    for call_item in mock_run.mock_calls:
      cmd = call_item.args[0]
      self.assertFalse(
          any('fidofwd' in tok for tok in cmd), f'Unexpected fidofwd in {cmd!r}'
      )

    self.enter_context(
        mock.patch.object(
            wprs, 'check_ssh_tunnel', autospec=True, return_value=True
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'prepare_remote_attach',
            autospec=True,
            return_value='/run/user/1000',
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'maybe_start_wprsc',
            autospec=True,
            return_value=wprs.Capabilities(xwayland=False),
        )
    )
    wprs.attach(args)
    self.assertEqual(mock_start_fido.mock_calls, [])
    self.assertEqual(mock_start_audio.mock_calls, [mock.call(args)])

  def test_launcher_config_default_explicit_and_cli_precedence(self) -> None:
    self.assertEqual(
        wprs.default_config_file_path(),
        os.path.join(self.config_dir, 'wprs', 'wprs.json'),
    )
    # Relative XDG_CONFIG_HOME falls back to ~/.config/wprs/wprs.json.
    self.enter_context(
        mock.patch.dict(
            os.environ,
            {'XDG_CONFIG_HOME': 'relative/cfg', 'HOME': '/home/alice'},
        )
    )
    self.assertEqual(
        wprs.default_config_file_path(), '/home/alice/.config/wprs/wprs.json'
    )

    # Restore absolute XDG_CONFIG_HOME and write default wprs.json.
    self.enter_context(
        mock.patch.dict(os.environ, {'XDG_CONFIG_HOME': self.config_dir})
    )
    default_cfg = self._write_json(
        wprs.default_config_file_path(),
        {
            'fido_forwarding': True,
            'fidofwd_path': '/opt/bin/fidofwd',
            'fidofwd_remote_socket': '/run/custom/fidofwd.sock',
            'fidofwd_args': ['--no-prompt', '--log-level=debug'],
            'transport': 'quic',
            'print_stacktrace': False,
            'title_prefix_hostname': True,
            'wprsc_args': '--foo bar',
            'wprsd_xwayland_display': ':105',
        },
    )
    self.assertTrue(os.path.isfile(default_cfg))

    parsed = self.parse_args(['myhost', 'attach'])
    self.assertTrue(parsed.fido_forwarding)
    self.assertEqual(parsed.fidofwd_path, '/opt/bin/fidofwd')
    self.assertEqual(parsed.fidofwd_remote_socket, '/run/custom/fidofwd.sock')
    self.assertEqual(parsed.fidofwd_args, ['--no-prompt', '--log-level=debug'])
    self.assertEqual(parsed.transport, 'quic')
    self.assertFalse(parsed.debug)
    self.assertTrue(parsed.title_prefix_hostname)
    self.assertEqual(parsed.title_prefix, '')
    self.assertEqual(parsed.wprsc_args, ['--foo', 'bar'])
    self.assertEqual(parsed.wprsd_xwayland_display, ':105')

    # CLI flags override config-file values (including empty --fidofwd-args
    # and mutually exclusive title prefix options).
    overridden = self.parse_args([
        '--fido-forwarding=false',
        '--fidofwd-path=/usr/bin/fidofwd',
        '--fidofwd-remote-socket=/tmp/override.sock',
        '--fidofwd-args=',
        '--transport=ssh',
        '--print-stacktrace=true',
        '--title-prefix=work',
        'myhost',
        'attach',
    ])
    self.assertFalse(overridden.fido_forwarding)
    self.assertEqual(overridden.fidofwd_path, '/usr/bin/fidofwd')
    self.assertEqual(overridden.fidofwd_remote_socket, '/tmp/override.sock')
    self.assertEqual(overridden.fidofwd_args, [])
    self.assertEqual(overridden.transport, 'ssh')
    self.assertTrue(overridden.debug)
    self.assertEqual(overridden.title_prefix, 'work')
    self.assertFalse(overridden.title_prefix_hostname)
    self.assertFalse(overridden.title_prefix_fqdn)

    # Explicit --config-file overrides the default config path, and `--quic`
    # overrides `"transport": "ssh"` in the explicit config.
    explicit_path = self._write_json(
        os.path.join(self.config_dir, 'custom.json'),
        {
            'fido_forwarding': False,
            'fidofwd_args': '--prompt-delay-ms 250',
            'transport': 'ssh',
        },
    )
    parsed_explicit = self.parse_args([
        '--config-file',
        explicit_path,
        '--quic',
        'myhost',
        'attach',
    ])
    self.assertEqual(parsed_explicit.config_file, explicit_path)
    self.assertFalse(parsed_explicit.fido_forwarding)
    self.assertEqual(parsed_explicit.fidofwd_path, 'fidofwd')
    self.assertEqual(
        parsed_explicit.fidofwd_args, ['--prompt-delay-ms', '250']
    )
    self.assertEqual(parsed_explicit.transport, 'quic')

  def test_launcher_config_and_fidofwd_path_errors_fail_loudly(self) -> None:
    missing_path = os.path.join(self.config_dir, 'does-not-exist.json')
    self.assertEqual(
        wprs.load_launcher_config(missing_path, required=False), {}
    )
    with self.assertRaisesRegex(
        FileNotFoundError, re.escape(missing_path)
    ):
      wprs.load_launcher_config(missing_path, required=True)

    err_missing = io.StringIO()
    with contextlib.redirect_stderr(err_missing):
      with self.assertRaises(SystemExit) as cm:
        self.parse_args(['--config-file', missing_path, 'myhost', 'attach'])

    self.assertEqual(cm.exception.code, 2)
    self.assertIn(missing_path, err_missing.getvalue())

    # Unreadable config (directory path) fails loudly with path in message.
    dir_as_cfg = os.path.join(self.config_dir, 'is_a_dir')
    os.mkdir(dir_as_cfg)
    with self.assertRaisesRegex(OSError, re.escape(dir_as_cfg)):
      wprs.load_launcher_config(dir_as_cfg, required=True)

    if os.geteuid() != 0:
      unreadable = self._write_json(
          os.path.join(self.config_dir, 'unreadable.json'),
          {'fido_forwarding': True},
      )
      os.chmod(unreadable, 0o000)
      self.addCleanup(os.chmod, unreadable, 0o600)
      err_unreadable = io.StringIO()
      with contextlib.redirect_stderr(err_unreadable):
        with self.assertRaises(SystemExit) as cm_unreadable:
          self.parse_args(['--config-file', unreadable, 'myhost', 'attach'])

      self.assertEqual(cm_unreadable.exception.code, 2)
      self.assertIn(unreadable, err_unreadable.getvalue())

    # Invalid UTF-8 bytes fail loudly with path.
    bad_utf8 = os.path.join(self.config_dir, 'bad_utf8.json')
    with open(bad_utf8, 'wb') as f:
      f.write(b'\xff\xfe')

    with self.assertRaisesRegex(ValueError, re.escape(bad_utf8)):
      wprs.load_launcher_config(bad_utf8, required=True)

    # Malformed JSON, non-object JSON, unknown key, wrong types, invalid values.
    malformed = os.path.join(self.config_dir, 'malformed.json')
    with open(malformed, 'w', encoding='utf-8') as f:
      f.write('{not json')

    with self.assertRaisesRegex(ValueError, re.escape(malformed)):
      wprs.load_launcher_config(malformed, required=True)

    bad_payloads: tuple[tuple[str, object], ...] = (
        ('non_object', ['list']),
        ('unknown_key', {'unknown_option': True}),
        ('nested_config_file', {'config_file': '/tmp/x.json'}),
        ('bool_as_str', {'fido_forwarding': 'true'}),
        ('bool_as_int', {'fido_forwarding': 1}),
        ('bool_as_null', {'fido_forwarding': None}),
        ('path_as_int', {'fidofwd_path': 123}),
        ('path_empty', {'fidofwd_path': '   '}),
        ('path_newline', {'fidofwd_path': '/bin/fidofwd\n'}),
        ('sock_nul', {'fidofwd_remote_socket': '/run/fido\0.sock'}),
        ('args_bad_list', {'fidofwd_args': ['--ok', 5]}),
        ('args_bad_quote', {'fidofwd_args': "'unclosed"}),
        ('args_as_dict', {'fidofwd_args': {'a': 'b'}}),
        ('bad_transport', {'transport': 'udp'}),
        ('bad_opt_str', {'wprsd_xwayland_display': 100}),
        (
            'mutually_exclusive_title',
            {'title_prefix': 'work', 'title_prefix_hostname': True},
        ),
    )
    for name, payload in bad_payloads:
      with self.subTest(case=name):
        cfg_path = self._write_json(
            os.path.join(self.config_dir, f'{name}.json'), payload
        )
        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
          with self.assertRaises(SystemExit) as cm_bad:
            self.parse_args(['--config-file', cfg_path, 'myhost', 'attach'])

        self.assertEqual(cm_bad.exception.code, 2)
        self.assertIn(cfg_path, err_buf.getvalue())

    # CLI validation for --fidofwd-path, --fidofwd-remote-socket, --config-file.
    bad_cli_cases: tuple[list[str], ...] = (
        ['--fidofwd-path=', 'myhost', 'attach'],
        ['--fidofwd-path=   ', 'myhost', 'attach'],
        ['--fidofwd-path=/bin/fido\n', 'myhost', 'attach'],
        ['--fidofwd-path=/bin/fido\r', 'myhost', 'attach'],
        ['--fidofwd-path=/bin/fido\0', 'myhost', 'attach'],
        ['--fidofwd-remote-socket=', 'myhost', 'attach'],
        ['--fidofwd-remote-socket=/run/fido\n.sock', 'myhost', 'attach'],
        ['--fidofwd-remote-socket=/run/fido\0.sock', 'myhost', 'attach'],
        ['--config-file=', 'myhost', 'attach'],
        ['--config-file=/tmp/bad\n.json', 'myhost', 'attach'],
    )
    for argv in bad_cli_cases:
      with self.subTest(argv=argv):
        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
          with self.assertRaises(SystemExit) as cm_cli:
            self.parse_args(argv)

        self.assertEqual(cm_cli.exception.code, 2)

  def test_fido_forwarding_rejected_for_local_and_direct_destinations(
      self,
  ) -> None:
    mock_run = self.enter_context(
        mock.patch.object(subprocess, 'run', autospec=True)
    )
    mock_popen = self.enter_context(
        mock.patch.object(subprocess, 'Popen', autospec=True)
    )

    for local_dest in ('localhost', '127.0.0.1', '::1'):
      args = self.parse_args(['--fido-forwarding=true', local_dest, 'attach'])
      with self.assertRaisesRegex(
          RuntimeError,
          re.escape(
              '--fido-forwarding is not supported for local destination'
          ),
      ):
        wprs.attach(args)

      run_args = self.parse_args(
          ['--fido-forwarding=true', local_dest, 'run', 'foot']
      )
      with self.assertRaisesRegex(
          RuntimeError,
          re.escape('already access local security keys directly'),
      ):
        wprs.run(run_args)

    for direct_dest in (
        f'unix://{os.path.join(self.runtime_dir, "missing-direct.sock")}',
        'tcp://127.0.0.1:4444',
        'vsock://3:4444',
        f'quic://{"a" * 64}@127.0.0.1:4443',
    ):
      args = self.parse_args([
          '--fido-forwarding=true',
          '--fidofwd-remote-socket=/run/fidofwd/fidofwd.sock',
          direct_dest,
          'attach',
      ])
      with self.assertRaisesRegex(
          RuntimeError,
          re.escape(
              'direct non-SSH transports do not have an SSH tunnel to forward'
              ' /run/fidofwd/fidofwd.sock'
          ),
      ):
        wprs.attach(args)

    self.assertEqual(mock_run.mock_calls, [])
    self.assertEqual(mock_popen.mock_calls, [])

    # Setting fido_forwarding in default config must not break `wprs list`.
    self._write_json(wprs.default_config_file_path(), {'fido_forwarding': True})
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
      self.assertEqual(wprs.main(['list']), 0)

    self.assertIn('No wprs sessions found.', out.getvalue())

  def test_ssh_forward_cancel_retry_and_stop_tunnel_with_fidofwd(self) -> None:
    dest_hash = 'f1d0abcd1234567890abcdef12345678'
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value=dest_hash,
        )
    )
    mock_remote_dir = self.enter_context(
        mock.patch.object(
            wprs,
            'remote_socket_dir',
            autospec=True,
            return_value='/run/user/1000',
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(args=['ssh'], returncode=0),
        )
    )

    args = self.parse_args([
        '--fido-forwarding=true',
        '--fidofwd-remote-socket=/run/fidofwd/custom.sock',
        'myhost',
        'attach',
    ])
    wprs_sock = wprs.get_wprs_socket_path(args)
    audio_sock = wprs.get_audiofwd_socket_path(args)
    fido_sock = wprs.get_fidofwd_socket_path(args)
    self.assertEqual(
        fido_sock, os.path.join(self.runtime_dir, f'fidofwd_{dest_hash}.sock')
    )

    wprs.forward_sockets(args)
    wprs.cancel_socket_forwards(args)
    self.assertEqual(
        mock_run.mock_calls,
        [
            mock.call(
                wprs.ssh_common_args(persist=False)
                + [
                    '-O',
                    'forward',
                    '-L',
                    f'{wprs_sock}:/run/user/1000/wprs.sock',
                    '-L',
                    f'{audio_sock}:/run/user/1000/audiofwd.sock',
                    '-L',
                    f'{fido_sock}:/run/fidofwd/custom.sock',
                    '--',
                    'myhost',
                ],
                env=os.environ,
                check=True,
                timeout=wprs._SSH_MUX_TIMEOUT_S,
            ),
            mock.call(
                wprs.ssh_common_args(persist=False)
                + [
                    '-O',
                    'cancel',
                    '-L',
                    f'{wprs_sock}:/run/user/1000/wprs.sock',
                    '-L',
                    f'{audio_sock}:/run/user/1000/audiofwd.sock',
                    '-L',
                    f'{fido_sock}:/run/fidofwd/custom.sock',
                    '--',
                    'myhost',
                ],
                env=os.environ,
                timeout=wprs._SSH_MUX_TIMEOUT_S,
            ),
        ],
    )

    # With forward_wprs_socket=False and audio_forwarding=False,
    # fidofwd-only forwarding does not need remote_socket_dir().
    mock_run.reset_mock()
    mock_remote_dir.reset_mock()
    args_fido_only = self.parse_args([
        '--fido-forwarding=true',
        '--audio-forwarding=false',
        'myhost',
        'attach',
    ])
    wprs.forward_sockets(args_fido_only, forward_wprs_socket=False)
    self.assertEqual(mock_remote_dir.mock_calls, [])
    self.assertEqual(
        mock_run.mock_calls,
        [
            mock.call(
                wprs.ssh_common_args(persist=False)
                + [
                    '-O',
                    'forward',
                    '-L',
                    f'{fido_sock}:/run/fidofwd/fidofwd.sock',
                    '--',
                    'myhost',
                ],
                env=os.environ,
                check=True,
                timeout=wprs._SSH_MUX_TIMEOUT_S,
            )
        ],
    )

    # `_forward_sockets_with_retry` unlinks stale fidofwd socket before forward
    # and on retry after canceling stale forwards.
    with open(fido_sock, 'w', encoding='utf-8') as f:
      f.write('')

    self.enter_context(
        mock.patch.object(
            wprs, 'check_ssh_tunnel', autospec=True, return_value=True
        )
    )
    self.enter_context(mock.patch.object(time, 'sleep', autospec=True))
    events: list[str] = []

    def fake_forward(
        a: argparse.Namespace, *, forward_wprs_socket: bool = True
    ) -> None:
      del a
      events.append(f'forward:{forward_wprs_socket}:{os.path.exists(fido_sock)}')
      if len(events) == 1:
        # Recreate stale file to verify retry also unlinks it after cancel.
        with open(fido_sock, 'w', encoding='utf-8') as f:
          f.write('')

        raise subprocess.CalledProcessError(255, ['ssh'])

    mock_cancel = self.enter_context(
        mock.patch.object(wprs, 'cancel_socket_forwards', autospec=True)
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'forward_sockets', autospec=True, side_effect=fake_forward
        )
    )
    wprs._forward_sockets_with_retry(args_fido_only, forward_wprs_socket=False)
    # First attempt preserves an existing socket on a healthy tunnel (so an
    # already-registered OpenSSH `-L` forward is not broken); retry unlinks it
    # after `cancel_socket_forwards`.
    self.assertEqual(
        events, ['forward:False:True', 'forward:False:False']
    )
    self.assertEqual(
        mock_cancel.mock_calls,
        [mock.call(args_fido_only, forward_wprs_socket=False)],
    )

    # `stop_ssh_tunnel` unlinks both wprs and fidofwd sockets, preserving ctrl.
    ctrl_sock = wprs.get_wprs_control_socket_path(args)
    for sock_path in (wprs_sock, fido_sock, ctrl_sock):
      with open(sock_path, 'w', encoding='utf-8') as f:
        f.write('')

    mock_run.reset_mock()
    wprs.stop_ssh_tunnel(self.parse_args(['myhost', 'detach']))
    self.assertFalse(os.path.exists(wprs_sock))
    self.assertFalse(os.path.exists(fido_sock))
    self.assertTrue(os.path.exists(ctrl_sock))

  def test_attach_quic_strict_forwards_fidofwd_and_supervises_after_wprsc(
      self,
  ) -> None:
    client_id = '11' * 32
    server_id = '22' * 32
    dest_hash = 'quicfido1234567890abcdef'
    fake_fidofwd = self._make_fake_fidofwd_bin()
    ssh_cfg = wprs._ResolvedSshConfig(
        destination_hash=dest_hash,
        keepalive_args=(),
        hostname='10.20.30.40',
    )
    self.enter_context(
        mock.patch.object(
            wprs, '_resolve_ssh_config', autospec=True, return_value=ssh_cfg
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'check_ssh_tunnel', autospec=True, return_value=True
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_probe_local_wprsc_quic_id',
            autospec=True,
            return_value=(client_id, None),
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_prepare_remote_attach_with_quic_bootstrap',
            autospec=True,
            return_value=(
                '/run/user/1000',
                {
                    'endpoint_id': server_id,
                    'direct_addrs': ['0.0.0.0:4443'],
                    'relay_url': None,
                    'mdns': False,
                },
                None,
            ),
        )
    )
    mock_forward = self.enter_context(
        mock.patch.object(wprs, 'forward_sockets', autospec=True)
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'has_systemd_user', autospec=True, return_value=False
        )
    )

    fake_wprsc = mock.create_autospec(subprocess.Popen, instance=True)
    fake_wprsc.pid = 7001
    fake_fido_proc = mock.create_autospec(subprocess.Popen, instance=True)
    fake_fido_proc.pid = 7002
    mock_popen = self.enter_context(
        mock.patch.object(
            subprocess,
            'Popen',
            autospec=True,
            side_effect=[fake_wprsc, fake_fido_proc],
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'query_capabilities',
            autospec=True,
            return_value=wprs.Capabilities(xwayland=False),
        )
    )

    args = self.parse_args([
        '--quic',
        '--quic-fallback=false',
        '--audio-forwarding=false',
        '--fido-forwarding=true',
        f'--fidofwd-path={fake_fidofwd}',
        '--fidofwd-args=--no-prompt --prompt-delay-ms 50',
        'myhost',
        'attach',
    ])
    wprs.attach(args)

    # Even with --quic-fallback=false and --audio-forwarding=false,
    # fidofwd socket forwarding runs with forward_wprs_socket=False.
    self.assertEqual(
        mock_forward.mock_calls, [mock.call(args, forward_wprs_socket=False)]
    )
    self.assertEqual(len(mock_popen.mock_calls), 2)
    fidofwd_cmd = mock_popen.mock_calls[1].args[0]
    expected_fido_sock = os.path.join(
        self.runtime_dir, f'fidofwd_{dest_hash}.sock'
    )
    self.assertEqual(
        fidofwd_cmd,
        [
            fake_fidofwd,
            '--socket',
            expected_fido_sock,
            '--no-prompt',
            '--prompt-delay-ms',
            '50',
        ],
    )

    session_entry = wprs.find_session_by_hash(dest_hash)
    assert session_entry is not None
    _, record = session_entry
    self.assertEqual(record.transport, 'quic')
    self.assertEqual(record.fidofwd_socket_path, expected_fido_sock)
    self.assertIsNone(record.fidofwd_unit_name)
    self.assertEqual(record.fidofwd_pid, 7002)
    self.assertEqual(
        record.fidofwd_log_file,
        os.path.join(self.state_dir, 'wprs', f'fidofwd_{dest_hash[:12]}.log'),
    )
    assert record.fidofwd_log_file is not None
    self.assertEqual(stat.S_IMODE(os.stat(record.fidofwd_log_file).st_mode), 0o600)

  def test_fidofwd_systemd_supervision_reuse_and_detach_without_flag(
      self,
  ) -> None:
    dest_hash = 'abcdef0123456789abcdef0123456789'
    fake_fidofwd = self._make_fake_fidofwd_bin()
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value=dest_hash,
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'has_systemd_user', autospec=True, return_value=True
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'check_ssh_tunnel', autospec=True, return_value=True
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'prepare_remote_attach',
            autospec=True,
            return_value='/run/user/1000',
        )
    )
    self.enter_context(
        mock.patch.object(wprs, 'forward_sockets', autospec=True)
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'query_capabilities',
            autospec=True,
            return_value=wprs.Capabilities(xwayland=False),
        )
    )
    clean_env = {
        'WAYLAND_DISPLAY': 'wayland-1',
        'XDG_RUNTIME_DIR': self.runtime_dir,
        'XDG_CONFIG_HOME': self.config_dir,
        'XDG_CURRENT_DESKTOP': 'sway',
        'PATH': '/usr/bin',
        'HOME': '/home/alice',
        'UNRELATED_SECRET': 'nope',
    }
    self.enter_context(mock.patch.dict(os.environ, clean_env, clear=True))

    wprsc_unit = wprs.systemd_unit_name(dest_hash)
    fido_unit = wprs.fidofwd_systemd_unit_name(dest_hash)
    self.assertEqual(fido_unit, 'wprs-fidofwd-abcdef012345.service')

    mock_unit_active = self.enter_context(
        mock.patch.object(
            wprs, 'is_systemd_unit_active', autospec=True, return_value=False
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            side_effect=[
                # wprsc: reset-failed, systemd-run, show MainPID
                subprocess.CompletedProcess(args=['systemctl'], returncode=0),
                subprocess.CompletedProcess(args=['systemd-run'], returncode=0),
                subprocess.CompletedProcess(
                    args=['systemctl'], returncode=0, stdout='5001\n'
                ),
                # fidofwd: reset-failed, systemd-run, show MainPID
                subprocess.CompletedProcess(args=['systemctl'], returncode=0),
                subprocess.CompletedProcess(args=['systemd-run'], returncode=0),
                subprocess.CompletedProcess(
                    args=['systemctl'], returncode=0, stdout='5002\n'
                ),
            ],
        )
    )

    args = self.parse_args([
        '--audio-forwarding=false',
        '--fido-forwarding=true',
        f'--fidofwd-path={fake_fidofwd}',
        '--fidofwd-args=--prompt-delay-ms=100',
        'myhost',
        'attach',
    ])
    wprs.attach(args)

    fido_sock = wprs.get_fidofwd_socket_path(args)
    systemd_call_cmd = mock_run.mock_calls[4].args[0]
    self.assertEqual(systemd_call_cmd[0:4], [
        'systemd-run',
        '--user',
        f'--unit={fido_unit}',
        '--description=fidofwd session for myhost',
    ])
    self.assertIn('--setenv=WAYLAND_DISPLAY=wayland-1', systemd_call_cmd)
    self.assertIn(
        f'--setenv=XDG_RUNTIME_DIR={self.runtime_dir}', systemd_call_cmd
    )
    self.assertIn('--setenv=RUST_BACKTRACE=1', systemd_call_cmd)
    self.assertFalse(
        any('UNRELATED_SECRET' in tok for tok in systemd_call_cmd)
    )
    sep_idx = systemd_call_cmd.index('--')
    self.assertEqual(
        systemd_call_cmd[sep_idx + 1 :],
        [fake_fidofwd, '--socket', fido_sock, '--prompt-delay-ms=100'],
    )

    session_entry = wprs.find_session_by_hash(dest_hash)
    assert session_entry is not None
    _, record = session_entry
    self.assertEqual(record.fidofwd_socket_path, fido_sock)
    self.assertEqual(record.fidofwd_unit_name, fido_unit)
    self.assertEqual(record.fidofwd_pid, 5002)
    self.assertIsNone(record.fidofwd_log_file)

    # Repeated attach preserves both live wprsc and live fidofwd without
    # spawning a second unit.
    mock_run.reset_mock()
    mock_run.side_effect = None
    mock_unit_active.return_value = True
    wprs.attach(args)
    self.assertEqual(mock_run.mock_calls, [])

    # Detaching WITHOUT --fido-forwarding stops BOTH wprsc and fidofwd units
    # and unlinks fidofwd_<hash>.sock.
    with open(fido_sock, 'w', encoding='utf-8') as f:
      f.write('')

    mock_stop_unit = self.enter_context(
        mock.patch.object(wprs, 'stop_systemd_unit', autospec=True)
    )
    mock_run.return_value = subprocess.CompletedProcess(
        args=['ssh'], returncode=0
    )
    detach_args = self.parse_args(['myhost', 'detach'])
    self.assertFalse(detach_args.fido_forwarding)
    wprs.detach(detach_args)

    self.assertEqual(
        mock_stop_unit.mock_calls,
        [mock.call(wprsc_unit), mock.call(fido_unit, label='fidofwd')],
    )
    self.assertFalse(os.path.exists(fido_sock))
    self.assertIsNone(wprs.find_session_by_hash(dest_hash))

  def test_fidofwd_not_started_if_wprsc_fails(self) -> None:
    dest_hash = 'deadbeef1234567890abcdef12345678'
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value=dest_hash,
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'check_ssh_tunnel', autospec=True, return_value=True
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'prepare_remote_attach',
            autospec=True,
            return_value='/run/user/1000',
        )
    )
    self.enter_context(
        mock.patch.object(wprs, 'forward_sockets', autospec=True)
    )
    self.enter_context(
        mock.patch.object(
            wprs, '_validate_required_helper_binaries', autospec=True
        )
    )
    mock_start_audio = self.enter_context(
        mock.patch.object(wprs, 'maybe_start_audiofwd', autospec=True)
    )
    mock_start_fido = self.enter_context(
        mock.patch.object(wprs, 'maybe_start_fidofwd', autospec=True)
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'maybe_start_wprsc',
            autospec=True,
            side_effect=RuntimeError('wprsc exited'),
        )
    )
    fake_fidofwd = self._make_fake_fidofwd_bin()
    args = self.parse_args([
        '--fido-forwarding=true',
        f'--fidofwd-path={fake_fidofwd}',
        'myhost',
        'attach',
    ])
    with self.assertRaisesRegex(RuntimeError, 'wprsc exited'):
      wprs.attach(args)

    self.assertEqual(mock_start_audio.mock_calls, [])
    self.assertEqual(mock_start_fido.mock_calls, [])

  def test_fidofwd_missing_binary_and_spawn_errors_are_actionable(
      self,
  ) -> None:
    dest_hash = 'deadbeef1234567890abcdef12345678'
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value=dest_hash,
        )
    )
    missing_bin = os.path.join(self.runtime_dir, 'no-such-fidofwd')
    args_missing = self.parse_args([
        '--fido-forwarding=true',
        f'--fidofwd-path={missing_bin}',
        'myhost',
        'attach',
    ])
    with self.assertRaisesRegex(
        FileNotFoundError,
        f'{re.escape(missing_bin)}.*{re.escape("fidofwd/")}.*{re.escape("--fidofwd-path")}',
    ):
      wprs.maybe_start_fidofwd(args_missing)

    # Non-executable file is also rejected clearly.
    non_exec = os.path.join(self.runtime_dir, 'non-exec-fidofwd')
    with open(non_exec, 'w', encoding='utf-8') as f:
      f.write('not executable\n')

    os.chmod(non_exec, 0o644)
    args_non_exec = self.parse_args([
        '--fido-forwarding=true',
        f'--fidofwd-path={non_exec}',
        'myhost',
        'attach',
    ])
    with self.assertRaisesRegex(
        FileNotFoundError,
        f'{re.escape(non_exec)}.*{re.escape("--fidofwd-path")}',
    ):
      wprs.maybe_start_fidofwd(args_non_exec)

    # systemd-run failure raises a clear RuntimeError naming unit and path.
    fake_fidofwd = self._make_fake_fidofwd_bin()
    self.enter_context(
        mock.patch.object(
            wprs, 'has_systemd_user', autospec=True, return_value=True
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'is_systemd_unit_active', autospec=True, return_value=False
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, '_reset_failed_systemd_unit', autospec=True
        )
    )
    self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            side_effect=subprocess.CalledProcessError(1, ['systemd-run']),
        )
    )
    args_sysd = self.parse_args([
        '--fido-forwarding=true',
        f'--fidofwd-path={fake_fidofwd}',
        'myhost',
        'attach',
    ])
    with self.assertRaisesRegex(
        RuntimeError,
        f'{re.escape("wprs-fidofwd-deadbeef1234.service")}.*{re.escape("--fidofwd-path")}',
    ):
      wprs.maybe_start_fidofwd(args_sysd)

  def test_wprsc_restart_stops_old_fidofwd_without_unlinking_forwarded_socket(
      self,
  ) -> None:
    dest_hash = '5566778899aabbccddeeff0011223344'
    fido_sock = os.path.join(self.runtime_dir, f'fidofwd_{dest_hash}.sock')
    wprs_sock = os.path.join(self.runtime_dir, f'wprs_{dest_hash}.sock')
    ctrl_sock = os.path.join(self.runtime_dir, f'wprsc-ctrl_{dest_hash}.sock')
    for path in (fido_sock, wprs_sock, ctrl_sock):
      with open(path, 'w', encoding='utf-8') as f:
        f.write('')

    wprs.save_session_record(
        wprs.SessionRecord(
            version=1,
            destination='myhost',
            destination_hash=dest_hash,
            supervisor='detached',
            unit_name=None,
            pid=4010,
            log_file=None,
            socket_path=wprs_sock,
            control_socket_path=ctrl_sock,
            wprsc_cmd=['wprsc', '--old'],
            wprsc_env={'WAYLAND_DEBUG': '0', 'RUST_BACKTRACE': '1'},
            ssh_tunnel_args=[],
            started_at='2026-12-08T00:00:00Z',
            transport='ssh',
            fidofwd_socket_path=fido_sock,
            fidofwd_unit_name=None,
            fidofwd_pid=4011,
            fidofwd_log_file=None,
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value=dest_hash,
        )
    )
    mock_stop_pid = self.enter_context(
        mock.patch.object(wprs, 'stop_detached_pid', autospec=True)
    )

    # stop_wprsc stops both wprsc and fidofwd, but preserves the SSH-owned
    # forwarded fidofwd_<hash>.sock (unlinked by stop_ssh_tunnel/detach).
    wprs.stop_wprsc(self.parse_args(['myhost', 'attach']))
    self.assertEqual(
        mock_stop_pid.mock_calls,
        [
            mock.call(4010, expected_starttime=None, kill_on_timeout=True),
            mock.call(
                4011,
                label='fidofwd',
                expected_starttime=None,
                kill_on_timeout=True,
            ),
        ],
    )
    self.assertTrue(os.path.exists(fido_sock))
    self.assertTrue(os.path.exists(wprs_sock))
    self.assertFalse(os.path.exists(ctrl_sock))

  def test_fidofwd_detached_reuse_sigkill_escalation_and_detach_all(
      self,
  ) -> None:
    # Verify stop_detached_pid escalates SIGTERM -> SIGKILL when requested.
    mock_killpg = self.enter_context(
        mock.patch.object(os, 'killpg', autospec=True)
    )
    self.enter_context(
        mock.patch.object(wprs, 'is_pid_alive', autospec=True, return_value=True)
    )
    self.enter_context(mock.patch.object(time, 'sleep', autospec=True))
    self.enter_context(
        mock.patch.object(
            time,
            'monotonic',
            autospec=True,
            side_effect=[0.0, 0.05, 2.5, 2.5, 4.0],
        )
    )
    wprs.stop_detached_pid(
        8888,
        timeout_s=2.0,
        poll_interval_s=0.05,
        label='fidofwd',
        kill_on_timeout=True,
    )
    self.assertEqual(
        mock_killpg.mock_calls,
        [mock.call(8888, signal.SIGTERM), mock.call(8888, signal.SIGKILL)],
    )

    # Verify detached reuse on repeated attach and teardown via detach_all.
    dest_hash = '1234abcd5678ef901234abcd5678ef90'
    fido_sock = os.path.join(self.runtime_dir, f'fidofwd_{dest_hash}.sock')
    wprs_sock = os.path.join(self.runtime_dir, f'wprs_{dest_hash}.sock')
    ctrl_sock = os.path.join(self.runtime_dir, f'wprsc-ctrl_{dest_hash}.sock')
    for path in (fido_sock, wprs_sock, ctrl_sock):
      with open(path, 'w', encoding='utf-8') as f:
        f.write('')

    record = wprs.SessionRecord(
        version=1,
        destination='myhost',
        destination_hash=dest_hash,
        supervisor='detached',
        unit_name=None,
        pid=9001,
        log_file=os.path.join(self.state_dir, 'wprs', 'wprsc.log'),
        socket_path=wprs_sock,
        control_socket_path=ctrl_sock,
        wprsc_cmd=['wprsc'],
        wprsc_env={'WAYLAND_DEBUG': '0', 'RUST_BACKTRACE': '1'},
        ssh_tunnel_args=['-p', '2222'],
        started_at='2026-12-08T00:00:00Z',
        transport='ssh',
        fidofwd_socket_path=fido_sock,
        fidofwd_unit_name=None,
        fidofwd_pid=9002,
        fidofwd_log_file=os.path.join(self.state_dir, 'wprs', 'fidofwd.log'),
        fidofwd_cmd=['fidofwd', '--socket', fido_sock],
    )
    session_path = wprs.save_session_record(record)

    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value=dest_hash,
        )
    )
    mock_popen = self.enter_context(
        mock.patch.object(subprocess, 'Popen', autospec=True)
    )
    args = self.parse_args(['--fido-forwarding=true', 'myhost', 'attach'])
    # Live detached fidofwd for same socket is preserved without spawning.
    wprs.maybe_start_fidofwd(args)
    self.assertEqual(mock_popen.mock_calls, [])

    mock_stop_detached = self.enter_context(
        mock.patch.object(wprs, 'stop_detached_pid', autospec=True)
    )
    self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(args=['ssh'], returncode=0),
        )
    )
    rc = wprs.detach_all()
    self.assertEqual(rc, 0)
    self.assertEqual(
        mock_stop_detached.mock_calls,
        [
            mock.call(9001, expected_starttime=None, kill_on_timeout=True),
            mock.call(
                9002,
                label='fidofwd',
                expected_starttime=None,
                kill_on_timeout=True,
            ),
        ],
    )
    for path in (fido_sock, wprs_sock, ctrl_sock, session_path):
      self.assertFalse(os.path.exists(path))

  def test_session_record_v1_compat_and_info_fidofwd_display(self) -> None:
    # Existing v1 JSON without fidofwd_* fields loads cleanly with None values.
    v1_dict = {
        'version': 1,
        'destination': 'legacy-host',
        'destination_hash': 'aabbccdd11223344aabbccdd11223344',
        'supervisor': 'detached',
        'unit_name': None,
        'pid': 1234,
        'log_file': None,
        'socket_path': '/tmp/wprs_legacy.sock',
        'control_socket_path': '/tmp/wprsc-ctrl_legacy.sock',
        'wprsc_cmd': ['wprsc'],
        'wprsc_env': {},
        'ssh_tunnel_args': [],
        'started_at': '2026-12-08T00:00:00Z',
        'transport': 'ssh',
    }
    legacy_rec = wprs.SessionRecord.from_dict(v1_dict)
    self.assertIsNone(legacy_rec.fidofwd_socket_path)
    self.assertIsNone(legacy_rec.fidofwd_unit_name)
    self.assertIsNone(legacy_rec.fidofwd_pid)
    self.assertIsNone(legacy_rec.fidofwd_log_file)

    # Wrong types for optional fidofwd fields are rejected.
    for bad_field, bad_val in (
        ('fidofwd_socket_path', 123),
        ('fidofwd_unit_name', True),
        ('fidofwd_pid', True),
        ('fidofwd_pid', 'not-an-int'),
        ('fidofwd_log_file', ['x']),
    ):
      bad_dict = dict(v1_dict)
      bad_dict[bad_field] = bad_val
      with self.assertRaises(ValueError):
        wprs.SessionRecord.from_dict(bad_dict)

    # `wprs info` stays unchanged when fidofwd is disabled, and reports
    # concise fidofwd status + socket when configured.
    self.enter_context(
        mock.patch.object(
            wprs,
            '_probe_local_binary',
            autospec=True,
            return_value={
                'path': '/usr/bin/wprsc',
                'build_info': {
                    'version': '0.1.0',
                    'simd_tier': 'avx2',
                    'schema_hash': 'same1234',
                    'features': [],
                },
                'error': None,
            },
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_resolve_local_wprsd_binary_path',
            autospec=True,
            return_value=None,
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_check_ssh_control_master_silent',
            autospec=True,
            return_value=False,
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_probe_remote_doctor',
            autospec=True,
            return_value={'reachable': False, 'error': 'offline'},
        )
    )
    self.enter_context(
        mock.patch.object(wprs, 'is_pid_alive', autospec=True, return_value=True)
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'is_systemd_unit_active', autospec=True, return_value=True
        )
    )

    wprs.save_session_record(legacy_rec)
    snap_plain, _ = wprs.collect_info_snapshot(
        self.parse_args(['info', 'legacy-host'])
    )
    self.assertNotIn('fidofwd', snap_plain['local']['session'])
    self.assertNotIn('fidofwd.sock', snap_plain['local']['sockets'])
    human_plain = wprs.format_info_human(snap_plain)
    self.assertNotIn('fidofwd', human_plain)

    fido_sock = os.path.join(self.runtime_dir, 'fidofwd_fido1234.sock')
    fido_srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    fido_srv.bind(fido_sock)
    self.addCleanup(fido_srv.close)

    fido_rec = wprs.SessionRecord(
        version=1,
        destination='fido-host',
        destination_hash='fido1234567890abcdef1234567890ab',
        supervisor='systemd',
        unit_name='wprs-wprsc-fido12345678.service',
        pid=2222,
        log_file=None,
        socket_path=os.path.join(self.runtime_dir, 'wprs_fido1234.sock'),
        control_socket_path=os.path.join(
            self.runtime_dir, 'wprsc-ctrl_fido1234.sock'
        ),
        wprsc_cmd=['wprsc'],
        wprsc_env={},
        ssh_tunnel_args=[],
        started_at='2026-12-08T00:00:00Z',
        transport='ssh',
        fidofwd_socket_path=fido_sock,
        fidofwd_unit_name='wprs-fidofwd-fido12345678.service',
        fidofwd_pid=3333,
        fidofwd_log_file=None,
    )
    wprs.save_session_record(fido_rec)

    snap_fido, _ = wprs.collect_info_snapshot(
        self.parse_args(['info', 'fido-host'])
    )
    fido_summary = snap_fido['local']['session']['fidofwd']
    self.assertEqual(
        fido_summary,
        {
            'alive': True,
            'supervisor': 'systemd',
            'unit_name': 'wprs-fidofwd-fido12345678.service',
            'pid': 3333,
            'socket_path': fido_sock,
            'log_file': None,
        },
    )
    self.assertEqual(
        snap_fido['local']['sockets']['fidofwd.sock']['kind'], 'socket'
    )
    human_fido = wprs.format_info_human(snap_fido)
    self.assertIn(
        '  fidofwd:   active  supervisor=systemd'
        '  target=wprs-fidofwd-fido12345678.service',
        human_fido,
    )
    self.assertIn('fidofwd.sock', human_fido)

    # No-destination `wprs info` shows fidofwd suffix only for sessions with it.
    snap_all, _ = wprs.collect_info_snapshot(self.parse_args(['info']))
    human_all = wprs.format_info_human(snap_all)
    self.assertIn('- fido-host (ssh, active, fidofwd=active)', human_all)
    self.assertIn('- legacy-host (ssh, active)\n', human_all + '\n')

  def test_fidofwd_socket_path_respects_sun_path_max_and_config_quic_relay(
      self,
  ) -> None:
    long_dir = '/tmp/' + 'r' * 45
    self.enter_context(mock.patch.dict(os.environ, {'XDG_RUNTIME_DIR': long_dir}))
    sock = wprs._fidofwd_socket_path_for_hash('a' * 64)
    self.assertLessEqual(len(os.fsencode(sock)), wprs._UNIX_SUN_PATH_MAX)

    cfg_path = self._write_json(
        os.path.join(self.config_dir, 'wprs', 'wprs.json'),
        {'quic_allow_remote_relay': True},
    )
    self.assertEqual(
        wprs.load_launcher_config(cfg_path),
        {'quic_allow_remote_relay': True},
    )
    parsed = self.parse_args(['myhost', 'attach'])
    self.assertTrue(parsed.quic_allow_remote_relay)
    overridden = self.parse_args(
        ['--quic-allow-remote-relay=false', 'myhost', 'attach']
    )
    self.assertFalse(overridden.quic_allow_remote_relay)

  def test_attach_validates_fidofwd_binary_before_starting_ssh_tunnel(
      self,
  ) -> None:
    self.enter_context(
        mock.patch.object(
            wprs, '_resolve_binary_path', autospec=True, return_value=None
        )
    )
    mock_start_tunnel = self.enter_context(
        mock.patch.object(wprs, 'start_ssh_tunnel', autospec=True)
    )
    args = self.parse_args(['--fido-forwarding=true', 'myhost', 'attach'])
    with self.assertRaises(FileNotFoundError):
      wprs.attach(args)

    self.assertEqual(mock_start_tunnel.mock_calls, [])

  def test_fidofwd_restarts_on_arg_change_and_clears_stale_pid_on_failure(
      self,
  ) -> None:
    dest_hash = 'c' * 64
    fake_bin = self._make_fake_fidofwd_bin()
    fido_sock = wprs._fidofwd_socket_path_for_hash(dest_hash)
    wprs.save_session_record(
        wprs.SessionRecord(
            version=1,
            destination='myhost',
            destination_hash=dest_hash,
            supervisor='detached',
            unit_name=None,
            pid=os.getpid(),
            log_file='/tmp/w.log',
            socket_path='/tmp/w.sock',
            control_socket_path='/tmp/c.sock',
            wprsc_cmd=['wprsc'],
            wprsc_env={},
            ssh_tunnel_args=[],
            started_at='2026-12-08T00:00:00Z',
            transport='ssh',
            fidofwd_socket_path=fido_sock,
            fidofwd_pid=os.getpid(),
            fidofwd_cmd=[fake_bin, '--socket', fido_sock, '--prompt-delay-ms=10'],
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value=dest_hash,
        )
    )
    mock_stop = self.enter_context(
        mock.patch.object(wprs, 'stop_session_fidofwd', autospec=True)
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_start_helper',
            autospec=True,
            side_effect=RuntimeError('spawn boom'),
        )
    )
    args = self.parse_args([
        '--fido-forwarding=true',
        f'--fidofwd-path={fake_bin}',
        '--fidofwd-args=--prompt-delay-ms=200',
        'myhost',
        'attach',
    ])
    with self.assertRaisesRegex(RuntimeError, 'spawn boom'):
      wprs.maybe_start_fidofwd(args)

    self.assertEqual(len(mock_stop.mock_calls), 1)
    entry = wprs.find_session_by_hash(dest_hash)
    assert entry is not None
    self.assertIsNone(entry[1].fidofwd_pid)
    self.assertIsNone(entry[1].fidofwd_cmd)
    self.assertIsNone(entry[1].fidofwd_socket_path)

  def test_start_systemd_helper_stops_active_orphan_unit_first(self) -> None:
    unit = 'wprs-fidofwd-1234567890ab.service'
    self.enter_context(
        mock.patch.object(
            wprs, 'is_systemd_unit_active', autospec=True, return_value=True
        )
    )
    mock_stop = self.enter_context(
        mock.patch.object(wprs, 'stop_systemd_unit', autospec=True)
    )
    self.enter_context(
        mock.patch.object(wprs, '_reset_failed_systemd_unit', autospec=True)
    )
    self.enter_context(
        mock.patch.object(
            wprs, '_get_systemd_main_pid', autospec=True, return_value=4242
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(
                args=['systemd-run'], returncode=0
            ),
        )
    )
    started_unit, started_pid = wprs._start_systemd_helper(
        'myhost',
        unit,
        ['/usr/bin/fidofwd', '--socket', '/tmp/f.sock'],
        label='fidofwd',
        binary_path='/usr/bin/fidofwd',
        install_hint='hint',
    )
    self.assertEqual((started_unit, started_pid), (unit, 4242))
    self.assertEqual(
        mock_stop.mock_calls, [mock.call(unit, label='fidofwd')]
    )
    self.assertEqual(len(mock_run.mock_calls), 1)


class AudiofwdIntegrationTest(_WprsTestCase):

  def _make_fake_audiofwd_bin(self, name: str = 'audiofwd') -> str:
    bin_dir = self.enter_context(tempfile.TemporaryDirectory())
    path = os.path.join(bin_dir, name)
    with open(path, 'w', encoding='utf-8') as f:
      f.write('#!/bin/sh\nexit 0\n')

    os.chmod(path, 0o755)
    return path

  def _write_json(self, path: str, payload: object) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
      json.dump(payload, f)

    return path

  def test_audio_defaults_enabled_disable_flag_and_legacy_pulseaudio_removed(
      self,
  ) -> None:
    args = self.parse_args(['myhost', 'attach'])
    self.assertTrue(args.audio_forwarding)
    self.assertEqual(args.audiofwd_path, 'audiofwd')
    self.assertIsNone(args.audiofwd_remote_socket)
    self.assertEqual(args.audiofwd_args, [])

    # Legacy raw-PCM PulseAudio helpers, CLI flag, and config key are gone.
    self.assertFalse(hasattr(wprs, 'pulse_socket'))
    self.assertFalse(hasattr(wprs, '_remove_remote_pulse_socket'))
    with contextlib.redirect_stderr(io.StringIO()):
      with self.assertRaises(SystemExit) as cm:
        self.parse_args(['--pulseaudio-forwarding=true', 'myhost', 'attach'])

    self.assertEqual(cm.exception.code, 2)

    legacy_cfg = self._write_json(
        os.path.join(self.config_dir, 'legacy_pulse.json'),
        {'pulseaudio_forwarding': True},
    )
    with self.assertRaisesRegex(
        ValueError, re.escape("'pulseaudio_forwarding'")
    ):
      wprs.load_launcher_config(legacy_cfg, required=True)

    # `--audio-forwarding=false` disables both `-L` forward and audiofwd spawn.
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value='audoff123456',
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'remote_socket_dir',
            autospec=True,
            return_value='/run/user/1000',
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(args=['ssh'], returncode=0),
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, '_validate_required_helper_binaries', autospec=True
        )
    )
    mock_start_audio = self.enter_context(
        mock.patch.object(wprs, 'maybe_start_audiofwd', autospec=True)
    )
    args_off = self.parse_args(['--audio-forwarding=false', 'myhost', 'attach'])
    self.assertFalse(args_off.audio_forwarding)

    wprs.forward_sockets(args_off)
    wprs.cancel_socket_forwards(args_off)
    for call_item in mock_run.mock_calls:
      cmd = call_item.args[0]
      self.assertFalse(
          any('audiofwd' in tok for tok in cmd),
          f'Unexpected audiofwd in {cmd!r}',
      )

    self.enter_context(
        mock.patch.object(
            wprs, 'check_ssh_tunnel', autospec=True, return_value=True
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'prepare_remote_attach',
            autospec=True,
            return_value='/run/user/1000',
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'maybe_start_wprsc',
            autospec=True,
            return_value=wprs.Capabilities(xwayland=False),
        )
    )
    wprs.attach(args_off)
    self.assertEqual(mock_start_audio.mock_calls, [])

  def test_audio_config_keys_cli_precedence_and_validation(self) -> None:
    self._write_json(
        wprs.default_config_file_path(),
        {
            'audio_forwarding': False,
            'audiofwd_path': '/opt/bin/audiofwd',
            'audiofwd_remote_socket': '/run/custom/audiofwd.sock',
            'audiofwd_args': ['--bitrate-kbps=192', '--min-jitter-ms=60'],
        },
    )
    parsed = self.parse_args(['myhost', 'attach'])
    self.assertFalse(parsed.audio_forwarding)
    self.assertEqual(parsed.audiofwd_path, '/opt/bin/audiofwd')
    self.assertEqual(parsed.audiofwd_remote_socket, '/run/custom/audiofwd.sock')
    self.assertEqual(
        parsed.audiofwd_args, ['--bitrate-kbps=192', '--min-jitter-ms=60']
    )

    # Explicit CLI flags override wprs.json values.
    overridden = self.parse_args([
        '--audio-forwarding=true',
        '--audiofwd-path=/usr/bin/audiofwd',
        '--audiofwd-remote-socket=/tmp/override-audio.sock',
        '--audiofwd-args=',
        'myhost',
        'attach',
    ])
    self.assertTrue(overridden.audio_forwarding)
    self.assertEqual(overridden.audiofwd_path, '/usr/bin/audiofwd')
    self.assertEqual(
        overridden.audiofwd_remote_socket, '/tmp/override-audio.sock'
    )
    self.assertEqual(overridden.audiofwd_args, [])

    # Explicit JSON null for audiofwd_remote_socket and string audiofwd_args.
    explicit_cfg = self._write_json(
        os.path.join(self.config_dir, 'audio_null.json'),
        {
            'audio_forwarding': True,
            'audiofwd_remote_socket': None,
            'audiofwd_args': '--dtx=false --max-jitter-ms 180',
        },
    )
    parsed_explicit = self.parse_args([
        '--config-file',
        explicit_cfg,
        'myhost',
        'attach',
    ])
    self.assertTrue(parsed_explicit.audio_forwarding)
    self.assertIsNone(parsed_explicit.audiofwd_remote_socket)
    self.assertEqual(
        parsed_explicit.audiofwd_args,
        ['--dtx=false', '--max-jitter-ms', '180'],
    )

    # Invalid config values fail loudly with config path.
    bad_payloads: tuple[tuple[str, object], ...] = (
        ('audio_bool_str', {'audio_forwarding': 'true'}),
        ('audio_bool_int', {'audio_forwarding': 1}),
        ('audio_bool_null', {'audio_forwarding': None}),
        ('audio_path_int', {'audiofwd_path': 123}),
        ('audio_path_empty', {'audiofwd_path': '   '}),
        ('audio_path_nl', {'audiofwd_path': '/bin/audiofwd\n'}),
        ('audio_path_cr', {'audiofwd_path': '/bin/audiofwd\r'}),
        ('audio_path_nul', {'audiofwd_path': '/bin/audiofwd\0'}),
        ('audio_sock_int', {'audiofwd_remote_socket': 42}),
        ('audio_sock_empty', {'audiofwd_remote_socket': ''}),
        ('audio_sock_ws', {'audiofwd_remote_socket': '  \t '}),
        ('audio_sock_nl', {'audiofwd_remote_socket': '/run/audio\n.sock'}),
        ('audio_sock_cr', {'audiofwd_remote_socket': '/run/audio\r.sock'}),
        ('audio_sock_nul', {'audiofwd_remote_socket': '/run/audio\0.sock'}),
        ('audio_args_bad_list', {'audiofwd_args': ['--ok', 5]}),
        ('audio_args_bad_quote', {'audiofwd_args': "'unclosed"}),
    )
    for name, payload in bad_payloads:
      with self.subTest(config_case=name):
        cfg_path = self._write_json(
            os.path.join(self.config_dir, f'{name}.json'), payload
        )
        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
          with self.assertRaises(SystemExit) as cm:
            self.parse_args(['--config-file', cfg_path, 'myhost', 'attach'])

        self.assertEqual(cm.exception.code, 2)
        self.assertIn(cfg_path, err_buf.getvalue())

    # Invalid CLI values for --audiofwd-path and --audiofwd-remote-socket.
    bad_cli_cases: tuple[list[str], ...] = (
        ['--audiofwd-path=', 'myhost', 'attach'],
        ['--audiofwd-path=   ', 'myhost', 'attach'],
        ['--audiofwd-path=/bin/audio\n', 'myhost', 'attach'],
        ['--audiofwd-path=/bin/audio\r', 'myhost', 'attach'],
        ['--audiofwd-path=/bin/audio\0', 'myhost', 'attach'],
        ['--audiofwd-remote-socket=', 'myhost', 'attach'],
        ['--audiofwd-remote-socket=   ', 'myhost', 'attach'],
        ['--audiofwd-remote-socket=/run/audio\n.sock', 'myhost', 'attach'],
        ['--audiofwd-remote-socket=/run/audio\r.sock', 'myhost', 'attach'],
        ['--audiofwd-remote-socket=/run/audio\0.sock', 'myhost', 'attach'],
    )
    for argv in bad_cli_cases:
      with self.subTest(argv=argv):
        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
          with self.assertRaises(SystemExit) as cm_cli:
            self.parse_args(argv)

        self.assertEqual(cm_cli.exception.code, 2)

  def test_local_and_direct_destinations_silently_skip_audiofwd(self) -> None:
    local_sock = os.path.join(self.runtime_dir, 'wprs.sock')
    direct_unix_sock = os.path.join(self.runtime_dir, 'direct-wprs.sock')
    for sock_path in (local_sock, direct_unix_sock):
      with open(sock_path, 'w', encoding='utf-8') as f:
        f.write('')

    expected_caps = wprs.Capabilities(xwayland=False)
    mock_start_wprsc = self.enter_context(
        mock.patch.object(
            wprs, 'maybe_start_wprsc', autospec=True, return_value=expected_caps
        )
    )
    mock_resolve = self.enter_context(
        mock.patch.object(
            wprs, '_resolve_binary_path', autospec=True, return_value=None
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(subprocess, 'run', autospec=True)
    )
    mock_popen = self.enter_context(
        mock.patch.object(subprocess, 'Popen', autospec=True)
    )

    destinations = (
        'localhost',
        '127.0.0.1',
        '::1',
        f'unix://{direct_unix_sock}',
        'tcp://127.0.0.1:4444',
        'vsock://3:4444',
        f'quic://{"a" * 64}@127.0.0.1:4443',
    )
    for dest in destinations:
      with self.subTest(destination=dest):
        args = self.parse_args([dest, 'attach'])
        self.assertTrue(args.audio_forwarding)
        self.assertEqual(wprs.attach(args), expected_caps)
        # Direct call to maybe_start_audiofwd is also a clean no-op.
        wprs.maybe_start_audiofwd(args)

    self.assertEqual(len(mock_start_wprsc.mock_calls), len(destinations))
    self.assertEqual(mock_resolve.mock_calls, [])
    self.assertEqual(mock_run.mock_calls, [])
    self.assertEqual(mock_popen.mock_calls, [])

  def test_ssh_forward_cancel_retry_custom_remote_socket_and_stop_tunnel(
      self,
  ) -> None:
    dest_hash = 'a0d10abcd1234567890abcdef1234567'
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value=dest_hash,
        )
    )
    mock_remote_dir = self.enter_context(
        mock.patch.object(
            wprs,
            'remote_socket_dir',
            autospec=True,
            return_value='/run/user/1000',
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(args=['ssh'], returncode=0),
        )
    )

    # 1. Default dynamic `<remote_dir>/audiofwd.sock`.
    args_default = self.parse_args(['myhost', 'attach'])
    wprs_sock = wprs.get_wprs_socket_path(args_default)
    audio_sock = wprs.get_audiofwd_socket_path(args_default)
    self.assertEqual(
        audio_sock, os.path.join(self.runtime_dir, f'audiofwd_{dest_hash}.sock')
    )
    wprs.forward_sockets(args_default)
    wprs.cancel_socket_forwards(args_default)
    self.assertEqual(
        mock_run.mock_calls,
        [
            mock.call(
                wprs.ssh_common_args(persist=False)
                + [
                    '-O',
                    'forward',
                    '-L',
                    f'{wprs_sock}:/run/user/1000/wprs.sock',
                    '-L',
                    f'{audio_sock}:/run/user/1000/audiofwd.sock',
                    '--',
                    'myhost',
                ],
                env=os.environ,
                check=True,
                timeout=wprs._SSH_MUX_TIMEOUT_S,
            ),
            mock.call(
                wprs.ssh_common_args(persist=False)
                + [
                    '-O',
                    'cancel',
                    '-L',
                    f'{wprs_sock}:/run/user/1000/wprs.sock',
                    '-L',
                    f'{audio_sock}:/run/user/1000/audiofwd.sock',
                    '--',
                    'myhost',
                ],
                env=os.environ,
                timeout=wprs._SSH_MUX_TIMEOUT_S,
            ),
        ],
    )

    # 2. Custom `--audiofwd-remote-socket` with `forward_wprs_socket=False`
    # skips `remote_socket_dir()`.
    mock_run.reset_mock()
    mock_remote_dir.reset_mock()
    args_custom = self.parse_args([
        '--audiofwd-remote-socket=/run/custom/audiofwd.sock',
        'myhost',
        'attach',
    ])
    wprs.forward_sockets(args_custom, forward_wprs_socket=False)
    self.assertEqual(mock_remote_dir.mock_calls, [])
    self.assertEqual(
        mock_run.mock_calls,
        [
            mock.call(
                wprs.ssh_common_args(persist=False)
                + [
                    '-O',
                    'forward',
                    '-L',
                    f'{audio_sock}:/run/custom/audiofwd.sock',
                    '--',
                    'myhost',
                ],
                env=os.environ,
                check=True,
                timeout=wprs._SSH_MUX_TIMEOUT_S,
            )
        ],
    )

    # 3. `_forward_sockets_with_retry` preserves an existing audiofwd socket on
    # a healthy tunnel on first attempt and unlinks it after cancel on retry.
    with open(audio_sock, 'w', encoding='utf-8') as f:
      f.write('')

    self.enter_context(
        mock.patch.object(
            wprs, 'check_ssh_tunnel', autospec=True, return_value=True
        )
    )
    self.enter_context(mock.patch.object(time, 'sleep', autospec=True))
    events: list[str] = []

    def fake_forward(
        a: argparse.Namespace, *, forward_wprs_socket: bool = True
    ) -> None:
      del a
      events.append(
          f'forward:{forward_wprs_socket}:{os.path.exists(audio_sock)}'
      )
      if len(events) == 1:
        raise subprocess.CalledProcessError(255, ['ssh'])

    mock_cancel = self.enter_context(
        mock.patch.object(wprs, 'cancel_socket_forwards', autospec=True)
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'forward_sockets', autospec=True, side_effect=fake_forward
        )
    )
    wprs._forward_sockets_with_retry(args_custom, forward_wprs_socket=False)
    self.assertEqual(events, ['forward:False:True', 'forward:False:False'])
    self.assertEqual(
        mock_cancel.mock_calls,
        [mock.call(args_custom, forward_wprs_socket=False)],
    )

    # 4. `stop_ssh_tunnel` unlinks wprs and audiofwd sockets, preserving ctrl.
    ctrl_sock = wprs.get_wprs_control_socket_path(args_default)
    for sock_path in (wprs_sock, audio_sock, ctrl_sock):
      with open(sock_path, 'w', encoding='utf-8') as f:
        f.write('')

    wprs.stop_ssh_tunnel(self.parse_args(['myhost', 'detach']))
    self.assertFalse(os.path.exists(wprs_sock))
    self.assertFalse(os.path.exists(audio_sock))
    self.assertTrue(os.path.exists(ctrl_sock))

  def test_prepare_remote_attach_quic_posix_shells_without_pulse(self) -> None:
    client_id = 'ab' * 32
    server_id = 'cd' * 32
    bin_dir = self.enter_context(tempfile.TemporaryDirectory())
    hostname_path = os.path.join(bin_dir, 'hostname')
    with open(hostname_path, 'w', encoding='utf-8') as f:
      f.write(
          '#!/bin/sh\n'
          'if [ "$1" = -s ]; then printf "qhost\\n";'
          ' elif [ "$1" = -f ]; then printf "qhost.example.com\\n";'
          ' else exit 2; fi\n'
      )

    os.chmod(hostname_path, 0o755)
    self.enter_context(
        mock.patch.object(
            wprs, 'ssh_keepalive_args', autospec=True, return_value=()
        )
    )
    real_run = subprocess.run
    mock_run = self.enter_context(
        mock.patch.object(subprocess, 'run', autospec=True)
    )

    shells = [('/bin/sh', '/bin/sh')]
    for name in ('dash', 'bash'):
      resolved = shutil.which(name)
      if resolved is not None:
        shells.append((name, resolved))

    for shell_name, shell_path in shells:
      with self.subTest(shell=shell_name):
        wprs.clear_caches()
        remote_dir = self.enter_context(tempfile.TemporaryDirectory())
        ctrl_sock_path = os.path.join(remote_dir, 'wprsd-ctrl.sock')
        received_requests: list[dict[str, object]] = []

        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(ctrl_sock_path)
        srv.listen(4)
        self.addCleanup(srv.close)

        def serve_requests(server_sock: socket.socket) -> None:
          for _ in range(2):
            conn, _ = server_sock.accept()
            with conn:
              with conn.makefile('rw', encoding='utf-8') as f:
                req = json.loads(f.readline())
                received_requests.append(req)
                payload = json.dumps({
                    'endpoint_id': server_id,
                    'direct_addrs': ['0.0.0.0:4443'],
                    'relay_url': None,
                    'mdns': False,
                })
                f.write(
                    json.dumps({'status': 'Ok', 'payload': payload}) + '\n'
                )
                f.flush()

        server_thread = threading.Thread(
            target=serve_requests, args=(srv,), daemon=True
        )
        server_thread.start()

        shell_env = {
            'PATH': f'{bin_dir}:{os.environ["PATH"]}',
            'XDG_RUNTIME_DIR': remote_dir,
        }

        def fake_run(
            cmd: list[str], **_kwargs: object
        ) -> subprocess.CompletedProcess[str]:
          return real_run(
              [shell_path, '-c', cmd[-1]],
              env=shell_env,
              check=True,
              capture_output=True,
              text=True,
          )

        mock_run.side_effect = fake_run

        # Without hostname flag.
        args_plain = self.parse_args(['--quic', 'myhost', 'attach'])
        rdir1, payload1, err1 = wprs._prepare_remote_attach_with_quic_bootstrap(
            args_plain, client_id
        )
        self.assertEqual(rdir1, remote_dir)
        self.assertIsNone(err1)
        self.assertIsNotNone(payload1)
        assert payload1 is not None
        self.assertEqual(payload1['endpoint_id'], server_id)

        # With hostname -s flag.
        args_host = self.parse_args(
            ['--quic', '--title-prefix-hostname=true', 'myhost', 'attach']
        )
        rdir2, payload2, err2 = wprs._prepare_remote_attach_with_quic_bootstrap(
            args_host, client_id
        )
        self.assertEqual(rdir2, remote_dir)
        self.assertIsNone(err2)
        self.assertIsNotNone(payload2)
        self.assertEqual(
            wprs.get_title_prefix(args_host), ['--title-prefix=qhost: ']
        )

        server_thread.join(timeout=5.0)
        self.assertFalse(server_thread.is_alive())
        self.assertEqual(
            received_requests,
            [
                {'cmd': 'quic_bootstrap', 'client_id': client_id},
                {'cmd': 'quic_bootstrap', 'client_id': client_id},
            ],
        )

  def test_attach_quic_strict_forwards_audiofwd_and_supervises_after_wprsc(
      self,
  ) -> None:
    client_id = '11' * 32
    server_id = '22' * 32
    dest_hash = 'quicaudio1234567890abcdef'
    fake_audiofwd = self._make_fake_audiofwd_bin()
    ssh_cfg = wprs._ResolvedSshConfig(
        destination_hash=dest_hash,
        keepalive_args=(),
        hostname='10.20.30.40',
    )
    self.enter_context(
        mock.patch.object(
            wprs, '_resolve_ssh_config', autospec=True, return_value=ssh_cfg
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'check_ssh_tunnel', autospec=True, return_value=True
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_probe_local_wprsc_quic_id',
            autospec=True,
            return_value=(client_id, None),
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_prepare_remote_attach_with_quic_bootstrap',
            autospec=True,
            return_value=(
                '/run/user/1000',
                {
                    'endpoint_id': server_id,
                    'direct_addrs': ['0.0.0.0:4443'],
                    'relay_url': None,
                    'mdns': False,
                },
                None,
            ),
        )
    )
    mock_forward = self.enter_context(
        mock.patch.object(wprs, 'forward_sockets', autospec=True)
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'has_systemd_user', autospec=True, return_value=False
        )
    )
    fake_wprsc = mock.create_autospec(subprocess.Popen, instance=True)
    fake_wprsc.pid = 7101
    fake_audio_proc = mock.create_autospec(subprocess.Popen, instance=True)
    fake_audio_proc.pid = 7102
    mock_popen = self.enter_context(
        mock.patch.object(
            subprocess,
            'Popen',
            autospec=True,
            side_effect=[fake_wprsc, fake_audio_proc],
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'query_capabilities',
            autospec=True,
            return_value=wprs.Capabilities(xwayland=False),
        )
    )

    args = self.parse_args([
        '--quic',
        '--quic-fallback=false',
        f'--audiofwd-path={fake_audiofwd}',
        '--audiofwd-args=--bitrate-kbps 192 --dtx=false',
        'myhost',
        'attach',
    ])
    wprs.attach(args)

    self.assertEqual(
        mock_forward.mock_calls, [mock.call(args, forward_wprs_socket=False)]
    )
    self.assertEqual(len(mock_popen.mock_calls), 2)
    expected_audio_sock = os.path.join(
        self.runtime_dir, f'audiofwd_{dest_hash}.sock'
    )
    expected_av_sync_shm = os.path.join(
        self.runtime_dir, f'wprs-av-sync_{dest_hash}.shm'
    )
    self.assertEqual(
        mock_popen.mock_calls[1].args[0],
        [
            fake_audiofwd,
            '--socket',
            expected_audio_sock,
            f'--av-sync-shm={expected_av_sync_shm}',
            '--bitrate-kbps',
            '192',
            '--dtx=false',
        ],
    )

    session_entry = wprs.find_session_by_hash(dest_hash)
    assert session_entry is not None
    _, record = session_entry
    self.assertEqual(record.transport, 'quic')
    self.assertEqual(record.audiofwd_socket_path, expected_audio_sock)
    self.assertIsNone(record.audiofwd_unit_name)
    self.assertEqual(record.audiofwd_pid, 7102)
    self.assertEqual(
        record.audiofwd_log_file,
        os.path.join(
            self.state_dir, 'wprs', f'audiofwd_{dest_hash[:12]}.log'
        ),
    )
    assert record.audiofwd_log_file is not None
    self.assertEqual(
        stat.S_IMODE(os.stat(record.audiofwd_log_file).st_mode), 0o600
    )

  def test_audiofwd_systemd_supervision_env_reuse_and_detach_without_flag(
      self,
  ) -> None:
    dest_hash = 'fedcba0123456789fedcba0123456789'
    fake_audiofwd = self._make_fake_audiofwd_bin()
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value=dest_hash,
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'has_systemd_user', autospec=True, return_value=True
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'check_ssh_tunnel', autospec=True, return_value=True
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'prepare_remote_attach',
            autospec=True,
            return_value='/run/user/1000',
        )
    )
    self.enter_context(
        mock.patch.object(wprs, 'forward_sockets', autospec=True)
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'query_capabilities',
            autospec=True,
            return_value=wprs.Capabilities(xwayland=False),
        )
    )
    clean_env = {
        'WAYLAND_DISPLAY': 'wayland-1',
        'XDG_RUNTIME_DIR': self.runtime_dir,
        'XDG_CONFIG_HOME': self.config_dir,
        'PULSE_SERVER': 'unix:/run/user/1000/pulse/custom',
        'PIPEWIRE_REMOTE': 'pipewire-1',
        'PATH': '/usr/bin',
        'HOME': '/home/alice',
        'UNRELATED_SECRET': 'nope',
    }
    self.enter_context(mock.patch.dict(os.environ, clean_env, clear=True))

    wprsc_unit = wprs.systemd_unit_name(dest_hash)
    audio_unit = wprs.audiofwd_systemd_unit_name(dest_hash)
    self.assertEqual(audio_unit, 'wprs-audiofwd-fedcba012345.service')

    mock_unit_active = self.enter_context(
        mock.patch.object(
            wprs, 'is_systemd_unit_active', autospec=True, return_value=False
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            side_effect=[
                # wprsc: reset-failed, systemd-run, show MainPID
                subprocess.CompletedProcess(args=['systemctl'], returncode=0),
                subprocess.CompletedProcess(args=['systemd-run'], returncode=0),
                subprocess.CompletedProcess(
                    args=['systemctl'], returncode=0, stdout='6001\n'
                ),
                # audiofwd: reset-failed, systemd-run, show MainPID
                subprocess.CompletedProcess(args=['systemctl'], returncode=0),
                subprocess.CompletedProcess(args=['systemd-run'], returncode=0),
                subprocess.CompletedProcess(
                    args=['systemctl'], returncode=0, stdout='6002\n'
                ),
            ],
        )
    )

    args = self.parse_args([
        f'--audiofwd-path={fake_audiofwd}',
        '--audiofwd-args=--min-jitter-ms=60',
        'myhost',
        'attach',
    ])
    wprs.attach(args)

    audio_sock = wprs.get_audiofwd_socket_path(args)
    systemd_call_cmd = mock_run.mock_calls[4].args[0]
    self.assertEqual(
        systemd_call_cmd[0:4],
        [
            'systemd-run',
            '--user',
            f'--unit={audio_unit}',
            '--description=audiofwd session for myhost',
        ],
    )
    self.assertIn(
        '--setenv=PULSE_SERVER=unix:/run/user/1000/pulse/custom',
        systemd_call_cmd,
    )
    self.assertIn('--setenv=PIPEWIRE_REMOTE=pipewire-1', systemd_call_cmd)
    self.assertIn('--setenv=RUST_BACKTRACE=1', systemd_call_cmd)
    self.assertFalse(
        any('UNRELATED_SECRET' in tok for tok in systemd_call_cmd)
    )
    sep_idx = systemd_call_cmd.index('--')
    self.assertEqual(
        systemd_call_cmd[sep_idx + 1 :],
        [
            fake_audiofwd,
            '--socket',
            audio_sock,
            f'--av-sync-shm={wprs.get_av_sync_shm_path(args)}',
            '--min-jitter-ms=60',
        ],
    )

    session_entry = wprs.find_session_by_hash(dest_hash)
    assert session_entry is not None
    _, record = session_entry
    self.assertEqual(record.audiofwd_socket_path, audio_sock)
    self.assertEqual(record.audiofwd_unit_name, audio_unit)
    self.assertEqual(record.audiofwd_pid, 6002)
    self.assertIsNone(record.audiofwd_log_file)

    # Repeated attach reuses live wprsc and live audiofwd without spawning.
    mock_run.reset_mock()
    mock_run.side_effect = None
    mock_unit_active.return_value = True
    wprs.attach(args)
    self.assertEqual(mock_run.mock_calls, [])

    # Detaching WITH --audio-forwarding=false still stops BOTH wprsc and
    # audiofwd units and unlinks audiofwd_<hash>.sock.
    with open(audio_sock, 'w', encoding='utf-8') as f:
      f.write('')

    mock_stop_unit = self.enter_context(
        mock.patch.object(wprs, 'stop_systemd_unit', autospec=True)
    )
    mock_run.return_value = subprocess.CompletedProcess(
        args=['ssh'], returncode=0
    )
    detach_args = self.parse_args(
        ['--audio-forwarding=false', 'myhost', 'detach']
    )
    self.assertFalse(detach_args.audio_forwarding)
    wprs.detach(detach_args)

    self.assertEqual(
        mock_stop_unit.mock_calls,
        [mock.call(wprsc_unit), mock.call(audio_unit, label='audiofwd')],
    )
    self.assertFalse(os.path.exists(audio_sock))
    self.assertIsNone(wprs.find_session_by_hash(dest_hash))

    # No-session-file fallback in stop_wprsc stops orphaned audiofwd unit.
    mock_stop_unit.reset_mock()
    mock_unit_active.side_effect = lambda u: u == audio_unit
    wprs.stop_wprsc(detach_args)
    self.assertEqual(
        mock_stop_unit.mock_calls,
        [mock.call(audio_unit, label='audiofwd')],
    )

  def test_audiofwd_missing_binary_and_spawn_errors_are_actionable(
      self,
  ) -> None:
    dest_hash = 'cafebabe1234567890abcdef12345678'
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value=dest_hash,
        )
    )
    missing_bin = os.path.join(self.runtime_dir, 'no-such-audiofwd')
    args_missing = self.parse_args(
        [f'--audiofwd-path={missing_bin}', 'myhost', 'attach']
    )
    with self.assertRaisesRegex(
        FileNotFoundError,
        f'{re.escape(missing_bin)}.*{re.escape("audiofwd/")}'
        f'.*{re.escape("--audiofwd-path <PATH>")}'
        f'.*{re.escape("--audio-forwarding=false")}',
    ):
      wprs.maybe_start_audiofwd(args_missing)

    non_exec = os.path.join(self.runtime_dir, 'non-exec-audiofwd')
    with open(non_exec, 'w', encoding='utf-8') as f:
      f.write('not executable\n')

    os.chmod(non_exec, 0o644)
    args_non_exec = self.parse_args(
        [f'--audiofwd-path={non_exec}', 'myhost', 'attach']
    )
    with self.assertRaisesRegex(
        FileNotFoundError,
        f'{re.escape(non_exec)}.*{re.escape("audiofwd/")}'
        f'.*{re.escape("--audio-forwarding=false")}',
    ):
      wprs.maybe_start_audiofwd(args_non_exec)

    fake_audiofwd = self._make_fake_audiofwd_bin()
    self.enter_context(
        mock.patch.object(
            wprs, 'has_systemd_user', autospec=True, return_value=True
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, '_reset_failed_systemd_unit', autospec=True
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'is_systemd_unit_active', autospec=True, return_value=False
        )
    )
    self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            side_effect=subprocess.CalledProcessError(1, ['systemd-run']),
        )
    )
    args_sysd = self.parse_args(
        [f'--audiofwd-path={fake_audiofwd}', 'myhost', 'attach']
    )
    with self.assertRaisesRegex(
        RuntimeError,
        f'{re.escape("wprs-audiofwd-cafebabe1234.service")}'
        f'.*{re.escape("audiofwd/")}'
        f'.*{re.escape("--audiofwd-path <PATH>")}'
        f'.*{re.escape("--audio-forwarding=false")}',
    ):
      wprs.maybe_start_audiofwd(args_sysd)

  def test_audiofwd_detached_reuse_wprsc_restart_and_detach_all(self) -> None:
    dest_hash = '99887766554433221100ffeeddccbbaa'
    audio_sock = os.path.join(self.runtime_dir, f'audiofwd_{dest_hash}.sock')
    av_sync_shm = os.path.join(
        self.runtime_dir, f'wprs-av-sync_{dest_hash}.shm'
    )
    fido_sock = os.path.join(self.runtime_dir, f'fidofwd_{dest_hash}.sock')
    wprs_sock = os.path.join(self.runtime_dir, f'wprs_{dest_hash}.sock')
    ctrl_sock = os.path.join(self.runtime_dir, f'wprsc-ctrl_{dest_hash}.sock')
    for path in (audio_sock, av_sync_shm, fido_sock, wprs_sock, ctrl_sock):
      with open(path, 'w', encoding='utf-8') as f:
        f.write('')

    record = wprs.SessionRecord(
        version=1,
        destination='myhost',
        destination_hash=dest_hash,
        supervisor='detached',
        unit_name=None,
        pid=9101,
        log_file=os.path.join(self.state_dir, 'wprs', 'wprsc.log'),
        socket_path=wprs_sock,
        control_socket_path=ctrl_sock,
        wprsc_cmd=['wprsc'],
        wprsc_env={'WAYLAND_DEBUG': '0', 'RUST_BACKTRACE': '1'},
        ssh_tunnel_args=['-p', '2222'],
        started_at='2026-12-08T00:00:00Z',
        transport='ssh',
        audiofwd_socket_path=audio_sock,
        audiofwd_unit_name=None,
        audiofwd_pid=9102,
        audiofwd_log_file=os.path.join(self.state_dir, 'wprs', 'audiofwd.log'),
        audiofwd_cmd=[
            'audiofwd',
            '--socket',
            audio_sock,
            f'--av-sync-shm={av_sync_shm}',
        ],
        av_sync_shm_path=av_sync_shm,
        fidofwd_socket_path=fido_sock,
        fidofwd_unit_name=None,
        fidofwd_pid=9103,
        fidofwd_log_file=os.path.join(self.state_dir, 'wprs', 'fidofwd.log'),
    )
    session_path = wprs.save_session_record(record)
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value=dest_hash,
        )
    )
    self.enter_context(
        mock.patch.object(wprs, 'is_pid_alive', autospec=True, return_value=True)
    )
    mock_popen = self.enter_context(
        mock.patch.object(subprocess, 'Popen', autospec=True)
    )

    # Live detached audiofwd for the same socket is reused without spawning.
    args = self.parse_args(['myhost', 'attach'])
    wprs.maybe_start_audiofwd(args)
    self.assertEqual(mock_popen.mock_calls, [])

    # stop_wprsc stops wprsc, audiofwd, and fidofwd while preserving SSH sockets.
    mock_stop_detached = self.enter_context(
        mock.patch.object(wprs, 'stop_detached_pid', autospec=True)
    )
    wprs.stop_wprsc(args)
    self.assertEqual(
        mock_stop_detached.mock_calls,
        [
            mock.call(9101, expected_starttime=None, kill_on_timeout=True),
            mock.call(
                9102,
                label='audiofwd',
                kill_on_timeout=True,
                expected_starttime=None,
            ),
            mock.call(
                9103,
                label='fidofwd',
                kill_on_timeout=True,
                expected_starttime=None,
            ),
        ],
    )
    self.assertTrue(os.path.exists(audio_sock))
    self.assertTrue(os.path.exists(fido_sock))
    self.assertTrue(os.path.exists(wprs_sock))
    self.assertFalse(os.path.exists(ctrl_sock))

    # Re-save session and add an SSH session with an orphaned audiofwd socket
    # (audiofwd_socket_path=None) to verify detach_all cleans both up.
    session_path = wprs.save_session_record(record)
    orphan_hash = '11223344556677889900aabbccddeeff'
    orphan_audio_sock = os.path.join(
        self.runtime_dir, f'audiofwd_{orphan_hash}.sock'
    )
    orphan_wprs_sock = os.path.join(
        self.runtime_dir, f'wprs_{orphan_hash}.sock'
    )
    orphan_ctrl_sock = os.path.join(
        self.runtime_dir, f'wprsc-ctrl_{orphan_hash}.sock'
    )
    for path in (orphan_audio_sock, orphan_wprs_sock, orphan_ctrl_sock):
      with open(path, 'w', encoding='utf-8') as f:
        f.write('')

    orphan_session_path = wprs.save_session_record(
        wprs.SessionRecord(
            version=1,
            destination='orphan-host',
            destination_hash=orphan_hash,
            supervisor='detached',
            unit_name=None,
            pid=9201,
            log_file=None,
            socket_path=orphan_wprs_sock,
            control_socket_path=orphan_ctrl_sock,
            wprsc_cmd=['wprsc'],
            wprsc_env={},
            ssh_tunnel_args=[],
            started_at='2026-12-08T00:00:00Z',
            transport='ssh',
        )
    )

    mock_stop_detached.reset_mock()
    self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(args=['ssh'], returncode=0),
        )
    )
    self.assertEqual(wprs.detach_all(), 0)
    self.assertEqual(
        mock_stop_detached.mock_calls,
        [
            mock.call(9101, expected_starttime=None, kill_on_timeout=True),
            mock.call(
                9102,
                label='audiofwd',
                kill_on_timeout=True,
                expected_starttime=None,
            ),
            mock.call(
                9103,
                label='fidofwd',
                kill_on_timeout=True,
                expected_starttime=None,
            ),
            mock.call(9201, expected_starttime=None, kill_on_timeout=True),
        ],
    )
    for path in (
        audio_sock,
        av_sync_shm,
        fido_sock,
        wprs_sock,
        session_path,
        orphan_audio_sock,
        orphan_wprs_sock,
        orphan_ctrl_sock,
        orphan_session_path,
    ):
      self.assertFalse(os.path.exists(path))

  def test_session_record_v1_compat_and_info_audiofwd_display(self) -> None:
    # Existing v1 JSON without audiofwd_* fields loads cleanly with None values.
    v1_dict = {
        'version': 1,
        'destination': 'plain-host',
        'destination_hash': 'aabbccdd11223344aabbccdd11223344',
        'supervisor': 'detached',
        'unit_name': None,
        'pid': 1234,
        'log_file': None,
        'socket_path': '/tmp/wprs_plain.sock',
        'control_socket_path': '/tmp/wprsc-ctrl_plain.sock',
        'wprsc_cmd': ['wprsc'],
        'wprsc_env': {},
        'ssh_tunnel_args': [],
        'started_at': '2026-12-08T00:00:00Z',
        'transport': 'ssh',
    }
    plain_rec = wprs.SessionRecord.from_dict(v1_dict)
    self.assertIsNone(plain_rec.audiofwd_socket_path)
    self.assertIsNone(plain_rec.audiofwd_unit_name)
    self.assertIsNone(plain_rec.audiofwd_pid)
    self.assertIsNone(plain_rec.audiofwd_log_file)

    # Wrong types for optional audiofwd fields are rejected.
    for bad_field, bad_val in (
        ('audiofwd_socket_path', 123),
        ('audiofwd_unit_name', True),
        ('audiofwd_pid', True),
        ('audiofwd_pid', 'not-an-int'),
        ('audiofwd_log_file', ['x']),
    ):
      bad_dict = dict(v1_dict)
      bad_dict[bad_field] = bad_val
      with self.assertRaises(ValueError):
        wprs.SessionRecord.from_dict(bad_dict)

    self.enter_context(
        mock.patch.object(
            wprs,
            '_probe_local_binary',
            autospec=True,
            return_value={
                'path': '/usr/bin/wprsc',
                'build_info': {
                    'version': '0.1.0',
                    'simd_tier': 'avx2',
                    'schema_hash': 'same1234',
                    'features': [],
                },
                'error': None,
            },
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_resolve_local_wprsd_binary_path',
            autospec=True,
            return_value=None,
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_check_ssh_control_master_silent',
            autospec=True,
            return_value=False,
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_probe_remote_doctor',
            autospec=True,
            return_value={'reachable': False, 'error': 'offline'},
        )
    )
    self.enter_context(
        mock.patch.object(wprs, 'is_pid_alive', autospec=True, return_value=True)
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'is_systemd_unit_active', autospec=True, return_value=True
        )
    )

    # Output stays clean when audiofwd is absent.
    wprs.save_session_record(plain_rec)
    snap_plain, _ = wprs.collect_info_snapshot(
        self.parse_args(['info', 'plain-host'])
    )
    self.assertNotIn('audiofwd', snap_plain['local']['session'])
    self.assertNotIn('audiofwd.sock', snap_plain['local']['sockets'])
    human_plain = wprs.format_info_human(snap_plain)
    self.assertNotIn('audiofwd', human_plain)

    # Session with both audiofwd and fidofwd reports both concisely.
    audio_sock = os.path.join(self.runtime_dir, 'audiofwd_both1234.sock')
    audio_srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    audio_srv.bind(audio_sock)
    self.addCleanup(audio_srv.close)

    fido_sock = os.path.join(self.runtime_dir, 'fidofwd_both1234.sock')
    fido_srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    fido_srv.bind(fido_sock)
    self.addCleanup(fido_srv.close)

    both_rec = wprs.SessionRecord(
        version=1,
        destination='audio-host',
        destination_hash='a0d11234567890abcdef1234567890ab',
        supervisor='systemd',
        unit_name='wprs-wprsc-a0d112345678.service',
        pid=2222,
        log_file=None,
        socket_path=os.path.join(self.runtime_dir, 'wprs_both1234.sock'),
        control_socket_path=os.path.join(
            self.runtime_dir, 'wprsc-ctrl_both1234.sock'
        ),
        wprsc_cmd=['wprsc'],
        wprsc_env={},
        ssh_tunnel_args=[],
        started_at='2026-12-08T00:00:00Z',
        transport='ssh',
        audiofwd_socket_path=audio_sock,
        audiofwd_unit_name='wprs-audiofwd-a0d112345678.service',
        audiofwd_pid=3334,
        audiofwd_log_file=None,
        fidofwd_socket_path=fido_sock,
        fidofwd_unit_name='wprs-fidofwd-a0d112345678.service',
        fidofwd_pid=3335,
        fidofwd_log_file=None,
    )
    wprs.save_session_record(both_rec)

    snap_both, _ = wprs.collect_info_snapshot(
        self.parse_args(['info', 'audio-host'])
    )
    self.assertEqual(
        snap_both['local']['session']['audiofwd'],
        {
            'alive': True,
            'supervisor': 'systemd',
            'unit_name': 'wprs-audiofwd-a0d112345678.service',
            'pid': 3334,
            'socket_path': audio_sock,
            'log_file': None,
        },
    )
    self.assertEqual(
        snap_both['local']['sockets']['audiofwd.sock']['kind'], 'socket'
    )
    human_both = wprs.format_info_human(snap_both)
    self.assertIn(
        '  audiofwd:  active  supervisor=systemd'
        '  target=wprs-audiofwd-a0d112345678.service',
        human_both,
    )
    self.assertIn('audiofwd.sock', human_both)

    # Verify JSON output is valid and includes audiofwd.
    json_buf = io.StringIO()
    with contextlib.redirect_stdout(json_buf):
      self.assertEqual(
          wprs.show_info(self.parse_args(['info', 'audio-host', '--json'])), 0
      )

    parsed_json = json.loads(json_buf.getvalue())
    self.assertEqual(
        parsed_json['local']['session']['audiofwd']['unit_name'],
        'wprs-audiofwd-a0d112345678.service',
    )

    # No-destination `wprs info` shows audiofwd + fidofwd suffixes cleanly.
    snap_all, _ = wprs.collect_info_snapshot(self.parse_args(['info']))
    human_all = wprs.format_info_human(snap_all)
    self.assertIn(
        '- audio-host (ssh, active, audiofwd=active, fidofwd=active)', human_all
    )
    self.assertIn('- plain-host (ssh, active)\n', human_all + '\n')

  def test_ssh_tunnel_ipqos_af41_audio_toggle_and_user_override(self) -> None:
    self.enter_context(
        mock.patch.object(
            wprs, 'ssh_keepalive_args', autospec=True, return_value=()
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(args=['ssh'], returncode=0),
        )
    )
    wprs.start_ssh_tunnel(self.parse_args(['myhost', 'attach']))
    argv_on = mock_run.call_args.args[0]
    self.assertIn('IPQoS=af41', argv_on)

    wprs.start_ssh_tunnel(
        self.parse_args(['--audio-forwarding=false', 'myhost', 'attach'])
    )
    argv_off = mock_run.call_args.args[0]
    self.assertNotIn('IPQoS=af41', argv_off)

    wprs.start_ssh_tunnel(
        self.parse_args([
            '--additional-ssh-tunnel-args=-o IPQoS=ef',
            'myhost',
            'attach',
        ])
    )
    argv_override = mock_run.call_args.args[0]
    # OpenSSH uses first-match-wins, so user -o IPQoS=ef precedes IPQoS=af41.
    self.assertLess(
        argv_override.index('IPQoS=ef'), argv_override.index('IPQoS=af41')
    )

  def test_av_sync_shm_wiring_overrides_truncation_and_cleanup(self) -> None:
    dest_hash = 'deadbeef' * 8
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value=dest_hash,
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'query_capabilities', autospec=True, return_value=None
        )
    )
    self.enter_context(mock.patch.object(wprs, 'stop_wprsc', autospec=True))
    mock_start = self.enter_context(
        mock.patch.object(wprs, 'start_wprsc', autospec=True)
    )
    # Local, direct, and --audio-forwarding=false omit --av-sync-shm.
    for argv in (
        ['localhost', 'attach'],
        ['--allow-insecure-tcp=true', 'tcp://127.0.0.1:4443', 'attach'],
        ['--audio-forwarding=false', 'myhost', 'attach'],
    ):
      mock_start.reset_mock()
      wprs.maybe_start_wprsc(self.parse_args(argv))
      cmd = mock_start.call_args.args[1]
      self.assertFalse(any(tok.startswith('--av-sync-shm') for tok in cmd), argv)

    # User-supplied --av-sync-shm is not duplicated for wprsc or audiofwd.
    mock_start.reset_mock()
    args_custom = self.parse_args([
        '--wprsc-args=--av-sync-shm=/tmp/custom.shm',
        '--audiofwd-args=--av-sync-shm /tmp/custom.shm',
        'myhost',
        'attach',
    ])
    wprs.maybe_start_wprsc(args_custom)
    wprsc_cmd = mock_start.call_args.args[1]
    self.assertEqual(
        [tok for tok in wprsc_cmd if tok.startswith('--av-sync-shm')],
        ['--av-sync-shm=/tmp/custom.shm'],
    )
    audio_cmd = wprs._build_audiofwd_cmd(
        args_custom, '/tmp/a.sock', '/tmp/default.shm'
    )
    self.assertEqual(
        audio_cmd,
        ['audiofwd', '--socket', '/tmp/a.sock', '--av-sync-shm', '/tmp/custom.shm'],
    )

    # Deep runtime dir keeps both audiofwd socket and av-sync shm <= sun_path max.
    deep_dir = os.path.join(self.runtime_dir, 'a' * 70)
    os.makedirs(deep_dir, mode=0o700, exist_ok=True)
    with mock.patch.dict(os.environ, {'XDG_RUNTIME_DIR': deep_dir}):
      audio_path = wprs._audiofwd_socket_path_for_hash(dest_hash)
      shm_path = wprs._av_sync_shm_path_for_hash(dest_hash)
      self.assertLessEqual(len(os.fsencode(audio_path)), wprs._UNIX_SUN_PATH_MAX)
      self.assertLessEqual(len(os.fsencode(shm_path)), wprs._UNIX_SUN_PATH_MAX)
      self.assertTrue(shm_path.endswith('.shm'))

    # stop_ssh_tunnel unlinks av-sync shm when detaching without a record.
    shm = wprs._av_sync_shm_path_for_hash(dest_hash)
    with open(shm, 'w', encoding='utf-8') as f:
      f.write('')

    self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(args=['ssh'], returncode=0),
        )
    )
    wprs.stop_ssh_tunnel(self.parse_args(['myhost', 'detach']))
    self.assertFalse(os.path.exists(shm))

  def test_audiofwd_missing_binary_fails_before_tunnel_and_concurrent_lock(
      self,
  ) -> None:
    dest_hash = '1234abcd' * 4
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value=dest_hash,
        )
    )
    mock_tunnel = self.enter_context(
        mock.patch.object(wprs, 'start_ssh_tunnel', autospec=True)
    )
    mock_wprsc = self.enter_context(
        mock.patch.object(wprs, 'maybe_start_wprsc', autospec=True)
    )
    missing = os.path.join(self.runtime_dir, 'missing-audiofwd')
    with self.assertRaises(FileNotFoundError):
      wprs.attach(
          self.parse_args([f'--audiofwd-path={missing}', 'myhost', 'attach'])
      )

    self.assertEqual(mock_tunnel.mock_calls, [])
    self.assertEqual(mock_wprsc.mock_calls, [])

    # Concurrent maybe_start_audiofwd + maybe_start_fidofwd preserve both fields.
    fake_bin = self._make_fake_audiofwd_bin()
    wprs.save_session_record(
        wprs.SessionRecord(
            version=1,
            destination='myhost',
            destination_hash=dest_hash,
            supervisor='detached',
            unit_name=None,
            pid=5000,
            log_file=None,
            socket_path=os.path.join(self.runtime_dir, f'wprs_{dest_hash}.sock'),
            control_socket_path=os.path.join(
                self.runtime_dir, f'wprsc-ctrl_{dest_hash}.sock'
            ),
            wprsc_cmd=['wprsc'],
            wprsc_env={},
            ssh_tunnel_args=[],
            started_at='2026-12-18T00:00:00Z',
            transport='ssh',
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'has_systemd_user', autospec=True, return_value=False
        )
    )
    next_pid = 6100
    pid_lock = threading.Lock()

    def fake_start(
        *_a: object, label: str, **_kw: object
    ) -> tuple[str | None, int | None, str | None]:
      nonlocal next_pid
      time.sleep(0.05)
      with pid_lock:
        pid = next_pid
        next_pid += 1

      return None, pid, os.path.join(self.state_dir, f'{label}.log')

    self.enter_context(
        mock.patch.object(wprs, '_start_helper', autospec=True, side_effect=fake_start)
    )
    args = self.parse_args([
        f'--audiofwd-path={fake_bin}',
        '--fido-forwarding=true',
        f'--fidofwd-path={fake_bin}',
        'myhost',
        'attach',
    ])
    with futures.ThreadPoolExecutor(max_workers=2) as pool:
      f1 = pool.submit(wprs.maybe_start_audiofwd, args)
      f2 = pool.submit(wprs.maybe_start_fidofwd, args)
      f1.result()
      f2.result()

    entry = wprs.find_session_by_hash(dest_hash)
    assert entry is not None
    self.assertIsNotNone(entry[1].audiofwd_pid)
    self.assertIsNotNone(entry[1].fidofwd_pid)

  def test_mic_forwarding_defaults_config_precedence_and_validation(
      self,
  ) -> None:
    # Disabled by default.
    defaults = self.parse_args(['myhost', 'attach'])
    self.assertFalse(defaults.mic_forwarding)
    self.assertIsNone(defaults.mic_device)
    self.assertIsNone(defaults.mic_bitrate_kbps)

    # Config file settings apply when CLI flags are omitted, and CLI overrides.
    self._write_json(
        wprs.default_config_file_path(),
        {
            'mic_forwarding': True,
            'mic_device': 'alsa_input.usb-mic',
            'mic_bitrate_kbps': 48,
        },
    )
    from_cfg = self.parse_args(['myhost', 'attach'])
    self.assertTrue(from_cfg.mic_forwarding)
    self.assertEqual(from_cfg.mic_device, 'alsa_input.usb-mic')
    self.assertEqual(from_cfg.mic_bitrate_kbps, 48)

    overridden = self.parse_args([
        '--mic-forwarding=false',
        '--mic-device=@DEFAULT_SOURCE@',
        '--mic-bitrate-kbps=24',
        'myhost',
        'attach',
    ])
    self.assertFalse(overridden.mic_forwarding)
    self.assertEqual(overridden.mic_device, '@DEFAULT_SOURCE@')
    self.assertEqual(overridden.mic_bitrate_kbps, 24)

    # Explicit JSON nulls for optional mic_device and mic_bitrate_kbps.
    self._write_json(
        wprs.default_config_file_path(),
        {
            'mic_forwarding': False,
            'mic_device': None,
            'mic_bitrate_kbps': None,
        },
    )
    from_nulls = self.parse_args(['myhost', 'attach'])
    self.assertFalse(from_nulls.mic_forwarding)
    self.assertIsNone(from_nulls.mic_device)
    self.assertIsNone(from_nulls.mic_bitrate_kbps)

    # Reject invalid JSON config values loudly.
    bad_configs: list[tuple[str, dict[str, object]]] = [
        ('mic_bool_str', {'mic_forwarding': 'true'}),
        ('mic_bool_int', {'mic_forwarding': 1}),
        ('mic_bool_null', {'mic_forwarding': None}),
        (
            'mic_with_audio_false',
            {'audio_forwarding': False, 'mic_forwarding': True},
        ),
        ('mic_dev_int', {'mic_device': 42}),
        ('mic_dev_empty', {'mic_device': ''}),
        ('mic_dev_space', {'mic_device': 'bad device'}),
        ('mic_dev_tab', {'mic_device': 'bad\tdevice'}),
        ('mic_dev_nl', {'mic_device': 'bad\ndevice'}),
        ('mic_dev_nul', {'mic_device': 'bad\0device'}),
        ('mic_dev_too_long', {'mic_device': 'a' * 257}),
        ('mic_bitrate_bool', {'mic_bitrate_kbps': True}),
        ('mic_bitrate_str', {'mic_bitrate_kbps': '30'}),
        ('mic_bitrate_low', {'mic_bitrate_kbps': 15}),
        ('mic_bitrate_high', {'mic_bitrate_kbps': 511}),
    ]
    for label, payload in bad_configs:
      cfg_path = self._write_json(
          os.path.join(self.config_dir, f'bad_{label}.json'), payload
      )
      with self.subTest(case=label):
        with self.assertRaises(ValueError):
          wprs.load_launcher_config(cfg_path, required=True)

    # Reject invalid CLI values and cross-flag combinations.
    self._write_json(wprs.default_config_file_path(), {})
    bad_cli_invocations = [
        [
            '--audio-forwarding=false',
            '--mic-forwarding=true',
            'myhost',
            'attach',
        ],
        ['--mic-device=', 'myhost', 'attach'],
        ['--mic-device=bad device', 'myhost', 'attach'],
        ['--mic-device=bad\tdevice', 'myhost', 'attach'],
        ['--mic-device=bad\ndevice', 'myhost', 'attach'],
        ['--mic-device=bad\0device', 'myhost', 'attach'],
        ['--mic-bitrate-kbps=15', 'myhost', 'attach'],
        ['--mic-bitrate-kbps=511', 'myhost', 'attach'],
        ['--mic-bitrate-kbps=abc', 'myhost', 'attach'],
    ]
    for argv in bad_cli_invocations:
      with self.subTest(argv=argv):
        with contextlib.redirect_stderr(io.StringIO()):
          with self.assertRaises(SystemExit) as cm:
            self.parse_args(argv)

        self.assertEqual(cm.exception.code, 2)

    # Config mic_forwarding=true combined with CLI --audio-forwarding=false fails.
    self._write_json(wprs.default_config_file_path(), {'mic_forwarding': True})
    with contextlib.redirect_stderr(io.StringIO()):
      with self.assertRaises(SystemExit) as cm:
        self.parse_args(['--audio-forwarding=false', 'myhost', 'attach'])

    self.assertEqual(cm.exception.code, 2)

  def test_mic_forwarding_cli_spawn_toggle_restart_skip_local_and_info(
      self,
  ) -> None:
    dest_hash = '1234abcd5678ef901234abcd5678ef90'
    fake_audiofwd = self._make_fake_audiofwd_bin()
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value=dest_hash,
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'has_systemd_user', autospec=True, return_value=False
        )
    )

    proc1 = mock.create_autospec(subprocess.Popen, instance=True)
    proc1.pid = 8102
    proc2 = mock.create_autospec(subprocess.Popen, instance=True)
    proc2.pid = 8103
    proc3 = mock.create_autospec(subprocess.Popen, instance=True)
    proc3.pid = 8104

    mock_popen = self.enter_context(
        mock.patch.object(subprocess, 'Popen', autospec=True)
    )
    for dest in ('localhost', 'unix:///tmp/wprs.sock', 'tcp://127.0.0.1:4444'):
      local_args = self.parse_args([
          '--mic-forwarding=true',
          '--mic-device=alsa_input.usb',
          '--mic-bitrate-kbps=32',
          dest,
          'attach',
      ])
      wprs.maybe_start_audiofwd(local_args)

    self.assertEqual(mock_popen.mock_calls, [])

    audio_sock = wprs._audiofwd_socket_path_for_hash(dest_hash)
    av_sync_shm = wprs._av_sync_shm_path_for_hash(dest_hash)
    record = wprs.SessionRecord(
        version=1,
        destination='mic-host',
        destination_hash=dest_hash,
        supervisor='detached',
        unit_name=None,
        pid=8101,
        log_file=None,
        socket_path=os.path.join(self.runtime_dir, f'wprs_{dest_hash}.sock'),
        control_socket_path=os.path.join(
            self.runtime_dir, f'wprsc-ctrl_{dest_hash}.sock'
        ),
        wprsc_cmd=['wprsc'],
        wprsc_env={},
        ssh_tunnel_args=[],
        started_at='2026-12-08T00:00:00Z',
        transport='ssh',
    )
    wprs.save_session_record(record)

    mock_popen.side_effect = [proc1, proc2, proc3]
    self.enter_context(
        mock.patch.object(wprs, 'is_pid_alive', autospec=True, return_value=True)
    )
    self.enter_context(
        mock.patch.object(
            wprs, '_read_proc_starttime', autospec=True, return_value=None
        )
    )
    mock_stop_detached = self.enter_context(
        mock.patch.object(wprs, 'stop_detached_pid', autospec=True)
    )

    # 1. Start with --mic-forwarding=true + device + bitrate -> passes all flags.
    args_mic_on = self.parse_args([
        f'--audiofwd-path={fake_audiofwd}',
        '--mic-forwarding=true',
        '--mic-device=alsa_input.usb',
        '--mic-bitrate-kbps=40',
        '--audiofwd-args=--min-jitter-ms=60',
        'mic-host',
        'attach',
    ])
    wprs.maybe_start_audiofwd(args_mic_on)
    self.assertEqual(
        mock_popen.mock_calls[0].args[0],
        [
            fake_audiofwd,
            '--socket',
            audio_sock,
            f'--av-sync-shm={av_sync_shm}',
            '--mic',
            '--mic-device=alsa_input.usb',
            '--mic-bitrate-kbps=40',
            '--min-jitter-ms=60',
        ],
    )
    entry1 = wprs.find_session_by_hash(dest_hash)
    assert entry1 is not None
    self.assertIs(entry1[1].audiofwd_mic_forwarding, True)

    # Re-attaching with identical flags reuses live audiofwd.
    wprs.maybe_start_audiofwd(args_mic_on)
    self.assertEqual(len(mock_popen.mock_calls), 1)

    self.enter_context(
        mock.patch.object(
            wprs,
            '_probe_local_binary',
            autospec=True,
            return_value={
                'path': '/usr/bin/wprsc',
                'build_info': {
                    'version': '0.1.0',
                    'simd_tier': 'avx2',
                    'schema_hash': 'same1234',
                    'features': [],
                },
                'error': None,
            },
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_resolve_local_wprsd_binary_path',
            autospec=True,
            return_value=None,
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_check_ssh_control_master_silent',
            autospec=True,
            return_value=False,
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_probe_remote_doctor',
            autospec=True,
            return_value={'reachable': False, 'error': 'offline'},
        )
    )
    snap_on, _ = wprs.collect_info_snapshot(
        self.parse_args(['info', 'mic-host'])
    )
    self.assertIs(snap_on['local']['session']['audiofwd']['mic_forwarding'], True)
    human_on = wprs.format_info_human(snap_on)
    self.assertIn(
        '  audiofwd:  active  supervisor=detached  target=pid=8102  mic=enabled',
        human_on,
    )
    snap_all_on, _ = wprs.collect_info_snapshot(self.parse_args(['info']))
    self.assertIn(
        '- mic-host (ssh, active, audiofwd=active+mic)',
        wprs.format_info_human(snap_all_on),
    )

    # 2. Changing --mic-device or --mic-bitrate-kbps restarts live audiofwd.
    args_mic_retuned = self.parse_args([
        f'--audiofwd-path={fake_audiofwd}',
        '--mic-forwarding=true',
        '--mic-device=alsa_input.headset',
        '--mic-bitrate-kbps=64',
        '--audiofwd-args=--min-jitter-ms=60',
        'mic-host',
        'attach',
    ])
    wprs.maybe_start_audiofwd(args_mic_retuned)
    self.assertEqual(
        mock_stop_detached.mock_calls,
        [
            mock.call(
                8102,
                label='audiofwd',
                kill_on_timeout=True,
                expected_starttime=None,
            )
        ],
    )
    self.assertEqual(
        mock_popen.mock_calls[1].args[0],
        [
            fake_audiofwd,
            '--socket',
            audio_sock,
            f'--av-sync-shm={av_sync_shm}',
            '--mic',
            '--mic-device=alsa_input.headset',
            '--mic-bitrate-kbps=64',
            '--min-jitter-ms=60',
        ],
    )

    # 3. Toggling to --mic-forwarding=false stops old audiofwd and drops --mic.
    mock_stop_detached.reset_mock()
    args_mic_off = self.parse_args([
        f'--audiofwd-path={fake_audiofwd}',
        '--mic-forwarding=false',
        '--mic-device=alsa_input.usb',
        '--mic-bitrate-kbps=40',
        'mic-host',
        'attach',
    ])
    wprs.maybe_start_audiofwd(args_mic_off)
    self.assertEqual(
        mock_stop_detached.mock_calls,
        [
            mock.call(
                8103,
                label='audiofwd',
                kill_on_timeout=True,
                expected_starttime=None,
            )
        ],
    )
    self.assertEqual(
        mock_popen.mock_calls[2].args[0],
        [fake_audiofwd, '--socket', audio_sock, f'--av-sync-shm={av_sync_shm}'],
    )
    entry2 = wprs.find_session_by_hash(dest_hash)
    assert entry2 is not None
    self.assertIs(entry2[1].audiofwd_mic_forwarding, False)

    snap_off, _ = wprs.collect_info_snapshot(
        self.parse_args(['info', 'mic-host'])
    )
    self.assertIs(
        snap_off['local']['session']['audiofwd']['mic_forwarding'], False
    )
    self.assertIn(
        '  audiofwd:  active  supervisor=detached  target=pid=8104'
        '  mic=disabled',
        wprs.format_info_human(snap_off),
    )
    snap_all_off, _ = wprs.collect_info_snapshot(self.parse_args(['info']))
    self.assertIn(
        '- mic-host (ssh, active, audiofwd=active)',
        wprs.format_info_human(snap_all_off),
    )

    # SessionRecord.from_dict rejects non-bool audiofwd_mic_forwarding.
    bad_dict = dataclasses.asdict(entry2[1])
    bad_dict['audiofwd_mic_forwarding'] = 'yes'
    with self.assertRaises(ValueError):
      wprs.SessionRecord.from_dict(bad_dict)


class ShellfwdIntegrationTest(_WprsTestCase):

  def _make_fake_shellfwd_bin(self, name: str = 'shellfwd') -> str:
    bin_dir = self.enter_context(tempfile.TemporaryDirectory())
    path = os.path.join(bin_dir, name)
    with open(path, 'w', encoding='utf-8') as f:
      f.write('#!/bin/sh\nexit 0\n')

    os.chmod(path, 0o755)
    return path

  def _write_json(self, path: str, payload: object) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
      json.dump(payload, f)

    return path

  def test_shell_defaults_disabled_and_no_forwards_or_spawns(self) -> None:
    args = self.parse_args(['myhost', 'attach'])
    self.assertFalse(args.shell_forwarding)
    self.assertFalse(args.shell_tray)
    self.assertTrue(args.shell_theme)
    self.assertEqual(args.shellfwd_path, 'shellfwd')
    self.assertIsNone(args.shellfwd_remote_socket)
    self.assertEqual(args.shellfwd_args, [])

    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value='shhash123456',
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'remote_socket_dir',
            autospec=True,
            return_value='/run/user/1000',
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(args=['ssh'], returncode=0),
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, '_validate_required_helper_binaries', autospec=True
        )
    )
    mock_start_shell = self.enter_context(
        mock.patch.object(wprs, 'maybe_start_shellfwd', autospec=True)
    )
    self.enter_context(
        mock.patch.object(wprs, 'maybe_start_audiofwd', autospec=True)
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'check_ssh_tunnel', autospec=True, return_value=True
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'prepare_remote_attach',
            autospec=True,
            return_value='/run/user/1000',
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'maybe_start_wprsc',
            autospec=True,
            return_value=wprs.Capabilities(xwayland=False),
        )
    )

    wprs.attach(args)
    self.assertEqual(mock_start_shell.mock_calls, [])
    for call_item in mock_run.mock_calls:
      cmd = call_item.args[0]
      self.assertFalse(
          any('shellfwd' in tok for tok in cmd),
          f'Unexpected shellfwd in {cmd!r}',
      )

  def test_shell_config_cli_precedence_and_validation(self) -> None:
    self._write_json(
        wprs.default_config_file_path(),
        {
            'shell_forwarding': True,
            'shell_tray': True,
            'shell_theme': False,
            'shellfwd_path': '/opt/bin/shellfwd',
            'shellfwd_remote_socket': '/run/custom/shellfwd.sock',
            'shellfwd_args': ['--prefix=[dev] ', '--log-level=debug'],
        },
    )
    parsed = self.parse_args(['myhost', 'attach'])
    self.assertTrue(parsed.shell_forwarding)
    self.assertTrue(parsed.shell_tray)
    self.assertFalse(parsed.shell_theme)
    self.assertEqual(parsed.shellfwd_path, '/opt/bin/shellfwd')
    self.assertEqual(
        parsed.shellfwd_remote_socket, '/run/custom/shellfwd.sock'
    )
    self.assertEqual(
        parsed.shellfwd_args, ['--prefix=[dev] ', '--log-level=debug']
    )

    overridden = self.parse_args([
        '--shell-forwarding=false',
        '--shell-tray=false',
        '--shell-theme=true',
        '--shellfwd-path=/usr/bin/shellfwd',
        '--shellfwd-remote-socket=/tmp/override-shell.sock',
        '--shellfwd-args=',
        'myhost',
        'attach',
    ])
    self.assertFalse(overridden.shell_forwarding)
    self.assertFalse(overridden.shell_tray)
    self.assertTrue(overridden.shell_theme)
    self.assertEqual(overridden.shellfwd_path, '/usr/bin/shellfwd')
    self.assertEqual(
        overridden.shellfwd_remote_socket, '/tmp/override-shell.sock'
    )
    self.assertEqual(overridden.shellfwd_args, [])

    bad_payloads: tuple[tuple[str, object], ...] = (
        ('shell_bool_str', {'shell_forwarding': 'true'}),
        ('shell_bool_int', {'shell_forwarding': 1}),
        ('shell_bool_null', {'shell_forwarding': None}),
        ('shell_tray_str', {'shell_tray': 'true'}),
        ('shell_tray_int', {'shell_tray': 1}),
        ('shell_tray_null', {'shell_tray': None}),
        ('shell_theme_str', {'shell_theme': 'true'}),
        ('shell_theme_int', {'shell_theme': 1}),
        ('shell_theme_null', {'shell_theme': None}),
        (
            'shell_tray_with_shell_false',
            {'shell_forwarding': False, 'shell_tray': True},
        ),
        ('shell_path_empty', {'shellfwd_path': '   '}),
        ('shell_path_nl', {'shellfwd_path': '/bin/shellfwd\n'}),
        ('shell_sock_empty', {'shellfwd_remote_socket': ''}),
        ('shell_sock_nul', {'shellfwd_remote_socket': '/run/shell\0.sock'}),
        ('shell_args_bad', {'shellfwd_args': [123]}),
        ('shell_args_quote', {'shellfwd_args': "'unclosed"}),
    )
    for name, payload in bad_payloads:
      with self.subTest(case=name):
        cfg_path = self._write_json(
            os.path.join(self.config_dir, f'{name}.json'), payload
        )
        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
          with self.assertRaises(SystemExit) as cm:
            self.parse_args(['--config-file', cfg_path, 'myhost', 'attach'])

        self.assertEqual(cm.exception.code, 2)
        self.assertIn(cfg_path, err_buf.getvalue())

    os.remove(wprs.default_config_file_path())
    bad_cli_cases: tuple[list[str], ...] = (
        ['--shell-tray=true', 'myhost', 'attach'],
        [
            '--shell-forwarding=false',
            '--shell-tray=true',
            'myhost',
            'attach',
        ],
        ['--shellfwd-path=', 'myhost', 'attach'],
        ['--shellfwd-path=/bin/shellfwd\n', 'myhost', 'attach'],
        ['--shellfwd-remote-socket=', 'myhost', 'attach'],
        ['--shellfwd-remote-socket=/run/shell\0.sock', 'myhost', 'attach'],
    )
    for argv in bad_cli_cases:
      with self.subTest(argv=argv):
        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
          with self.assertRaises(SystemExit) as cm_cli:
            self.parse_args(argv)

        self.assertEqual(cm_cli.exception.code, 2)

    # Config shell_tray=true combined with CLI --shell-forwarding=false fails.
    self._write_json(
        wprs.default_config_file_path(),
        {'shell_forwarding': True, 'shell_tray': True},
    )
    err_buf = io.StringIO()
    with contextlib.redirect_stderr(err_buf):
      with self.assertRaises(SystemExit) as cm_combo:
        self.parse_args(['--shell-forwarding=false', 'myhost', 'attach'])

    self.assertEqual(cm_combo.exception.code, 2)
    self.assertIn('--shell-tray', err_buf.getvalue())

    # Config shell_tray=true alone fails when shell_forwarding stays default False,
    # but succeeds when CLI explicitly enables --shell-forwarding=true.
    self._write_json(wprs.default_config_file_path(), {'shell_tray': True})
    err_buf = io.StringIO()
    with contextlib.redirect_stderr(err_buf):
      with self.assertRaises(SystemExit) as cm_alone:
        self.parse_args(['myhost', 'attach'])

    self.assertEqual(cm_alone.exception.code, 2)
    enabled_cli = self.parse_args(
        ['--shell-forwarding=true', 'myhost', 'attach']
    )
    self.assertTrue(enabled_cli.shell_forwarding)
    self.assertTrue(enabled_cli.shell_tray)

    for theme_val in (True, False):
      self._write_json(
          wprs.default_config_file_path(),
          {'shell_forwarding': False, 'shell_theme': theme_val},
      )
      ok_theme = self.parse_args(['myhost', 'attach'])
      self.assertFalse(ok_theme.shell_forwarding)
      self.assertIs(ok_theme.shell_theme, theme_val)

    os.remove(wprs.default_config_file_path())
    cli_theme_only = self.parse_args(
        ['--shell-forwarding=false', '--shell-theme=false', 'myhost', 'attach']
    )
    self.assertFalse(cli_theme_only.shell_forwarding)
    self.assertFalse(cli_theme_only.shell_theme)

  def test_shell_forwarding_rejected_for_local_and_direct_destinations(
      self,
  ) -> None:
    mock_run = self.enter_context(
        mock.patch.object(subprocess, 'run', autospec=True)
    )
    mock_popen = self.enter_context(
        mock.patch.object(subprocess, 'Popen', autospec=True)
    )

    for local_dest in ('localhost', '127.0.0.1', '::1'):
      args = self.parse_args(['--shell-forwarding=true', local_dest, 'attach'])
      with self.assertRaisesRegex(
          RuntimeError,
          re.escape(
              '--shell-forwarding is not supported for local destination'
          ),
      ):
        wprs.attach(args)

    for direct_dest in (
        f'unix://{os.path.join(self.runtime_dir, "missing-direct.sock")}',
        'tcp://127.0.0.1:4444',
        'vsock://3:4444',
        f'quic://{"a" * 64}@127.0.0.1:4443',
    ):
      args = self.parse_args([
          '--shell-forwarding=true',
          '--shellfwd-remote-socket=/run/user/1000/shellfwd.sock',
          direct_dest,
          'attach',
      ])
      with self.assertRaisesRegex(
          RuntimeError,
          re.escape(
              'direct non-SSH transports do not have an SSH tunnel to forward'
              ' /run/user/1000/shellfwd.sock'
          ),
      ):
        wprs.attach(args)

    self.assertEqual(mock_run.mock_calls, [])
    self.assertEqual(mock_popen.mock_calls, [])

  def test_ssh_and_quic_forwarding_retry_and_socket_cleanup(self) -> None:
    dest_hash = '54e11abcd1234567890abcdef1234567'
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value=dest_hash,
        )
    )
    mock_remote_dir = self.enter_context(
        mock.patch.object(
            wprs,
            'remote_socket_dir',
            autospec=True,
            return_value='/run/user/1000',
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(args=['ssh'], returncode=0),
        )
    )

    args = self.parse_args([
        '--audio-forwarding=false',
        '--shell-forwarding=true',
        'myhost',
        'attach',
    ])
    wprs_sock = wprs.get_wprs_socket_path(args)
    shell_sock = wprs.get_shellfwd_socket_path(args)
    self.assertEqual(
        shell_sock, os.path.join(self.runtime_dir, f'shellfwd_{dest_hash}.sock')
    )

    wprs.forward_sockets(args)
    wprs.cancel_socket_forwards(args)
    self.assertEqual(
        mock_run.mock_calls,
        [
            mock.call(
                wprs.ssh_common_args(persist=False)
                + [
                    '-O',
                    'forward',
                    '-L',
                    f'{wprs_sock}:/run/user/1000/wprs.sock',
                    '-L',
                    f'{shell_sock}:/run/user/1000/shellfwd.sock',
                    '--',
                    'myhost',
                ],
                env=os.environ,
                check=True,
                timeout=wprs._SSH_MUX_TIMEOUT_S,
            ),
            mock.call(
                wprs.ssh_common_args(persist=False)
                + [
                    '-O',
                    'cancel',
                    '-L',
                    f'{wprs_sock}:/run/user/1000/wprs.sock',
                    '-L',
                    f'{shell_sock}:/run/user/1000/shellfwd.sock',
                    '--',
                    'myhost',
                ],
                env=os.environ,
                timeout=wprs._SSH_MUX_TIMEOUT_S,
            ),
        ],
    )

    # Explicit --shellfwd-remote-socket with forward_wprs_socket=False avoids
    # remote_socket_dir() probe.
    mock_run.reset_mock()
    mock_remote_dir.reset_mock()
    args_explicit = self.parse_args([
        '--audio-forwarding=false',
        '--shell-forwarding=true',
        '--shellfwd-remote-socket=/run/custom/shellfwd.sock',
        'myhost',
        'attach',
    ])
    wprs.forward_sockets(args_explicit, forward_wprs_socket=False)
    self.assertEqual(mock_remote_dir.mock_calls, [])
    self.assertEqual(
        mock_run.mock_calls,
        [
            mock.call(
                wprs.ssh_common_args(persist=False)
                + [
                    '-O',
                    'forward',
                    '-L',
                    f'{shell_sock}:/run/custom/shellfwd.sock',
                    '--',
                    'myhost',
                ],
                env=os.environ,
                check=True,
                timeout=wprs._SSH_MUX_TIMEOUT_S,
            )
        ],
    )

    # QUIC with --quic-fallback=false still forwards shellfwd over SSH -L.
    self.enter_context(
        mock.patch.object(
            wprs,
            '_probe_local_wprsc_quic_id',
            autospec=True,
            return_value=('b' * 64, None),
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'check_ssh_tunnel', autospec=True, return_value=True
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_prepare_remote_attach_with_quic_bootstrap',
            autospec=True,
            return_value=(
                '/run/user/1000',
                {'endpoint_id': 'c' * 64, 'direct_addrs': ['10.0.0.1:4443']},
                None,
            ),
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_resolve_ssh_config',
            autospec=True,
            return_value=wprs._ResolvedSshConfig(
                destination_hash=dest_hash,
                keepalive_args=(),
                hostname='10.0.0.1',
            ),
        )
    )
    mock_fwd_retry = self.enter_context(
        mock.patch.object(wprs, '_forward_sockets_with_retry', autospec=True)
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'maybe_start_wprsc',
            autospec=True,
            return_value=wprs.Capabilities(xwayland=False),
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, '_validate_required_helper_binaries', autospec=True
        )
    )
    mock_start_shell = self.enter_context(
        mock.patch.object(wprs, 'maybe_start_shellfwd', autospec=True)
    )
    quic_args = self.parse_args([
        '--transport=quic',
        '--quic-fallback=false',
        '--audio-forwarding=false',
        '--shell-forwarding=true',
        'myhost',
        'attach',
    ])
    wprs.attach(quic_args)
    self.assertEqual(
        mock_fwd_retry.mock_calls,
        [mock.call(quic_args, forward_wprs_socket=False)],
    )
    self.assertEqual(mock_start_shell.mock_calls, [mock.call(quic_args)])

    # `stop_ssh_tunnel` unlinks shellfwd socket while preserving control socket.
    ctrl_sock = wprs.get_wprs_control_socket_path(args)
    for sock_file in (wprs_sock, shell_sock, ctrl_sock):
      with open(sock_file, 'w', encoding='utf-8') as f:
        f.write('')

    wprs.stop_ssh_tunnel(self.parse_args(['myhost', 'detach']))
    self.assertFalse(os.path.exists(wprs_sock))
    self.assertFalse(os.path.exists(shell_sock))
    self.assertTrue(os.path.exists(ctrl_sock))

  def test_supervision_dbus_env_reuse_info_and_teardown(self) -> None:
    dest_hash = '54e11999999999999999999999999999'
    fake_shellfwd = self._make_fake_shellfwd_bin()
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value=dest_hash,
        )
    )
    self.enter_context(
        mock.patch.dict(
            os.environ,
            {'DBUS_SESSION_BUS_ADDRESS': 'unix:path=/run/user/1000/bus'},
        )
    )

    # 1. Missing binary fails loudly with actionable message.
    missing_args = self.parse_args([
        '--shell-forwarding=true',
        '--shellfwd-path=/nonexistent/shellfwd',
        'shell-host',
        'attach',
    ])
    with self.assertRaisesRegex(
        FileNotFoundError, re.escape('/nonexistent/shellfwd')
    ):
      wprs.maybe_start_shellfwd(missing_args)

    # Seed a live SessionRecord as if `maybe_start_wprsc` already ran.
    wprs_sock = os.path.join(self.runtime_dir, f'wprs_{dest_hash}.sock')
    ctrl_sock = os.path.join(self.runtime_dir, f'wprsc-ctrl_{dest_hash}.sock')
    shell_sock = wprs._shellfwd_socket_path_for_hash(dest_hash)
    with open(shell_sock, 'w', encoding='utf-8') as f:
      f.write('')

    base_record = wprs.SessionRecord(
        version=wprs._SESSION_RECORD_VERSION,
        destination='shell-host',
        destination_hash=dest_hash,
        supervisor='systemd',
        unit_name=wprs.systemd_unit_name(dest_hash),
        pid=5001,
        log_file=None,
        socket_path=wprs_sock,
        control_socket_path=ctrl_sock,
        wprsc_cmd=['wprsc'],
        wprsc_env={'WAYLAND_DEBUG': '0', 'RUST_BACKTRACE': '1'},
        ssh_tunnel_args=[],
        started_at='2026-12-08T20:00:00Z',
        transport='ssh',
    )
    wprs.save_session_record(base_record)

    # 2. Systemd supervision forwards DBUS_SESSION_BUS_ADDRESS and updates record.
    self.enter_context(
        mock.patch.object(
            wprs, 'has_systemd_user', autospec=True, return_value=True
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(args=['systemd-run'], returncode=0),
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, '_reset_failed_systemd_unit', autospec=True
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, '_get_systemd_main_pid', autospec=True, return_value=5123
        )
    )
    mock_unit_active = self.enter_context(
        mock.patch.object(
            wprs, 'is_systemd_unit_active', autospec=True, return_value=False
        )
    )

    args_on = self.parse_args([
        '--shell-forwarding=true',
        f'--shellfwd-path={fake_shellfwd}',
        '--shellfwd-args=--prefix=[shell-host] ',
        'shell-host',
        'attach',
    ])
    wprs.maybe_start_shellfwd(args_on)
    self.assertEqual(len(mock_run.mock_calls), 1)
    systemd_cmd = mock_run.mock_calls[0].args[0]
    self.assertEqual(systemd_cmd[0], 'systemd-run')
    self.assertIn(
        '--setenv=DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus',
        systemd_cmd,
    )
    self.assertIn(
        f'--unit={wprs.shellfwd_systemd_unit_name(dest_hash)}', systemd_cmd
    )
    self.assertEqual(
        systemd_cmd[systemd_cmd.index('--') + 1 :],
        [fake_shellfwd, '--socket', shell_sock, '--prefix=[shell-host]'],
    )

    # Re-calling reuses live shellfwd without spawning again.
    mock_unit_active.return_value = True
    wprs.maybe_start_shellfwd(args_on)
    self.assertEqual(len(mock_run.mock_calls), 1)

    entry = wprs.find_session_by_hash(dest_hash)
    assert entry is not None
    rec = entry[1]
    self.assertEqual(rec.shellfwd_socket_path, shell_sock)
    self.assertEqual(
        rec.shellfwd_unit_name, wprs.shellfwd_systemd_unit_name(dest_hash)
    )
    self.assertEqual(rec.shellfwd_pid, 5123)
    self.assertIsNone(rec.shellfwd_log_file)

    # 3. `wprs info` (human + JSON + multi-session) reports shellfwd & socket.
    self.enter_context(
        mock.patch.object(
            wprs,
            '_probe_local_binary',
            autospec=True,
            return_value={
                'path': '/usr/bin/wprsc',
                'build_info': {
                    'version': '0.1.0',
                    'simd_tier': 'avx2',
                    'schema_hash': 'same1234',
                    'features': [],
                },
                'error': None,
            },
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_resolve_local_wprsd_binary_path',
            autospec=True,
            return_value=None,
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_check_ssh_control_master_silent',
            autospec=True,
            return_value=False,
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_probe_remote_doctor',
            autospec=True,
            return_value={'reachable': False, 'error': 'offline'},
        )
    )
    snap, _ = wprs.collect_info_snapshot(
        self.parse_args(['info', 'shell-host'])
    )
    self.assertEqual(
        snap['local']['session']['shellfwd'],
        {
            'alive': True,
            'supervisor': 'systemd',
            'unit_name': wprs.shellfwd_systemd_unit_name(dest_hash),
            'pid': 5123,
            'socket_path': shell_sock,
            'log_file': None,
            'tray': False,
            'theme': True,
        },
    )
    self.assertIn('shellfwd.sock', snap['local']['sockets'])
    human = wprs.format_info_human(snap)
    self.assertIn(
        f'  shellfwd:  active  supervisor=systemd'
        f'  target={wprs.shellfwd_systemd_unit_name(dest_hash)}'
        '  tray=disabled  theme=enabled',
        human,
    )
    snap_all, _ = wprs.collect_info_snapshot(self.parse_args(['info']))
    self.assertIn(
        '- shell-host (ssh, active, shellfwd=active+theme)',
        wprs.format_info_human(snap_all),
    )

    # 4. v1 backwards compatibility & validation on SessionRecord.from_dict.
    legacy_dict = dataclasses.asdict(rec)
    for k in (
        'shellfwd_socket_path',
        'shellfwd_unit_name',
        'shellfwd_pid',
        'shellfwd_log_file',
        'shellfwd_tray',
        'shellfwd_theme',
    ):
      del legacy_dict[k]

    legacy_rec = wprs.SessionRecord.from_dict(legacy_dict)
    self.assertIsNone(legacy_rec.shellfwd_socket_path)
    self.assertIsNone(legacy_rec.shellfwd_unit_name)
    self.assertIsNone(legacy_rec.shellfwd_pid)
    self.assertIsNone(legacy_rec.shellfwd_log_file)
    self.assertIsNone(legacy_rec.shellfwd_tray)
    self.assertIsNone(legacy_rec.shellfwd_theme)

    for bad_key, bad_val in (
        ('shellfwd_socket_path', 123),
        ('shellfwd_unit_name', 123),
        ('shellfwd_pid', '5123'),
        ('shellfwd_pid', True),
        ('shellfwd_log_file', []),
        ('shellfwd_tray', 'yes'),
        ('shellfwd_tray', 1),
        ('shellfwd_theme', 'yes'),
        ('shellfwd_theme', 1),
    ):
      bad_dict = dataclasses.asdict(rec)
      bad_dict[bad_key] = bad_val
      with self.assertRaises(ValueError):
        wprs.SessionRecord.from_dict(bad_dict)

    # 5. `detach` stops shellfwd unit and unlinks shellfwd socket even without
    #    --shell-forwarding=true.
    mock_stop_unit = self.enter_context(
        mock.patch.object(wprs, 'stop_systemd_unit', autospec=True)
    )
    wprs.detach(self.parse_args(['shell-host', 'detach']))
    self.assertIn(
        mock.call(wprs.shellfwd_systemd_unit_name(dest_hash), label='shellfwd'),
        mock_stop_unit.mock_calls,
    )
    self.assertFalse(os.path.exists(shell_sock))

    # 6. `detach_all` stops detached shellfwd PID and unlinks socket.
    detached_rec = wprs.SessionRecord(
        version=wprs._SESSION_RECORD_VERSION,
        destination='shell-detached',
        destination_hash=dest_hash,
        supervisor='detached',
        unit_name=None,
        pid=6001,
        log_file='/tmp/wprsc.log',
        socket_path=wprs_sock,
        control_socket_path=ctrl_sock,
        wprsc_cmd=['wprsc'],
        wprsc_env={},
        ssh_tunnel_args=[],
        started_at='2026-12-08T20:00:00Z',
        transport='ssh',
        shellfwd_socket_path=shell_sock,
        shellfwd_unit_name=None,
        shellfwd_pid=6002,
        shellfwd_log_file='/tmp/shellfwd.log',
    )
    wprs.save_session_record(detached_rec)
    with open(shell_sock, 'w', encoding='utf-8') as f:
      f.write('')

    mock_stop_pid = self.enter_context(
        mock.patch.object(wprs, 'stop_detached_pid', autospec=True)
    )
    self.assertEqual(wprs.detach_all(), 0)
    self.assertIn(
        mock.call(6002, label='shellfwd', kill_on_timeout=True, expected_starttime=None),
        mock_stop_pid.mock_calls,
    )
    self.assertFalse(os.path.exists(shell_sock))



  def test_shellfwd_missing_binary_fails_before_tunnel_and_truncates_path(
      self,
  ) -> None:
    dest_hash = '54e11abc' * 8
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value=dest_hash,
        )
    )
    mock_tunnel = self.enter_context(
        mock.patch.object(wprs, 'start_ssh_tunnel', autospec=True)
    )
    with self.assertRaises(FileNotFoundError):
      wprs.attach(
          self.parse_args([
              '--audio-forwarding=false',
              '--shell-forwarding=true',
              '--shellfwd-path=/nonexistent/shellfwd',
              'myhost',
              'attach',
          ])
      )

    self.assertEqual(mock_tunnel.mock_calls, [])

    deep_dir = os.path.join(self.runtime_dir, 's' * 70)
    os.makedirs(deep_dir, mode=0o700, exist_ok=True)
    with mock.patch.dict(os.environ, {'XDG_RUNTIME_DIR': deep_dir}):
      shell_path = wprs._shellfwd_socket_path_for_hash(dest_hash)
      self.assertLessEqual(len(os.fsencode(shell_path)), wprs._UNIX_SUN_PATH_MAX)

  def test_shell_tray_spawn_toggle_restart_and_info(self) -> None:
    dest_hash = '54e11777777777777777777777777777'
    fake_shellfwd = self._make_fake_shellfwd_bin()
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value=dest_hash,
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'has_systemd_user', autospec=True, return_value=False
        )
    )
    self.enter_context(
        mock.patch.object(wprs, 'is_pid_alive', autospec=True, return_value=True)
    )
    self.enter_context(
        mock.patch.object(
            wprs, '_read_proc_starttime', autospec=True, return_value=None
        )
    )
    mock_stop_detached = self.enter_context(
        mock.patch.object(wprs, 'stop_detached_pid', autospec=True)
    )
    next_pid = [9200]

    def fake_popen(
        cmd: Sequence[str], **_kwargs: object
    ) -> mock.NonCallableMock:
      del cmd
      next_pid[0] += 1
      return mock.NonCallableMock(pid=next_pid[0])

    mock_popen = self.enter_context(
        mock.patch.object(
            subprocess, 'Popen', autospec=True, side_effect=fake_popen
        )
    )
    wprs_sock = os.path.join(self.runtime_dir, f'wprs_{dest_hash}.sock')
    ctrl_sock = os.path.join(self.runtime_dir, f'wprsc-ctrl_{dest_hash}.sock')
    shell_sock = wprs._shellfwd_socket_path_for_hash(dest_hash)
    wprs.save_session_record(
        wprs.SessionRecord(
            version=wprs._SESSION_RECORD_VERSION,
            destination='tray-host',
            destination_hash=dest_hash,
            supervisor='detached',
            unit_name=None,
            pid=9100,
            log_file='/tmp/wprsc.log',
            socket_path=wprs_sock,
            control_socket_path=ctrl_sock,
            wprsc_cmd=['wprsc'],
            wprsc_env={},
            ssh_tunnel_args=[],
            started_at='2026-12-08T21:00:00Z',
            transport='ssh',
        )
    )

    args_tray_on = self.parse_args([
        '--shell-forwarding=true',
        '--shell-tray=true',
        f'--shellfwd-path={fake_shellfwd}',
        '--shellfwd-args=--prefix=[tray] ',
        'tray-host',
        'attach',
    ])
    wprs.maybe_start_shellfwd(args_tray_on)
    self.assertEqual(len(mock_popen.mock_calls), 1)
    self.assertEqual(
        mock_popen.mock_calls[0].args[0],
        [
            fake_shellfwd,
            '--socket',
            shell_sock,
            '--tray',
            '--prefix=[tray]',
        ],
    )
    entry1 = wprs.find_session_by_hash(dest_hash)
    assert entry1 is not None
    self.assertIs(entry1[1].shellfwd_tray, True)

    wprs.maybe_start_shellfwd(args_tray_on)
    self.assertEqual(len(mock_popen.mock_calls), 1)

    self.enter_context(
        mock.patch.object(
            wprs,
            '_probe_local_binary',
            autospec=True,
            return_value={
                'path': '/usr/bin/wprsc',
                'build_info': {
                    'version': '0.1.0',
                    'simd_tier': 'avx2',
                    'schema_hash': 'same1234',
                    'features': [],
                },
                'error': None,
            },
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_resolve_local_wprsd_binary_path',
            autospec=True,
            return_value=None,
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_check_ssh_control_master_silent',
            autospec=True,
            return_value=False,
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_probe_remote_doctor',
            autospec=True,
            return_value={'reachable': False, 'error': 'offline'},
        )
    )
    snap_on, _ = wprs.collect_info_snapshot(
        self.parse_args(['info', 'tray-host'])
    )
    self.assertIs(snap_on['local']['session']['shellfwd']['tray'], True)
    self.assertIs(snap_on['local']['session']['shellfwd']['theme'], True)
    self.assertIn(
        '  shellfwd:  active  supervisor=detached  target=pid=9201'
        '  tray=enabled  theme=enabled',
        wprs.format_info_human(snap_on),
    )
    snap_all_on, _ = wprs.collect_info_snapshot(self.parse_args(['info']))
    self.assertIn(
        '- tray-host (ssh, active, shellfwd=active+tray+theme)',
        wprs.format_info_human(snap_all_on),
    )

    args_tray_off = self.parse_args([
        '--shell-forwarding=true',
        '--shell-tray=false',
        f'--shellfwd-path={fake_shellfwd}',
        'tray-host',
        'attach',
    ])
    wprs.maybe_start_shellfwd(args_tray_off)
    self.assertEqual(
        mock_stop_detached.mock_calls,
        [
            mock.call(
                9201,
                label='shellfwd',
                kill_on_timeout=True,
                expected_starttime=None,
            )
        ],
    )
    self.assertEqual(len(mock_popen.mock_calls), 2)
    self.assertEqual(
        mock_popen.mock_calls[1].args[0],
        [fake_shellfwd, '--socket', shell_sock],
    )
    entry2 = wprs.find_session_by_hash(dest_hash)
    assert entry2 is not None
    self.assertIs(entry2[1].shellfwd_tray, False)
    self.assertIs(entry2[1].shellfwd_theme, True)

    snap_off, _ = wprs.collect_info_snapshot(
        self.parse_args(['info', 'tray-host'])
    )
    self.assertIs(snap_off['local']['session']['shellfwd']['tray'], False)
    self.assertIs(snap_off['local']['session']['shellfwd']['theme'], True)
    self.assertIn(
        '  shellfwd:  active  supervisor=detached  target=pid=9202'
        '  tray=disabled  theme=enabled',
        wprs.format_info_human(snap_off),
    )
    snap_all_off, _ = wprs.collect_info_snapshot(self.parse_args(['info']))
    self.assertIn(
        '- tray-host (ssh, active, shellfwd=active+theme)',
        wprs.format_info_human(snap_all_off),
    )

  def test_shell_theme_spawn_toggle_restart_and_info(self) -> None:
    dest_hash = '54e11888888888888888888888888888'
    fake_shellfwd = self._make_fake_shellfwd_bin()
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value=dest_hash,
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'has_systemd_user', autospec=True, return_value=False
        )
    )
    self.enter_context(
        mock.patch.object(wprs, 'is_pid_alive', autospec=True, return_value=True)
    )
    self.enter_context(
        mock.patch.object(
            wprs, '_read_proc_starttime', autospec=True, return_value=None
        )
    )
    mock_stop_detached = self.enter_context(
        mock.patch.object(wprs, 'stop_detached_pid', autospec=True)
    )
    next_pid = [9300]

    def fake_popen(
        cmd: Sequence[str], **_kwargs: object
    ) -> mock.NonCallableMock:
      del cmd
      next_pid[0] += 1
      return mock.NonCallableMock(pid=next_pid[0])

    mock_popen = self.enter_context(
        mock.patch.object(
            subprocess, 'Popen', autospec=True, side_effect=fake_popen
        )
    )
    wprs_sock = os.path.join(self.runtime_dir, f'wprs_{dest_hash}.sock')
    ctrl_sock = os.path.join(self.runtime_dir, f'wprsc-ctrl_{dest_hash}.sock')
    shell_sock = wprs._shellfwd_socket_path_for_hash(dest_hash)
    wprs.save_session_record(
        wprs.SessionRecord(
            version=wprs._SESSION_RECORD_VERSION,
            destination='theme-host',
            destination_hash=dest_hash,
            supervisor='detached',
            unit_name=None,
            pid=9150,
            log_file='/tmp/wprsc.log',
            socket_path=wprs_sock,
            control_socket_path=ctrl_sock,
            wprsc_cmd=['wprsc'],
            wprsc_env={},
            ssh_tunnel_args=[],
            started_at='2026-12-08T21:30:00Z',
            transport='ssh',
        )
    )

    args_theme_off = self.parse_args([
        '--shell-forwarding=true',
        '--shell-theme=false',
        f'--shellfwd-path={fake_shellfwd}',
        '--shellfwd-args=--prefix=[theme] ',
        'theme-host',
        'attach',
    ])
    wprs.maybe_start_shellfwd(args_theme_off)
    self.assertEqual(len(mock_popen.mock_calls), 1)
    self.assertEqual(
        mock_popen.mock_calls[0].args[0],
        [
            fake_shellfwd,
            '--socket',
            shell_sock,
            '--theme=false',
            '--prefix=[theme]',
        ],
    )
    entry1 = wprs.find_session_by_hash(dest_hash)
    assert entry1 is not None
    self.assertIs(entry1[1].shellfwd_theme, False)

    wprs.maybe_start_shellfwd(args_theme_off)
    self.assertEqual(len(mock_popen.mock_calls), 1)

    self.enter_context(
        mock.patch.object(
            wprs,
            '_probe_local_binary',
            autospec=True,
            return_value={
                'path': '/usr/bin/wprsc',
                'build_info': {
                    'version': '0.1.0',
                    'simd_tier': 'avx2',
                    'schema_hash': 'same1234',
                    'features': [],
                },
                'error': None,
            },
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_resolve_local_wprsd_binary_path',
            autospec=True,
            return_value=None,
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_check_ssh_control_master_silent',
            autospec=True,
            return_value=False,
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_probe_remote_doctor',
            autospec=True,
            return_value={'reachable': False, 'error': 'offline'},
        )
    )
    snap_off, _ = wprs.collect_info_snapshot(
        self.parse_args(['info', 'theme-host'])
    )
    self.assertIs(snap_off['local']['session']['shellfwd']['theme'], False)
    self.assertIn(
        '  shellfwd:  active  supervisor=detached  target=pid=9301'
        '  tray=disabled  theme=disabled',
        wprs.format_info_human(snap_off),
    )
    snap_all_off, _ = wprs.collect_info_snapshot(self.parse_args(['info']))
    self.assertIn(
        '- theme-host (ssh, active, shellfwd=active)',
        wprs.format_info_human(snap_all_off),
    )

    args_theme_on = self.parse_args([
        '--shell-forwarding=true',
        '--shell-theme=true',
        f'--shellfwd-path={fake_shellfwd}',
        'theme-host',
        'attach',
    ])
    wprs.maybe_start_shellfwd(args_theme_on)
    self.assertEqual(
        mock_stop_detached.mock_calls,
        [
            mock.call(
                9301,
                label='shellfwd',
                kill_on_timeout=True,
                expected_starttime=None,
            )
        ],
    )
    self.assertEqual(len(mock_popen.mock_calls), 2)
    self.assertEqual(
        mock_popen.mock_calls[1].args[0],
        [fake_shellfwd, '--socket', shell_sock],
    )
    entry2 = wprs.find_session_by_hash(dest_hash)
    assert entry2 is not None
    self.assertIs(entry2[1].shellfwd_theme, True)

    snap_on, _ = wprs.collect_info_snapshot(
        self.parse_args(['info', 'theme-host'])
    )
    self.assertIs(snap_on['local']['session']['shellfwd']['theme'], True)
    self.assertIn(
        '  shellfwd:  active  supervisor=detached  target=pid=9302'
        '  tray=disabled  theme=enabled',
        wprs.format_info_human(snap_on),
    )
    snap_all_on, _ = wprs.collect_info_snapshot(self.parse_args(['info']))
    self.assertIn(
        '- theme-host (ssh, active, shellfwd=active+theme)',
        wprs.format_info_human(snap_all_on),
    )

    # Legacy v1 record with shellfwd_theme=None reuses for --shell-theme=true
    # (when shellfwd_cmd matches) and restarts when toggled to false.
    entry2[1].shellfwd_theme = None
    wprs.save_session_record(entry2[1])
    wprs.maybe_start_shellfwd(args_theme_on)
    self.assertEqual(len(mock_popen.mock_calls), 2)
    wprs.maybe_start_shellfwd(args_theme_off)
    self.assertEqual(len(mock_popen.mock_calls), 3)
    self.assertEqual(
        mock_stop_detached.mock_calls,
        [
            mock.call(
                9301,
                label='shellfwd',
                kill_on_timeout=True,
                expected_starttime=None,
            ),
            mock.call(
                9302,
                label='shellfwd',
                kill_on_timeout=True,
                expected_starttime=None,
            ),
        ],
    )

  def test_fontconfig_overlay_env_propagation_and_service_unit(self) -> None:
    self.enter_context(
        mock.patch.object(
            wprs, 'remote_socket_dir', autospec=True, return_value='/run/user/42'
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'ssh_keepalive_args', autospec=True, return_value=()
        )
    )
    fake_proc = mock.create_autospec(subprocess.Popen, instance=True)
    fake_proc.poll.return_value = None
    fake_proc.wait.return_value = 0
    mock_popen = self.enter_context(
        mock.patch.object(
            subprocess, 'Popen', autospec=True, return_value=fake_proc
        )
    )
    caps = wprs.Capabilities(xwayland=False)

    # Enabled with default --shell-theme=true sets FONTCONFIG_FILE to overlay.
    args_on = self.parse_args(['--shell-forwarding=true', 'myhost', 'run', 'app'])
    wprs.start_remote_command(args_on, caps)
    cmd_on = mock_popen.call_args.args[0][-1]
    self.assertIn(
        'FONTCONFIG_FILE=/run/user/42/fontconfig-overlay.conf', cmd_on
    )

    # Disabled with --shell-theme=false omits FONTCONFIG_FILE.
    args_no_theme = self.parse_args([
        '--shell-forwarding=true',
        '--shell-theme=false',
        'myhost',
        'run',
        'app',
    ])
    wprs.start_remote_command(args_no_theme, caps)
    self.assertNotIn('FONTCONFIG_FILE=', mock_popen.call_args.args[0][-1])

    # Disabled with --shell-forwarding=false omits FONTCONFIG_FILE.
    args_off = self.parse_args(['myhost', 'run', 'app'])
    wprs.start_remote_command(args_off, caps)
    self.assertNotIn('FONTCONFIG_FILE=', mock_popen.call_args.args[0][-1])

    # Explicit user FONTCONFIG_FILE override replaces default without duplicate.
    args_override = self.parse_args([
        '--shell-forwarding=true',
        '--additional-command-env-vars=FONTCONFIG_FILE=/tmp/user.conf',
        'myhost',
        'run',
        'app',
    ])
    wprs.start_remote_command(args_override, caps)
    cmd_override = mock_popen.call_args.args[0][-1]
    self.assertIn('FONTCONFIG_FILE=/tmp/user.conf', cmd_override)
    self.assertNotIn('fontconfig-overlay.conf', cmd_override)

    # Explicit -u FONTCONFIG_FILE unsets it without injecting the overlay.
    args_unset = self.parse_args([
        '--shell-forwarding=true',
        '--additional-command-env-vars=-u FONTCONFIG_FILE',
        'myhost',
        'run',
        'app',
    ])
    wprs.start_remote_command(args_unset, caps)
    cmd_unset = mock_popen.call_args.args[0][-1]
    self.assertIn('-u FONTCONFIG_FILE', cmd_unset)
    self.assertNotIn('FONTCONFIG_FILE=', cmd_unset)

    # shellfwdd.service passes matching --fontconfig-overlay %t/ path.
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    service_path = os.path.join(
        repo_root, 'shellfwd', 'systemd', 'shellfwdd.service'
    )
    with open(service_path, 'r', encoding='utf-8') as f:
      service_text = f.read()

    self.assertIn(
        'ExecStart=/usr/bin/shellfwdd'
        ' --fontconfig-overlay %t/fontconfig-overlay.conf',
        service_text,
    )


class DesktopCommandTest(_WprsTestCase):
  """Tests nested Wayland desktop launcher, session runner, and unit file."""

  def _make_fake_bin(self, scripts: dict[str, str]) -> str:
    bin_dir = self.enter_context(tempfile.TemporaryDirectory())
    for name, body in scripts.items():
      path = os.path.join(bin_dir, name)
      with open(path, 'w', encoding='utf-8') as f:
        f.write(body)

      os.chmod(path, stat.S_IRWXU)

    return bin_dir

  def _available_shells(self) -> list[tuple[str, str]]:
    shells = [('/bin/sh', '/bin/sh')]
    for name in ('dash', 'bash'):
      resolved = shutil.which(name)
      if resolved is not None:
        shells.append((name, resolved))

    return shells

  def _start_mock_wprsd_ctrl_server(
      self,
      sock_path: str,
      info_payload: dict[str, Any],
  ) -> None:
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    srv.listen(4)
    srv.settimeout(0.2)
    stop_event = threading.Event()

    def serve() -> None:
      while not stop_event.is_set():
        try:
          conn, _ = srv.accept()
        except TimeoutError:
          continue
        except OSError:
          break

        with conn:
          conn.settimeout(2.0)
          with conn.makefile('rw', encoding='utf-8') as f:
            req_line = f.readline().strip()
            if not req_line:
              continue

            req = json.loads(req_line)
            if req.get('cmd') == 'info':
              reply = {
                  'status': 'Ok',
                  'payload': json.dumps(info_payload, separators=(',', ':')),
              }
            else:
              reply = {'status': 'Err', 'payload': 'unexpected command'}

            f.write(json.dumps(reply, separators=(',', ':')) + '\n')
            f.flush()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()

    def cleanup() -> None:
      stop_event.set()
      srv.close()
      thread.join(timeout=2.0)

    self.addCleanup(cleanup)

  def test_cli_parsing_both_orders_defaults_and_validation(self) -> None:
    for argv in (
        ['myhost', 'desktop'],
        ['desktop', 'myhost'],
    ):
      with self.subTest(argv=argv):
        args = self.parse_args(argv)
        self.assertEqual(args.subcommands, 'desktop')
        self.assertEqual(args.destination, 'myhost')
        self.assertEqual(args.de, 'auto')
        self.assertEqual(args.outputs, 1)
        self.assertTrue(args.fullscreen)
        self.assertFalse(args.stop)
        self.assertFalse(args.desktop_de_explicit)
        self.assertFalse(args.desktop_outputs_explicit)
        self.assertFalse(args.desktop_fullscreen_explicit)

    for argv in (
        ['myhost', 'desktop', '--de=sway', '--outputs=2', '--fullscreen'],
        ['desktop', 'myhost', '--de=sway', '--outputs=2', '--fullscreen'],
        ['desktop', '--de=sway', '--outputs=2', '--fullscreen', 'myhost'],
        [
            '--transport=quic',
            'myhost',
            'desktop',
            '--de=sway',
            '--outputs=2',
            '--fullscreen',
        ],
    ):
      with self.subTest(argv=argv):
        args = self.parse_args(argv)
        self.assertEqual(args.subcommands, 'desktop')
        self.assertEqual(args.destination, 'myhost')
        self.assertEqual(args.de, 'sway')
        self.assertEqual(args.outputs, 2)
        self.assertTrue(args.fullscreen)
        self.assertFalse(args.stop)
        self.assertTrue(args.desktop_de_explicit)
        self.assertTrue(args.desktop_outputs_explicit)
        self.assertTrue(args.desktop_fullscreen_explicit)

    for de in ('auto', 'sway', 'labwc', 'plasma', 'gnome', 'niri', 'weston'):
      with self.subTest(de=de):
        parsed = self.parse_args(['myhost', 'desktop', f'--de={de}'])
        self.assertEqual(parsed.de, de)

    no_fs = self.parse_args(['myhost', 'desktop', '--no-fullscreen'])
    self.assertFalse(no_fs.fullscreen)
    self.assertTrue(no_fs.desktop_fullscreen_explicit)

    auto_out = self.parse_args(['myhost', 'desktop', '--outputs=auto'])
    self.assertEqual(auto_out.outputs, 'auto')
    self.assertTrue(auto_out.desktop_outputs_explicit)

    stop_args = self.parse_args(['myhost', 'desktop', '--stop'])
    self.assertTrue(stop_args.stop)
    self.assertEqual(stop_args.de, 'auto')
    self.assertEqual(stop_args.outputs, 1)
    self.assertFalse(stop_args.fullscreen)

    stop_alt = self.parse_args(['desktop', 'myhost', '--stop'])
    self.assertTrue(stop_alt.stop)
    self.assertEqual(stop_alt.destination, 'myhost')

    invalid_cases = (
        ['myhost', 'desktop', '--de=hyprland'],
        ['myhost', 'desktop', '--outputs=0'],
        ['myhost', 'desktop', '--outputs=-1'],
        ['myhost', 'desktop', '--outputs=abc'],
        ['myhost', 'desktop', '--fullscreen', '--no-fullscreen'],
        ['myhost', 'desktop', '--stop', '--fullscreen'],
        ['myhost', 'desktop', '--stop', '--no-fullscreen'],
        ['myhost', 'desktop', '--stop', '--de=sway'],
        ['myhost', 'desktop', '--stop', '--de=auto'],
        ['myhost', 'desktop', '--stop', '--outputs=2'],
        ['myhost', 'desktop', '--stop', '--outputs=1'],
        ['myhost', 'desktop', '--stop', '--outputs=auto'],
        ['--wprsd-wayland-display=bad display', 'myhost', 'desktop'],
        ['desktop-session', '--de=unknown'],
        ['desktop-session', '--outputs=0'],
        ['desktop-session', '--wayland-display=bad display'],
        ['portable-session', '--attach', '--reattach'],
        ['portable-session', '--outputs=0'],
        ['portable-session', '--dpms-timeout=-1'],
    )
    stderr_buf = io.StringIO()
    self.enter_context(mock.patch.object(sys, 'stderr', stderr_buf))
    for bad_argv in invalid_cases:
      with self.subTest(bad_argv=bad_argv):
        with self.assertRaises(SystemExit) as ctx:
          self.parse_args(bad_argv)

        self.assertEqual(ctx.exception.code, 2)

    ds_default = self.parse_args(['desktop-session'])
    self.assertEqual(ds_default.subcommands, 'desktop-session')
    self.assertIsNone(ds_default.de)
    self.assertIsNone(ds_default.outputs)
    self.assertIsNone(ds_default.wayland_display)

    ds_explicit = self.parse_args([
        'desktop-session',
        '--de=labwc',
        '--outputs=3',
        '--wayland-display=wprs-2',
    ])
    self.assertEqual(ds_explicit.de, 'labwc')
    self.assertEqual(ds_explicit.outputs, 3)
    self.assertEqual(ds_explicit.wayland_display, 'wprs-2')

  def test_desktop_rejects_direct_transport_endpoints(self) -> None:
    direct_endpoints = (
        'unix:///tmp/wprs.sock',
        'tcp://127.0.0.1:4444',
        'vsock://3:4444',
        'quic://1111111111111111111111111111111111111111111111111111111111111111@10.0.0.1:4443',
    )
    for dest in direct_endpoints:
      for extra in ([], ['--stop']):
        with self.subTest(dest=dest, extra=extra):
          args = self.parse_args([dest, 'desktop', *extra])
          with self.assertRaisesRegex(
              RuntimeError,
              re.escape("Subcommand 'desktop' is not supported for direct"),
          ):
            wprs.run_desktop(args)

  def test_local_alias_recognized_as_local_destination(self) -> None:
    self.assertTrue(wprs.is_local_destination(self.parse_args(['local', 'desktop'])))
    self.assertTrue(wprs.is_local_destination(self.parse_args(['LOCAL', 'desktop'])))
    self.assertFalse(
        wprs.is_local_destination(
            self.parse_args(
                ['--additional-ssh-tunnel-args=-p 2222', 'local', 'desktop']
            )
        )
    )
    self.assertFalse(
        wprs.is_local_destination(self.parse_args(['user@local', 'desktop']))
    )

  def test_resolve_desktop_de_priority_explicit_and_errors(self) -> None:
    def make_which(present: set[str]):
      return lambda name: f'/usr/bin/{name}' if name in present else None

    # Auto priority: sway > labwc > plasma > gnome > niri > weston.
    all_bins = {'sway', 'labwc', 'kwin_wayland', 'gnome-shell', 'niri', 'weston'}
    self.assertEqual(wprs.resolve_desktop_de('auto', make_which(all_bins)), 'sway')
    self.assertEqual(
        wprs.resolve_desktop_de('auto', make_which(all_bins - {'sway'})),
        'labwc',
    )
    self.assertEqual(
        wprs.resolve_desktop_de(
            'auto', make_which({'kwin_wayland', 'gnome-shell', 'niri', 'weston'})
        ),
        'plasma',
    )
    self.assertEqual(
        wprs.resolve_desktop_de('auto', make_which({'gnome-shell', 'niri', 'weston'})),
        'gnome',
    )
    self.assertEqual(
        wprs.resolve_desktop_de('auto', make_which({'niri', 'weston'})),
        'niri',
    )
    self.assertEqual(
        wprs.resolve_desktop_de('auto', make_which({'weston'})),
        'weston',
    )

    with self.assertRaisesRegex(
        FileNotFoundError,
        f'{re.escape("sway")}.*{re.escape("labwc")}.*{re.escape("kwin_wayland")}'
        f'.*{re.escape("gnome-shell")}.*{re.escape("niri")}.*{re.escape("weston")}',
    ):
      wprs.resolve_desktop_de('auto', make_which(set()))

    # Explicit DE validation.
    self.assertEqual(
        wprs.resolve_desktop_de('plasma', make_which({'kwin_wayland'})),
        'plasma',
    )
    self.assertEqual(
        wprs.resolve_desktop_de(
            'plasma', make_which({'kwin_wayland', 'plasma_session'})
        ),
        'plasma',
    )
    self.assertEqual(
        wprs.resolve_desktop_de(
            'plasma', make_which({'kwin_wayland', 'plasmashell'})
        ),
        'plasma',
    )

    with self.assertRaisesRegex(
        FileNotFoundError,
        re.escape("Desktop environment 'plasma' requires 'kwin_wayland'"),
    ):
      wprs.resolve_desktop_de('plasma', make_which({'plasmashell'}))

    with self.assertRaisesRegex(
        ValueError, re.escape("Unsupported desktop environment 'kde'")
    ):
      wprs.resolve_desktop_de('kde', make_which(all_bins))

  def test_detect_remote_dmabuf_support_socket_and_dri_fallback(self) -> None:
    dri_with_gpu = self.enter_context(tempfile.TemporaryDirectory())
    render_node = os.path.join(dri_with_gpu, 'renderD128')
    with open(render_node, 'wb') as f:
      f.write(b'')

    dri_empty = self.enter_context(tempfile.TemporaryDirectory())
    with open(os.path.join(dri_empty, 'card0'), 'wb') as f:
      f.write(b'')

    # 1. Live control socket reporting hardware backend -> True (even if dri empty).
    hw_sock = os.path.join(self.runtime_dir, 'wprsd-hw.sock')
    self._start_mock_wprsd_ctrl_server(
        hw_sock,
        {
            'dmabuf_mode': 'auto',
            'dmabuf_backend': 'hardware:/dev/dri/renderD128',
        },
    )
    self.assertTrue(wprs.detect_remote_dmabuf_support(hw_sock, dri_empty))

    # 2. Live control socket reporting local passthrough -> True.
    local_pt_sock = os.path.join(self.runtime_dir, 'wprsd-pt.sock')
    self._start_mock_wprsd_ctrl_server(
        local_pt_sock,
        {
            'dmabuf_mode': 'auto',
            'dmabuf_backend': 'local-passthrough-only',
        },
    )
    self.assertTrue(wprs.detect_remote_dmabuf_support(local_pt_sock, dri_empty))

    # 3. Live control socket reporting off/disabled/inactive/none/empty -> False
    # even when /dev/dri/renderD128 is readable.
    off_cases = (
        {'dmabuf_mode': 'off', 'dmabuf_backend': 'disabled'},
        {'dmabuf_mode': 'off', 'dmabuf_backend': 'hardware:/dev/dri/renderD128'},
        {'dmabuf_mode': 'auto', 'dmabuf_backend': 'off'},
        {'dmabuf_mode': 'auto', 'dmabuf_backend': 'none'},
        {'dmabuf_mode': 'auto', 'dmabuf_backend': 'disabled'},
        {'dmabuf_mode': 'auto', 'dmabuf_backend': 'inactive'},
        {'dmabuf_mode': 'auto', 'dmabuf_backend': ''},
    )
    for idx, payload in enumerate(off_cases):
      with self.subTest(payload=payload):
        off_sock = os.path.join(self.runtime_dir, f'wprsd-off-{idx}.sock')
        self._start_mock_wprsd_ctrl_server(off_sock, payload)
        self.assertFalse(
            wprs.detect_remote_dmabuf_support(off_sock, dri_with_gpu)
        )

    # 4. Missing socket falls back to /dev/dri/renderD* readability.
    missing_sock = os.path.join(self.runtime_dir, 'missing-ctrl.sock')
    self.assertTrue(
        wprs.detect_remote_dmabuf_support(missing_sock, dri_with_gpu)
    )
    self.assertFalse(wprs.detect_remote_dmabuf_support(missing_sock, dri_empty))
    self.assertFalse(
        wprs.detect_remote_dmabuf_support(
            missing_sock, os.path.join(self.runtime_dir, 'no-such-dri')
        )
    )

    # A directory named renderD129 does not count as a render device.
    dri_dir_only = self.enter_context(tempfile.TemporaryDirectory())
    os.mkdir(os.path.join(dri_dir_only, 'renderD129'))
    self.assertFalse(
        wprs.detect_remote_dmabuf_support(missing_sock, dri_dir_only)
    )

    if os.geteuid() != 0:
      dri_unreadable = self.enter_context(tempfile.TemporaryDirectory())
      unreadable = os.path.join(dri_unreadable, 'renderD128')
      with open(unreadable, 'wb') as f:
        f.write(b'')

      os.chmod(unreadable, 0o000)
      self.addCleanup(os.chmod, unreadable, 0o600)
      self.assertFalse(
          wprs.detect_remote_dmabuf_support(missing_sock, dri_unreadable)
      )

  def test_build_desktop_launch_spec_all_des_software_and_hardware(self) -> None:
    self.enter_context(
        mock.patch.dict(os.environ, {'DBUS_SESSION_BUS_ADDRESS': ''})
    )
    all_bins = {
        'dbus-run-session',
        'sway',
        'labwc',
        'kwin_wayland',
        'plasma_session',
        'plasmashell',
        'gnome-shell',
        'niri',
        'weston',
    }
    which_all = lambda name: f'/usr/bin/{name}' if name in all_bins else None

    expected_cases: tuple[tuple[str, tuple[str, ...], tuple[str, ...], dict[str, str]], ...] = (
        (
            'sway',
            ('dbus-run-session', '--', 'sway'),
            ('dbus-run-session', '--', 'sway'),
            {'WLR_BACKENDS': 'wayland', 'WLR_WL_OUTPUTS': '3'},
        ),
        (
            'labwc',
            ('dbus-run-session', '--', 'labwc'),
            ('dbus-run-session', '--', 'labwc'),
            {'WLR_BACKENDS': 'wayland', 'WLR_WL_OUTPUTS': '3'},
        ),
        (
            'plasma',
            (
                'dbus-run-session',
                '--',
                'kwin_wayland',
                '--xwayland',
                '--output-count',
                '3',
                '--no-lockscreen',
                '--exit-with-session=plasma_session',
            ),
            (
                'dbus-run-session',
                '--',
                'kwin_wayland',
                '--xwayland',
                '--output-count',
                '3',
                '--no-lockscreen',
                '--exit-with-session=plasma_session',
            ),
            {'KWIN_WAYLAND_MIRROR_HOST_OUTPUTS': '1'},
        ),
        (
            'gnome',
            ('dbus-run-session', '--', 'gnome-shell', '--nested', '--wayland'),
            ('dbus-run-session', '--', 'gnome-shell', '--nested', '--wayland'),
            {'MUTTER_DEBUG_NUM_DUMMY_MONITORS': '3'},
        ),
        (
            'niri',
            ('dbus-run-session', '--', 'niri'),
            ('dbus-run-session', '--', 'niri'),
            {},
        ),
        (
            'weston',
            (
                'dbus-run-session',
                '--',
                'weston',
                '--backend=wayland',
                '--output-count=3',
                '--use-pixman',
            ),
            (
                'dbus-run-session',
                '--',
                'weston',
                '--backend=wayland',
                '--output-count=3',
            ),
            {},
        ),
    )

    for de, sw_argv, hw_argv, extra_env in expected_cases:
      with self.subTest(de=de, mode='software'):
        spec = wprs.build_desktop_launch_spec(
            de, 3, 'wprs-0', False, which_all
        )
        self.assertEqual(spec.de, de)
        self.assertEqual(spec.argv, sw_argv)
        self.assertEqual(
            dict(spec.env_set),
            {
                'WAYLAND_DISPLAY': 'wprs-0',
                'XDG_SESSION_TYPE': 'wayland',
                'WLR_RENDERER': 'pixman',
                'LIBGL_ALWAYS_SOFTWARE': '1',
                **extra_env,
            },
        )
        self.assertEqual(spec.env_unset, frozenset(('DISPLAY', 'WAYLAND_SOCKET')))
        if de == 'niri':
          self.assertTrue(any('winit output' in w for w in spec.warnings))
        else:
          self.assertEqual(spec.warnings, ())

      with self.subTest(de=de, mode='hardware'):
        spec = wprs.build_desktop_launch_spec(
            de, 3, 'wprs-7', True, which_all
        )
        self.assertEqual(spec.de, de)
        self.assertEqual(spec.argv, hw_argv)
        self.assertEqual(
            dict(spec.env_set),
            {
                'WAYLAND_DISPLAY': 'wprs-7',
                'XDG_SESSION_TYPE': 'wayland',
                **extra_env,
            },
        )
        self.assertNotIn('WLR_RENDERER', spec.env_set)
        self.assertNotIn('LIBGL_ALWAYS_SOFTWARE', spec.env_set)
        self.assertEqual(
            spec.env_unset,
            frozenset((
                'DISPLAY',
                'WAYLAND_SOCKET',
                'WLR_RENDERER',
                'LIBGL_ALWAYS_SOFTWARE',
            )),
        )

    # niri with single output emits no warning.
    niri_one = wprs.build_desktop_launch_spec('niri', 1, 'wprs-0', False, which_all)
    self.assertEqual(niri_one.warnings, ())

    # plasma falls back from plasma_session -> plasmashell -> bare kwin_wayland.
    which_plasmashell = lambda name: (
        f'/usr/bin/{name}'
        if name in {'dbus-run-session', 'kwin_wayland', 'plasmashell'}
        else None
    )
    plasma_shell_spec = wprs.build_desktop_launch_spec(
        'plasma', 2, 'wprs-0', True, which_plasmashell
    )
    self.assertEqual(
        plasma_shell_spec.argv,
        (
            'dbus-run-session',
            '--',
            'kwin_wayland',
            '--xwayland',
            '--output-count',
            '2',
            '--no-lockscreen',
            '--exit-with-session=plasmashell',
        ),
    )

    which_kwin_only = lambda name: (
        f'/usr/bin/{name}'
        if name in {'dbus-run-session', 'kwin_wayland'}
        else None
    )
    plasma_bare_spec = wprs.build_desktop_launch_spec(
        'plasma', 1, 'wprs-0', True, which_kwin_only
    )
    self.assertEqual(
        plasma_bare_spec.argv,
        (
            'dbus-run-session',
            '--',
            'kwin_wayland',
            '--xwayland',
            '--output-count',
            '1',
            '--no-lockscreen',
        ),
    )

    # Missing dbus-run-session fails loudly.
    which_no_dbus = lambda name: '/usr/bin/sway' if name == 'sway' else None
    with self.assertRaisesRegex(
        FileNotFoundError, re.escape('dbus-run-session')
    ):
      wprs.build_desktop_launch_spec('sway', 1, 'wprs-0', False, which_no_dbus)

    # Invalid outputs / display fail loudly.
    with self.assertRaises(ValueError):
      wprs.build_desktop_launch_spec('sway', 0, 'wprs-0', False, which_all)

    with self.assertRaises(ValueError):
      wprs.build_desktop_launch_spec('sway', 1, '', False, which_all)

  def test_run_desktop_session_reads_env_and_execs(self) -> None:
    self.enter_context(
        mock.patch.dict(
            os.environ,
            {
                'DBUS_SESSION_BUS_ADDRESS': '',
                'WPRS_DESKTOP_DE': 'labwc',
                'WPRS_DESKTOP_OUTPUTS': '2',
                'WAYLAND_DISPLAY': 'wprs-3',
                'DISPLAY': ':0',
                'WAYLAND_SOCKET': '99',
                'WLR_RENDERER': 'pixman',
                'LIBGL_ALWAYS_SOFTWARE': '1',
            },
            clear=False,
        )
    )
    self.enter_context(
        mock.patch.object(
            shutil,
            'which',
            autospec=True,
            side_effect=lambda name: (
                f'/usr/bin/{name}'
                if name in {'dbus-run-session', 'labwc', 'niri'}
                else None
            ),
        )
    )
    mock_dmabuf = self.enter_context(
        mock.patch.object(
            wprs,
            'detect_remote_dmabuf_support',
            autospec=True,
            return_value=True,
        )
    )
    mock_exec = self.enter_context(
        mock.patch.object(os, 'execvpe', autospec=True)
    )

    rc = wprs.main(['desktop-session'])
    self.assertEqual(rc, 0)
    self.assertEqual(
        mock_dmabuf.mock_calls,
        [mock.call(os.path.join(self.runtime_dir, 'wprsd-ctrl.sock'))],
    )
    self.assertEqual(len(mock_exec.mock_calls), 1)
    exec_file, exec_argv, exec_env = mock_exec.mock_calls[0].args
    self.assertEqual(exec_file, 'dbus-run-session')
    self.assertEqual(exec_argv, ['dbus-run-session', '--', 'labwc'])
    self.assertEqual(exec_env['WAYLAND_DISPLAY'], 'wprs-3')
    self.assertEqual(exec_env['XDG_SESSION_TYPE'], 'wayland')
    self.assertEqual(exec_env['WLR_BACKENDS'], 'wayland')
    self.assertEqual(exec_env['WLR_WL_OUTPUTS'], '2')
    self.assertNotIn('DISPLAY', exec_env)
    self.assertNotIn('WAYLAND_SOCKET', exec_env)
    self.assertNotIn('WLR_RENDERER', exec_env)
    self.assertNotIn('LIBGL_ALWAYS_SOFTWARE', exec_env)

    # CLI overrides take precedence over env, software fallback sets pixman,
    # and niri with outputs > 1 warns to stderr.
    mock_exec.reset_mock()
    mock_dmabuf.return_value = False
    stderr_buf = io.StringIO()
    self.enter_context(mock.patch.object(sys, 'stderr', stderr_buf))

    rc_niri = wprs.main([
        'desktop-session',
        '--de=niri',
        '--outputs=2',
        '--wayland-display=wprs-9',
    ])
    self.assertEqual(rc_niri, 0)
    self.assertIn('winit output', stderr_buf.getvalue())
    _, niri_argv, niri_env = mock_exec.mock_calls[0].args
    self.assertEqual(niri_argv, ['dbus-run-session', '--', 'niri'])
    self.assertEqual(niri_env['WAYLAND_DISPLAY'], 'wprs-9')
    self.assertEqual(niri_env['WLR_RENDERER'], 'pixman')
    self.assertEqual(niri_env['LIBGL_ALWAYS_SOFTWARE'], '1')

    # Invalid WPRS_DESKTOP_OUTPUTS env fails loudly.
    self.enter_context(
        mock.patch.dict(os.environ, {'WPRS_DESKTOP_OUTPUTS': '0'})
    )
    with self.assertRaisesRegex(
        ValueError, re.escape('Invalid WPRS_DESKTOP_OUTPUTS')
    ):
      wprs.run_desktop_session(self.parse_args(['desktop-session']))

  def test_run_desktop_starts_wprsc_with_fullscreen_and_invokes_ssh_bootstrap(
      self,
  ) -> None:
    dest_hash = 'de5c70ab12345678' * 4
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value=dest_hash,
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'ssh_keepalive_args', autospec=True, return_value=()
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'has_systemd_user', autospec=True, return_value=False
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'check_ssh_tunnel', autospec=True, return_value=True
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'prepare_remote_attach',
            autospec=True,
            return_value='/run/user/1000',
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'forward_sockets', autospec=True
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'query_capabilities',
            autospec=True,
            return_value=wprs.Capabilities(xwayland=False),
        )
    )
    events: list[str] = []
    wprsc_proc = mock.create_autospec(subprocess.Popen, instance=True)
    wprsc_proc.pid = 7101

    def fake_popen(cmd: list[str], **_kwargs: object) -> Any:
      events.append(f'popen:{cmd[0]}')
      return wprsc_proc

    mock_popen = self.enter_context(
        mock.patch.object(
            subprocess, 'Popen', autospec=True, side_effect=fake_popen
        )
    )

    def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
      events.append(f'run:{cmd[0]}')
      return subprocess.CompletedProcess(args=cmd, returncode=0)

    mock_run = self.enter_context(
        mock.patch.object(subprocess, 'run', autospec=True, side_effect=fake_run)
    )

    rc = wprs.main([
        '--audio-forwarding=false',
        '--wprsc-args=--no-fullscreen --border-color=red',
        'myhost',
        'desktop',
        '--de=sway',
        '--outputs=2',
        '--fullscreen',
    ])
    self.assertEqual(rc, 0)
    # Attach (wprsc start) must occur BEFORE remote desktop bootstrap.
    self.assertEqual(events, ['popen:wprsc', 'run:ssh'])

    wprsc_cmd = mock_popen.mock_calls[0].args[0]
    self.assertEqual(wprsc_cmd[0], 'wprsc')
    self.assertIn('--fullscreen', wprsc_cmd)
    self.assertEqual(wprsc_cmd.count('--fullscreen'), 1)
    self.assertNotIn('--no-fullscreen', wprsc_cmd)
    self.assertIn('--inhibit-shortcuts', wprsc_cmd)
    self.assertIn('--title-prefix=', wprsc_cmd)
    self.assertIn('--border-color=red', wprsc_cmd)

    ssh_cmd = mock_run.mock_calls[0].args[0]
    self.assertEqual(ssh_cmd[:-1], wprs.ssh_common_args() + ['--', 'myhost'])
    remote_script = ssh_cmd[-1]
    self.assertIn('wprs-desktop.service', remote_script)
    self.assertIn('After=wprsd.service', remote_script)
    self.assertIn('Requires=wprsd.service', remote_script)
    self.assertIn('PartOf=wprsd.service', remote_script)
    self.assertNotIn('Requires=wprsd.socket', remote_script)
    self.assertIn('systemd-run --user', remote_script)
    self.assertIn('setsid', remote_script)
    self.assertIn('sway', remote_script)

  def test_run_desktop_reuses_running_wprsc_and_sends_set_fullscreen(
      self,
  ) -> None:
    dest_hash = 'fe5c70ab12345678' * 4
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value=dest_hash,
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'ssh_keepalive_args', autospec=True, return_value=()
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'check_ssh_tunnel', autospec=True, return_value=True
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'prepare_remote_attach',
            autospec=True,
            return_value='/run/user/1000',
        )
    )
    self.enter_context(mock.patch.object(wprs, 'forward_sockets', autospec=True))
    self.enter_context(
        mock.patch.object(wprs, 'is_session_alive', autospec=True, return_value=True)
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'query_capabilities',
            autospec=True,
            return_value=wprs.Capabilities(xwayland=False),
        )
    )
    mock_start_wprsc = self.enter_context(
        mock.patch.object(wprs, 'start_wprsc', autospec=True)
    )
    mock_ctrl = self.enter_context(
        mock.patch.object(
            wprs,
            '_send_control_request',
            autospec=True,
            return_value='{"enabled":true,"updated_toplevels":1}',
        )
    )
    mock_run_remote = self.enter_context(
        mock.patch.object(
            wprs, 'run_remote_command', autospec=True, return_value=0
        )
    )

    # Seed an existing live wprsc session started without --fullscreen.
    attach_args = self.parse_args(['--audio-forwarding=false', 'myhost', 'attach'])
    wprs_sock = wprs.get_wprs_socket_path(attach_args)
    ctrl_sock = wprs.get_wprs_control_socket_path(attach_args)
    record = wprs.SessionRecord(
        version=1,
        destination='myhost',
        destination_hash=dest_hash,
        supervisor='detached',
        unit_name=None,
        pid=8822,
        log_file=os.path.join(self.state_dir, 'wprsc.log'),
        socket_path=wprs_sock,
        control_socket_path=ctrl_sock,
        wprsc_cmd=[
            'wprsc',
            f'--socket={wprs_sock}',
            f'--control-socket={ctrl_sock}',
        ],
        wprsc_env=wprs.wprsc_env(False),
        ssh_tunnel_args=[],
        started_at='2026-12-09T00:00:00Z',
        transport='ssh',
    )
    wprs.save_session_record(record)

    rc = wprs.main([
        '--audio-forwarding=false',
        'myhost',
        'desktop',
        '--fullscreen',
    ])
    self.assertEqual(rc, 0)
    self.assertEqual(mock_start_wprsc.mock_calls, [])
    self.assertEqual(
        mock_ctrl.mock_calls,
        [
            mock.call(
                ctrl_sock,
                {'cmd': 'set_fullscreen', 'action': 'on'},
                timeout_s=10.0,
            )
        ],
    )
    self.assertEqual(len(mock_run_remote.mock_calls), 1)

    # Explicit --no-fullscreen on reused session sends set_fullscreen off.
    mock_ctrl.reset_mock()
    rc_off = wprs.main([
        '--audio-forwarding=false',
        'myhost',
        'desktop',
        '--no-fullscreen',
    ])
    self.assertEqual(rc_off, 0)
    self.assertEqual(mock_start_wprsc.mock_calls, [])
    self.assertEqual(
        mock_ctrl.mock_calls,
        [
            mock.call(
                ctrl_sock,
                {'cmd': 'set_fullscreen', 'action': 'off'},
                timeout_s=10.0,
            )
        ],
    )

  def test_run_desktop_stop_does_not_attach_or_stop_wprsd(self) -> None:
    self.enter_context(
        mock.patch.object(
            wprs, 'ssh_keepalive_args', autospec=True, return_value=()
        )
    )
    mock_attach = self.enter_context(
        mock.patch.object(wprs, 'attach', autospec=True)
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(args=['ssh'], returncode=0),
        )
    )

    rc = wprs.main(['myhost', 'desktop', '--stop'])
    self.assertEqual(rc, 0)
    self.assertEqual(mock_attach.mock_calls, [])
    self.assertEqual(len(mock_run.mock_calls), 1)
    ssh_cmd = mock_run.mock_calls[0].args[0]
    self.assertEqual(ssh_cmd[:-1], wprs.ssh_common_args() + ['--', 'myhost'])
    stop_script = ssh_cmd[-1]
    self.assertIn('systemctl --user stop wprs-desktop.service', stop_script)
    self.assertIn('systemctl --user reset-failed wprs-desktop.service', stop_script)
    self.assertIn('wprs-desktop.pid', stop_script)
    self.assertNotIn('stop wprsd', stop_script)

  def test_run_desktop_local_executes_without_ssh(self) -> None:
    local_sock = os.path.join(self.runtime_dir, 'wprs.sock')
    with open(local_sock, 'w', encoding='utf-8') as f:
      f.write('')

    self.enter_context(
        mock.patch.object(
            wprs,
            'maybe_start_wprsc',
            autospec=True,
            return_value=wprs.Capabilities(xwayland=False),
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(args=['sh'], returncode=0),
        )
    )

    rc_start = wprs.main(['local', 'desktop', '--de=weston', '--outputs=2'])
    self.assertEqual(rc_start, 0)
    rc_stop = wprs.main(['local', 'desktop', '--stop'])
    self.assertEqual(rc_stop, 0)

    self.assertEqual(len(mock_run.mock_calls), 2)
    start_cmd = mock_run.mock_calls[0].args[0]
    stop_cmd = mock_run.mock_calls[1].args[0]
    self.assertEqual(start_cmd[0], 'sh')
    self.assertEqual(stop_cmd[0], 'sh')
    self.assertNotIn('ssh', start_cmd)
    self.assertNotIn('ssh', stop_cmd)

  def test_posix_bootstrap_path_a_installed_systemd_unit_reuse_and_restart(
      self,
  ) -> None:
    for shell_name, shell_path in self._available_shells():
      with self.subTest(shell=shell_name):
        sim_dir = self.enter_context(tempfile.TemporaryDirectory())
        state_file = os.path.join(sim_dir, 'active')
        log_file = os.path.join(sim_dir, 'systemctl.log')
        fake_bin = self._make_fake_bin({
            'systemctl': (
                '#!/bin/sh\n'
                f'echo "$*" >> "{log_file}"\n'
                'case "$*" in\n'
                '  "--user is-system-running") echo degraded; exit 1 ;;\n'
                '  "--user show -p LoadState --value wprs-desktop.service") echo loaded ;;\n'
                '  "--user show -p Transient --value wprs-desktop.service") echo no ;;\n'
                '  "--user show -p SubState --value wprs-desktop.service") echo running ;;\n'
                '  "--user show -p ActiveState --value wprs-desktop.service")\n'
                f'    [ -f "{state_file}" ] && echo active || echo inactive ;;\n'
                '  "--user start wprs-desktop.service"|"--user restart wprs-desktop.service")\n'
                f'    : > "{state_file}"; exit 0 ;;\n'
                '  "--user stop wprs-desktop.service")\n'
                f'    rm -f "{state_file}"; exit 0 ;;\n'
                '  "--user reset-failed wprs-desktop.service") exit 0 ;;\n'
                'esac\n'
                'exit 0\n'
            ),
        })
        env = {
            'PATH': f'{fake_bin}:{os.environ["PATH"]}',
            'XDG_RUNTIME_DIR': sim_dir,
        }

        def run_start(
            de: str,
            de_explicit: bool,
            outputs: int,
            outputs_explicit: bool,
        ) -> subprocess.CompletedProcess[str]:
          cmd = wprs._build_remote_desktop_start_cmd(
              de,
              de_explicit=de_explicit,
              outputs=outputs,
              outputs_explicit=outputs_explicit,
              wayland_display='wprs-0',
          )
          return subprocess.run(
              [shell_path, *cmd[1:]],
              env=env,
              check=True,
              capture_output=True,
              text=True,
          )

        # 1. Fresh start writes 0600 env/active files and starts service.
        p1 = run_start('sway', True, 2, True)
        self.assertIn('Started wprs-desktop.service', p1.stdout)
        env_path = os.path.join(sim_dir, 'wprs-desktop.env')
        active_path = os.path.join(sim_dir, 'wprs-desktop.active')
        self.assertEqual(stat.S_IMODE(os.stat(env_path).st_mode), 0o600)
        with open(env_path, 'r', encoding='utf-8') as f:
          self.assertEqual(
              f.read(),
              (
                  'WAYLAND_DISPLAY=wprs-0\n'
                  'WPRS_DESKTOP_DE=sway\n'
                  'WPRS_DESKTOP_OUTPUTS=2\n'
                  'WPRS_DESKTOP_MIRROR_OUTPUTS=1\n'
              ),
          )

        # 2. Reconnect with defaults reuses running session untouched.
        p2 = run_start('auto', False, 1, False)
        self.assertIn('Reusing active wprs-desktop.service', p2.stdout)
        with open(env_path, 'r', encoding='utf-8') as f:
          self.assertIn('WPRS_DESKTOP_DE=sway', f.read())

        # 3. Explicit --de=labwc restarts and preserves outputs=2.
        p3 = run_start('labwc', True, 1, False)
        self.assertIn('Restarted wprs-desktop.service', p3.stdout)
        with open(active_path, 'r', encoding='utf-8') as f:
          self.assertEqual(
              f.read(),
              (
                  'WAYLAND_DISPLAY=wprs-0\n'
                  'WPRS_DESKTOP_DE=labwc\n'
                  'WPRS_DESKTOP_OUTPUTS=2\n'
                  'WPRS_DESKTOP_MIRROR_OUTPUTS=1\n'
              ),
          )

        # 4. --stop stops wprs-desktop.service and clears active file.
        stop_cmd = wprs._build_remote_desktop_stop_cmd()
        p_stop = subprocess.run(
            [shell_path, *stop_cmd[1:]],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn('Stopped wprs desktop session', p_stop.stdout)
        self.assertFalse(os.path.exists(active_path))
        self.assertFalse(os.path.exists(state_file))

        with open(log_file, 'r', encoding='utf-8') as f:
          calls = f.read().splitlines()

        self.assertIn('--user start wprs-desktop.service', calls)
        self.assertIn('--user restart wprs-desktop.service', calls)
        self.assertIn('--user stop wprs-desktop.service', calls)
        self.assertIn('--user reset-failed wprs-desktop.service', calls)

  def test_posix_bootstrap_path_b_transient_systemd_run_with_and_without_wprs(
      self,
  ) -> None:
    sim_dir = self.enter_context(tempfile.TemporaryDirectory())
    sdrun_log = os.path.join(sim_dir, 'systemd-run.log')
    fake_bin_no_wprs = self._make_fake_bin({
        'wprs': '#!/bin/sh\nexit 2\n',
        'systemctl': (
            '#!/bin/sh\n'
            'case "$*" in\n'
            '  "--user is-system-running") echo running ;;\n'
            '  "--user show -p LoadState --value wprs-desktop.service") echo not-found ;;\n'
            '  "--user show -p Transient --value wprs-desktop.service") echo no ;;\n'
            '  "--user show -p LoadState --value wprsd.service") echo loaded ;;\n'
            '  "--user show -p SubState --value wprs-desktop.service") echo running ;;\n'
            '  "--user show -p ActiveState --value wprs-desktop.service") echo inactive ;;\n'
            'esac\n'
            'exit 0\n'
        ),
        'systemd-run': (
            '#!/bin/sh\n'
            f'printf "%s\\n" "$@" > "{sdrun_log}"\n'
            'exit 0\n'
        ),
    })

    # Minimal host without `wprs` on PATH -> falls back to inline POSIX runner.
    cmd = wprs._build_remote_desktop_start_cmd(
        'gnome',
        de_explicit=True,
        outputs=2,
        outputs_explicit=True,
        wayland_display='wprs-0',
    )
    proc = subprocess.run(
        cmd,
        env={'PATH': f'{fake_bin_no_wprs}:/usr/bin:/bin', 'XDG_RUNTIME_DIR': sim_dir},
        check=True,
        capture_output=True,
        text=True,
    )
    self.assertIn('Started transient wprs-desktop.service', proc.stdout)
    with open(sdrun_log, 'r', encoding='utf-8') as f:
      sdrun_args = f.read().splitlines()

    self.assertIn('--user', sdrun_args)
    self.assertIn('--unit=wprs-desktop.service', sdrun_args)
    self.assertIn('--property=CollectMode=inactive-or-failed', sdrun_args)
    self.assertIn('--property=After=wprsd.service', sdrun_args)
    self.assertIn('--property=Requires=wprsd.service', sdrun_args)
    self.assertIn('--property=PartOf=wprsd.service', sdrun_args)
    self.assertNotIn('--property=Requires=wprsd.socket', sdrun_args)
    self.assertIn('--property=Restart=on-failure', sdrun_args)
    self.assertIn('--property=RestartSec=2', sdrun_args)
    self.assertIn('--property=Slice=session.slice', sdrun_args)
    self.assertIn('--setenv=WPRS_DESKTOP_DE=gnome', sdrun_args)
    self.assertIn('--setenv=WPRS_DESKTOP_OUTPUTS=2', sdrun_args)
    sep_idx = sdrun_args.index('--')
    self.assertEqual(sdrun_args[sep_idx + 1 : sep_idx + 3], ['sh', '-c'])

    # Host with `wprs` on PATH -> transient unit runs `wprs desktop-session`.
    fake_wprs_bin = self._make_fake_bin({'wprs': '#!/bin/sh\nexit 0\n'})
    subprocess.run(
        cmd,
        env={
            'PATH': f'{fake_wprs_bin}:{fake_bin_no_wprs}:/usr/bin:/bin',
            'XDG_RUNTIME_DIR': sim_dir,
        },
        check=True,
        capture_output=True,
        text=True,
    )
    with open(sdrun_log, 'r', encoding='utf-8') as f:
      sdrun_wprs_args = f.read().splitlines()

    sep_idx2 = sdrun_wprs_args.index('--')
    self.assertEqual(
        sdrun_wprs_args[sep_idx2 + 1 :],
        [os.path.join(fake_wprs_bin, 'wprs'), 'desktop-session'],
    )

  def test_posix_bootstrap_path_c_detached_inline_launch_reuse_and_stop(
      self,
  ) -> None:
    sim_dir = self.enter_context(tempfile.TemporaryDirectory())
    capture_file = os.path.join(sim_dir, 'launched.txt')
    # Live mock wprsd-ctrl.sock reporting dmabuf=off so inline fallback picks
    # software rendering deterministically even on GPU hosts.
    ctrl_sock = os.path.join(sim_dir, 'wprsd-ctrl.sock')
    self._start_mock_wprsd_ctrl_server(
        ctrl_sock,
        {'dmabuf_mode': 'off', 'dmabuf_backend': 'disabled'},
    )
    fake_bin = self._make_fake_bin({
        'wprs': '#!/bin/sh\nexit 2\n',
        'systemctl': '#!/bin/sh\necho offline\nexit 1\n',
        'dbus-run-session': (
            '#!/bin/sh\n'
            f'printf "ARGV=%s\\nDISPLAY=%s\\nWAYLAND_DISPLAY=%s\\n'
            'WLR_RENDERER=%s\\nLIBGL_ALWAYS_SOFTWARE=%s\\n'
            'WLR_BACKENDS=%s\\nWLR_WL_OUTPUTS=%s\\n"'
            f' "$*" "${{DISPLAY-UNSET}}" "$WAYLAND_DISPLAY"'
            f' "${{WLR_RENDERER-UNSET}}" "${{LIBGL_ALWAYS_SOFTWARE-UNSET}}"'
            f' "${{WLR_BACKENDS-UNSET}}" "${{WLR_WL_OUTPUTS-UNSET}}"'
            f' > "{capture_file}"\n'
            'exec sleep 30\n'
        ),
        'sway': '#!/bin/sh\nexit 0\n',
    })
    py_bin_dir = os.path.dirname(sys.executable)
    test_env = {
        'PATH': f'{fake_bin}:{py_bin_dir}:/usr/bin:/bin',
        'XDG_RUNTIME_DIR': sim_dir,
        'DISPLAY': ':0',
    }
    pid_path = os.path.join(sim_dir, 'wprs-desktop.pid')

    def cleanup_detached() -> None:
      if os.path.isfile(pid_path):
        with open(pid_path, 'r', encoding='utf-8') as f:
          raw = f.read().strip()

        if raw.isdigit():
          pid = int(raw)
          try:
            os.killpg(pid, signal.SIGKILL)
          except OSError:
            try:
              os.kill(pid, signal.SIGKILL)
            except OSError:
              pass

    self.addCleanup(cleanup_detached)

    def wait_for_nonempty_file(path: str, timeout_s: float = 5.0) -> str:
      deadline = time.monotonic() + timeout_s
      while time.monotonic() < deadline:
        if os.path.isfile(path):
          with open(path, 'r', encoding='utf-8') as f:
            content = f.read()

          if content:
            return content

        time.sleep(0.02)

      self.fail(f'Timed out waiting for detached launcher output at {path!r}.')

    start_cmd = wprs._build_remote_desktop_start_cmd(
        'sway',
        de_explicit=True,
        outputs=2,
        outputs_explicit=True,
        wayland_display='wprs-0',
    )
    p_start = subprocess.run(
        start_cmd,
        env=test_env,
        check=True,
        capture_output=True,
        text=True,
    )
    self.assertIn('Started detached wprs desktop session', p_start.stdout)
    self.assertTrue(os.path.isfile(pid_path))
    self.assertEqual(stat.S_IMODE(os.stat(pid_path).st_mode), 0o600)
    with open(pid_path, 'r', encoding='utf-8') as f:
      first_pid = int(f.read().strip())

    self.assertTrue(wprs.is_pid_alive(first_pid))
    launched = wait_for_nonempty_file(capture_file)

    self.assertIn('ARGV=-- sway\n', launched)
    self.assertIn('DISPLAY=UNSET\n', launched)
    self.assertIn('WAYLAND_DISPLAY=wprs-0\n', launched)
    self.assertIn('WLR_RENDERER=pixman\n', launched)
    self.assertIn('LIBGL_ALWAYS_SOFTWARE=1\n', launched)
    self.assertIn('WLR_BACKENDS=wayland\n', launched)
    self.assertIn('WLR_WL_OUTPUTS=2\n', launched)

    # Reconnecting with defaults reuses the exact same detached PID.
    reuse_cmd = wprs._build_remote_desktop_start_cmd(
        'auto',
        de_explicit=False,
        outputs=1,
        outputs_explicit=False,
        wayland_display='wprs-0',
    )
    p_reuse = subprocess.run(
        reuse_cmd,
        env=test_env,
        check=True,
        capture_output=True,
        text=True,
    )
    self.assertIn(f'Reusing active detached wprs desktop session (pid={first_pid})', p_reuse.stdout)

    # --stop terminates the detached process group and removes state files.
    p_stop = subprocess.run(
        wprs._build_remote_desktop_stop_cmd(),
        env=test_env,
        check=True,
        capture_output=True,
        text=True,
    )
    self.assertIn('Stopped wprs desktop session', p_stop.stdout)
    self.assertFalse(os.path.exists(pid_path))
    self.assertFalse(os.path.exists(os.path.join(sim_dir, 'wprs-desktop.active')))
    self.assertFalse(wprs.is_pid_alive(first_pid))

    # Hardware DMA-BUF on wprsd-ctrl.sock omits pixman/software env overrides
    # and weston's --use-pixman flag in the inline POSIX fallback.
    gpu_dir = self.enter_context(tempfile.TemporaryDirectory())
    gpu_capture = os.path.join(gpu_dir, 'launched.txt')
    gpu_pid_path = os.path.join(gpu_dir, 'wprs-desktop.pid')
    self._start_mock_wprsd_ctrl_server(
        os.path.join(gpu_dir, 'wprsd-ctrl.sock'),
        {
            'dmabuf_mode': 'auto',
            'dmabuf_backend': 'hardware:/dev/dri/renderD128',
        },
    )
    gpu_bin = self._make_fake_bin({
        'wprs': '#!/bin/sh\nexit 2\n',
        'systemctl': '#!/bin/sh\necho offline\nexit 1\n',
        'dbus-run-session': (
            '#!/bin/sh\n'
            f'printf "ARGV=%s\\nWLR_RENDERER=%s\\nLIBGL_ALWAYS_SOFTWARE=%s\\n"'
            f' "$*" "${{WLR_RENDERER-UNSET}}" "${{LIBGL_ALWAYS_SOFTWARE-UNSET}}"'
            f' > "{gpu_capture}"\n'
            'exec sleep 30\n'
        ),
        'weston': '#!/bin/sh\nexit 0\n',
    })
    gpu_env = {
        'PATH': f'{gpu_bin}:{py_bin_dir}:/usr/bin:/bin',
        'XDG_RUNTIME_DIR': gpu_dir,
        'WLR_RENDERER': 'pixman',
        'LIBGL_ALWAYS_SOFTWARE': '1',
    }
    weston_cmd = wprs._build_remote_desktop_start_cmd(
        'weston',
        de_explicit=True,
        outputs=3,
        outputs_explicit=True,
        wayland_display='wprs-0',
    )
    subprocess.run(
        weston_cmd, env=gpu_env, check=True, capture_output=True, text=True
    )
    self.addCleanup(
        subprocess.run,
        wprs._build_remote_desktop_stop_cmd(),
        env=gpu_env,
        capture_output=True,
        text=True,
    )
    gpu_launched = wait_for_nonempty_file(gpu_capture)

    self.assertIn(
        'ARGV=-- weston --backend=wayland --output-count=3\n', gpu_launched
    )
    self.assertNotIn('--use-pixman', gpu_launched)
    self.assertIn('WLR_RENDERER=UNSET\n', gpu_launched)
    self.assertIn('LIBGL_ALWAYS_SOFTWARE=UNSET\n', gpu_launched)
    subprocess.run(
        wprs._build_remote_desktop_stop_cmd(),
        env=gpu_env,
        check=True,
        capture_output=True,
        text=True,
    )
    self.assertFalse(os.path.exists(gpu_pid_path))

    # Immediate crash in detached mode fails loudly and cleans up pidfile.
    crash_dir = self.enter_context(tempfile.TemporaryDirectory())
    crash_bin = self._make_fake_bin({
        'wprs': '#!/bin/sh\nexit 2\n',
        'systemctl': '#!/bin/sh\necho offline\nexit 1\n',
        'dbus-run-session': '#!/bin/sh\necho boom >&2\nexit 1\n',
        'sway': '#!/bin/sh\nexit 0\n',
    })
    p_crash = subprocess.run(
        start_cmd,
        env={
            'PATH': f'{crash_bin}:{py_bin_dir}:/usr/bin:/bin',
            'XDG_RUNTIME_DIR': crash_dir,
        },
        capture_output=True,
        text=True,
    )
    self.assertNotEqual(p_crash.returncode, 0)
    self.assertIn('exited immediately', p_crash.stderr)
    self.assertFalse(os.path.exists(pid_path))

  def test_systemd_unit_and_packaging_files(self) -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    unit_path = os.path.join(repo_root, 'wprs-desktop.service')
    with open(unit_path, 'r', encoding='utf-8') as f:
      unit_text = f.read()

    for expected_line in (
        '[Unit]',
        'Description=wprs persistent nested Wayland desktop session',
        'Documentation=https://github.com/wayland-transpositor/wprs',
        'Requires=wprsd.service',
        'After=wprsd.service',
        'PartOf=wprsd.service',
        '[Service]',
        'Type=simple',
        'Environment=WAYLAND_DISPLAY=wprs-0',
        'Environment=WPRS_DESKTOP_DE=auto',
        'Environment=WPRS_DESKTOP_OUTPUTS=1',
        'EnvironmentFile=-%E/wprs/desktop.env',
        'EnvironmentFile=-%t/wprs-desktop.env',
        'ExecStart=/usr/bin/wprs desktop-session',
        'Restart=on-failure',
        'RestartSec=2',
        'Slice=session.slice',
        '[Install]',
        'WantedBy=default.target',
    ):
      self.assertIn(expected_line, unit_text)

    self.assertNotIn('Requires=wprsd.socket', unit_text)

    xwayland_unit_path = os.path.join(repo_root, 'xwayland-xdg-shell.service')
    with open(xwayland_unit_path, 'r', encoding='utf-8') as f:
      xwayland_unit_text = f.read()

    self.assertIn(
        'ExecStart=/usr/bin/xwayland-xdg-shell --auto-reconnect\n',
        xwayland_unit_text,
    )
    self.assertNotIn('--display 100', xwayland_unit_text)

    shadow_unit_path = os.path.join(repo_root, 'wprs-shadow.service')
    with open(shadow_unit_path, 'r', encoding='utf-8') as f:
      shadow_unit_text = f.read()

    for expected_line in (
        '[Unit]',
        'Description=wprs live desktop session shadowing bridge',
        'Documentation=https://github.com/wayland-transpositor/wprs',
        'Requires=wprsd.service',
        'After=graphical-session.target dbus.socket wprsd.service',
        'PartOf=graphical-session.target wprsd.service',
        'Wants=dbus.socket',
        '[Service]',
        'Type=notify',
        'Environment=WAYLAND_DISPLAY=wprs-0',
        'Environment="RUST_BACKTRACE=1"',
        'EnvironmentFile=-%E/wprs/shadow.env',
        'EnvironmentFile=-%t/wprs-shadow.env',
        'ExecStart=/usr/bin/wprs-shadow --no-interactive',
        'WatchdogSec=30',
        'Restart=on-failure',
        'RestartSec=2',
        'Slice=app.slice',
        '[Install]',
        'WantedBy=graphical-session.target',
    ):
      self.assertIn(expected_line, shadow_unit_text)

    self.assertNotIn('wprsd.socket', shadow_unit_text)

    if shutil.which('systemd-analyze') is not None:
      true_bin = shutil.which('true') or '/bin/true'
      with tempfile.TemporaryDirectory() as verify_dir:
        wprs_script = os.path.join(repo_root, 'wprs')
        staged_units = []
        for name, replacements in (
            (
                'wprs-desktop.service',
                [('ExecStart=/usr/bin/wprs ', f'ExecStart={wprs_script} ')],
            ),
            (
                'wprs-shadow.service',
                [('ExecStart=/usr/bin/wprs-shadow ', f'ExecStart={true_bin} ')],
            ),
            (
                'wprsd.service',
                [('ExecStart=/usr/bin/wprsd', f'ExecStart={true_bin}')],
            ),
            (
                'xwayland-xdg-shell.service',
                [(
                    'ExecStart=/usr/bin/xwayland-xdg-shell',
                    f'ExecStart={true_bin}',
                )],
            ),
            ('wprsd.socket', []),
        ):
          with open(
              os.path.join(repo_root, name), 'r', encoding='utf-8'
          ) as src_f:
            text = src_f.read()

          for old, new in replacements:
            self.assertIn(old, text)
            text = text.replace(old, new, 1)

          staged_path = os.path.join(verify_dir, name)
          with open(staged_path, 'w', encoding='utf-8') as dst_f:
            dst_f.write(text)

          staged_units.append(staged_path)

        verify = subprocess.run(
            ['systemd-analyze', '--user', 'verify', *staged_units],
            capture_output=True,
            text=True,
        )
        self.assertEqual(
            verify.returncode,
            0,
            f'systemd-analyze verify failed: {verify.stderr or verify.stdout}',
        )

    with open(os.path.join(repo_root, 'PKGBUILD'), 'r', encoding='utf-8') as f:
      pkgbuild_text = f.read()
      self.assertIn(
          'install -Dm644 wprs-desktop.service'
          ' "$pkgdir/usr/lib/systemd/user/wprs-desktop.service"',
          pkgbuild_text,
      )
      self.assertIn(
          'install -Dm755 target/release-lto/wprs-shadow'
          ' "$pkgdir/usr/bin/wprs-shadow"',
          pkgbuild_text,
      )
      self.assertIn(
          'install -Dm644 wprs-shadow.service'
          ' "$pkgdir/usr/lib/systemd/user/wprs-shadow.service"',
          pkgbuild_text,
      )
      self.assertIn(
          'install -Dm755 wprs-portable-session'
          ' "$pkgdir/usr/bin/wprs-portable-session"',
          pkgbuild_text,
      )
      self.assertIn(
          'install -Dm644 wprs-portable.desktop'
          ' "$pkgdir/usr/share/wayland-sessions/wprs-portable.desktop"',
          pkgbuild_text,
      )

    with open(
        os.path.join(repo_root, 'debian', 'install'), 'r', encoding='utf-8'
    ) as f:
      deb_install = f.read()
      self.assertIn('wprs-desktop.service usr/lib/systemd/user', deb_install)
      self.assertIn('target/release-lto/wprs-shadow usr/bin', deb_install)
      self.assertIn('wprs-shadow.service usr/lib/systemd/user', deb_install)
      self.assertIn('wprs-portable-session usr/bin', deb_install)
      self.assertIn(
          'wprs-portable.desktop usr/share/wayland-sessions', deb_install
      )

    wrapper_path = os.path.join(repo_root, 'wprs-portable-session')
    self.assertTrue(os.access(wrapper_path, os.X_OK))
    with open(wrapper_path, 'r', encoding='utf-8') as f:
      wrapper_text = f.read()
      self.assertIn('exec /usr/bin/wprs portable-session "$@"', wrapper_text)

    desktop_entry_path = os.path.join(repo_root, 'wprs-portable.desktop')
    with open(desktop_entry_path, 'r', encoding='utf-8') as f:
      desktop_entry_text = f.read()
      self.assertIn('Exec=/usr/bin/wprs-portable-session', desktop_entry_text)
      self.assertIn('TryExec=labwc', desktop_entry_text)
      self.assertIn('Type=Application', desktop_entry_text)

    if shutil.which('desktop-file-validate') is not None:
      dfv = subprocess.run(
          ['desktop-file-validate', desktop_entry_path],
          capture_output=True,
          text=True,
      )
      self.assertEqual(
          dfv.returncode,
          0,
          f'desktop-file-validate failed: {dfv.stderr or dfv.stdout}',
      )

    with open(
        os.path.join(repo_root, 'debian', '50-wprsd.preset'),
        'r',
        encoding='utf-8',
    ) as f:
      preset_text = f.read()
      self.assertIn('disable wprs-desktop.service', preset_text)
      self.assertNotIn('enable wprs-desktop.service', preset_text)
      self.assertIn('disable wprs-shadow.service', preset_text)
      self.assertNotIn('enable wprs-shadow.service', preset_text)

  def test_run_and_attach_reuse_active_desktop_wprsc_without_restarting(
      self,
  ) -> None:
    dest_hash = 'a' * 64
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value=dest_hash,
        )
    )
    desktop_args = self.parse_args(
        ['--audio-forwarding=false', 'desktop', 'myhost', '--fullscreen']
    )
    desktop_cmd = [
        desktop_args.wprsc_path,
        '--inhibit-shortcuts',
        '--fullscreen',
        '--title-prefix=',
        f'--socket={wprs.get_wprs_socket_path(desktop_args)}',
        f'--control-socket={wprs.get_wprs_control_socket_path(desktop_args)}',
    ]
    wprs.save_session_record(
        wprs.SessionRecord(
            version=1,
            destination='myhost',
            destination_hash=dest_hash,
            supervisor='detached',
            unit_name=None,
            pid=os.getpid(),
            log_file='/tmp/w.log',
            socket_path=wprs.get_wprs_socket_path(desktop_args),
            control_socket_path=wprs.get_wprs_control_socket_path(desktop_args),
            wprsc_cmd=desktop_cmd,
            wprsc_env=wprs.wprsc_env(False),
            ssh_tunnel_args=[],
            started_at='2026-01-01T00:00:00Z',
            transport='ssh',
        )
    )
    mock_stop = self.enter_context(
        mock.patch.object(wprs, 'stop_wprsc', autospec=True)
    )
    mock_start = self.enter_context(
        mock.patch.object(
            wprs,
            'start_wprsc',
            autospec=True,
            side_effect=lambda a, cmd, wd, **kw: wprs.SessionRecord(
                version=1,
                destination='myhost',
                destination_hash=dest_hash,
                supervisor='detached',
                unit_name=None,
                pid=os.getpid(),
                log_file='/tmp/w.log',
                socket_path=wprs.get_wprs_socket_path(a),
                control_socket_path=wprs.get_wprs_control_socket_path(a),
                wprsc_cmd=list(cmd),
                wprsc_env=wprs.wprsc_env(wd),
                ssh_tunnel_args=[],
                started_at='2026-01-01T00:00:00Z',
                transport='ssh',
            ),
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'query_capabilities',
            autospec=True,
            return_value=wprs.Capabilities(xwayland=True),
        )
    )

    run_args = self.parse_args(
        ['--audio-forwarding=false', 'run', 'myhost', 'foot']
    )
    wprs.maybe_start_wprsc(run_args)
    attach_args = self.parse_args(
        ['--audio-forwarding=false', 'attach', 'myhost']
    )
    wprs.maybe_start_wprsc(attach_args)
    self.assertEqual(mock_stop.mock_calls, [])
    self.assertEqual(mock_start.mock_calls, [])

    # Explicit conflicting --no-fullscreen in --wprsc-args still restarts.
    conflicting_args = self.parse_args([
        '--audio-forwarding=false',
        '--wprsc-args=--no-fullscreen',
        'run',
        'myhost',
        'foot',
    ])
    wprs.maybe_start_wprsc(conflicting_args)
    self.assertEqual(len(mock_stop.mock_calls), 1)
    self.assertEqual(len(mock_start.mock_calls), 1)

  def test_remote_desktop_start_stops_activating_auto_restart_transient_unit(
      self,
  ) -> None:
    # Path B: crash-looping transient unit (ActiveState=activating) must be
    # stopped before systemd-run and launched with CollectMode=inactive-or-failed.
    sim_dir = self.enter_context(tempfile.TemporaryDirectory())
    calls_log = os.path.join(sim_dir, 'calls.log')
    fake_bin = self._make_fake_bin({
        'systemctl': (
            '#!/bin/sh\n'
            f'echo "systemctl $*" >> "{calls_log}"\n'
            'case "$*" in\n'
            '  "--user is-system-running") echo running ;;\n'
            '  "--user show -p LoadState --value wprs-desktop.service") echo loaded ;;\n'
            '  "--user show -p Transient --value wprs-desktop.service") echo yes ;;\n'
            '  "--user show -p ActiveState --value wprs-desktop.service") echo activating ;;\n'
            '  "--user show -p LoadState --value wprsd.service") echo loaded ;;\n'
            '  "--user show -p SubState --value wprs-desktop.service") echo running ;;\n'
            'esac\n'
            'exit 0\n'
        ),
        'systemd-run': (
            '#!/bin/sh\n'
            f'echo "systemd-run $*" >> "{calls_log}"\n'
            'exit 0\n'
        ),
    })
    env = {'PATH': f'{fake_bin}:/usr/bin:/bin', 'XDG_RUNTIME_DIR': sim_dir}
    cmd = wprs._build_remote_desktop_start_cmd(
        'sway',
        de_explicit=True,
        outputs=1,
        outputs_explicit=False,
        wayland_display='wprs-0',
    )
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    self.assertEqual(res.returncode, 0, res.stderr)
    with open(calls_log, 'r', encoding='utf-8') as f:
      log_text = f.read()

    self.assertIn('systemctl --user stop wprs-desktop.service', log_text)
    self.assertIn('--property=CollectMode=inactive-or-failed', log_text)
    self.assertIn('--property=Requires=wprsd.service', log_text)
    self.assertIn('--property=PartOf=wprsd.service', log_text)

    # Stop script also treats ActiveState=activating as live and reports stop.
    stop_res = subprocess.run(
        wprs._build_remote_desktop_stop_cmd(),
        env=env,
        capture_output=True,
        text=True,
    )
    self.assertEqual(stop_res.returncode, 0, stop_res.stderr)
    self.assertIn('Stopped wprs desktop session', stop_res.stdout)

    # Path A: installed unit in ActiveState=activating is restarted, not started.
    sim_dir_a = self.enter_context(tempfile.TemporaryDirectory())
    calls_log_a = os.path.join(sim_dir_a, 'calls.log')
    fake_bin_a = self._make_fake_bin({
        'systemctl': (
            '#!/bin/sh\n'
            f'echo "systemctl $*" >> "{calls_log_a}"\n'
            'case "$*" in\n'
            '  "--user is-system-running") echo running ;;\n'
            '  "--user show -p LoadState --value wprs-desktop.service") echo loaded ;;\n'
            '  "--user show -p Transient --value wprs-desktop.service") echo no ;;\n'
            '  "--user show -p ActiveState --value wprs-desktop.service") echo activating ;;\n'
            '  "--user show -p SubState --value wprs-desktop.service") echo running ;;\n'
            'esac\n'
            'exit 0\n'
        ),
    })
    res_a = subprocess.run(
        cmd,
        env={'PATH': f'{fake_bin_a}:/usr/bin:/bin', 'XDG_RUNTIME_DIR': sim_dir_a},
        capture_output=True,
        text=True,
    )
    self.assertEqual(res_a.returncode, 0, res_a.stderr)
    self.assertIn('Restarted wprs-desktop.service', res_a.stdout)
    with open(calls_log_a, 'r', encoding='utf-8') as f:
      log_text_a = f.read()

    self.assertIn('systemctl --user restart wprs-desktop.service', log_text_a)

  def test_remote_desktop_start_resolves_auto_de_and_reuses_explicit_matching_de(
      self,
  ) -> None:
    sim_dir = self.enter_context(tempfile.TemporaryDirectory())
    state_file = os.path.join(sim_dir, 'active')
    log_file = os.path.join(sim_dir, 'systemctl.log')
    fake_bin = self._make_fake_bin({
        'sway': '#!/bin/sh\nexit 0\n',
        'systemctl': (
            '#!/bin/sh\n'
            f'echo "$*" >> "{log_file}"\n'
            'case "$*" in\n'
            '  "--user is-system-running") echo running ;;\n'
            '  "--user show -p LoadState --value wprs-desktop.service") echo loaded ;;\n'
            '  "--user show -p Transient --value wprs-desktop.service") echo no ;;\n'
            '  "--user show -p SubState --value wprs-desktop.service") echo running ;;\n'
            '  "--user show -p ActiveState --value wprs-desktop.service")\n'
            f'    [ -f "{state_file}" ] && echo active || echo inactive ;;\n'
            '  "--user start wprs-desktop.service"|"--user restart wprs-desktop.service")\n'
            f'    : > "{state_file}"; exit 0 ;;\n'
            'esac\n'
            'exit 0\n'
        ),
    })
    env = {'PATH': f'{fake_bin}:/usr/bin:/bin', 'XDG_RUNTIME_DIR': sim_dir}

    p1 = subprocess.run(
        wprs._build_remote_desktop_start_cmd(
            'auto',
            de_explicit=False,
            outputs=1,
            outputs_explicit=False,
            wayland_display='wprs-0',
        ),
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    self.assertIn('Started wprs-desktop.service (de=sway,', p1.stdout)
    with open(
        os.path.join(sim_dir, 'wprs-desktop.active'), 'r', encoding='utf-8'
    ) as f:
      self.assertIn('WPRS_DESKTOP_DE=sway\n', f.read())

    # Explicitly asking for --de=sway reuses instead of restarting.
    p2 = subprocess.run(
        wprs._build_remote_desktop_start_cmd(
            'sway',
            de_explicit=True,
            outputs=1,
            outputs_explicit=False,
            wayland_display='wprs-0',
        ),
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    self.assertIn('Reusing active wprs-desktop.service', p2.stdout)
    with open(log_file, 'r', encoding='utf-8') as f:
      self.assertNotIn('--user restart wprs-desktop.service', f.read())

  def test_remote_desktop_start_warns_when_linger_disabled_and_preserves_env_keys(
      self,
  ) -> None:
    sim_dir = self.enter_context(tempfile.TemporaryDirectory())
    env_path = os.path.join(sim_dir, 'wprs-desktop.env')
    with open(env_path, 'w', encoding='utf-8') as f:
      f.write(
          'WPRS_DESKTOP_MIRROR_OUTPUTS=1\n'
          'CUSTOM_USER_KEY=keep_me\n'
          'WPRS_DESKTOP_DE=weston\n'
      )

    fake_bin = self._make_fake_bin({
        'loginctl': '#!/bin/sh\necho no\n',
        'systemctl': (
            '#!/bin/sh\n'
            'case "$*" in\n'
            '  "--user is-system-running") echo running ;;\n'
            '  "--user show -p LoadState --value wprs-desktop.service") echo loaded ;;\n'
            '  "--user show -p Transient --value wprs-desktop.service") echo no ;;\n'
            '  "--user show -p ActiveState --value wprs-desktop.service") echo inactive ;;\n'
            '  "--user show -p SubState --value wprs-desktop.service") echo running ;;\n'
            'esac\n'
            'exit 0\n'
        ),
    })
    res = subprocess.run(
        wprs._build_remote_desktop_start_cmd(
            'sway',
            de_explicit=True,
            outputs=2,
            outputs_explicit=True,
            wayland_display='wprs-0',
        ),
        env={'PATH': f'{fake_bin}:/usr/bin:/bin', 'XDG_RUNTIME_DIR': sim_dir},
        check=True,
        capture_output=True,
        text=True,
    )
    self.assertIn('Linger=no', res.stderr)
    self.assertIn('loginctl enable-linger', res.stderr)
    with open(env_path, 'r', encoding='utf-8') as f:
      env_lines = f.read().splitlines()

    self.assertIn('WPRS_DESKTOP_MIRROR_OUTPUTS=1', env_lines)
    self.assertIn('CUSTOM_USER_KEY=keep_me', env_lines)
    self.assertIn('WPRS_DESKTOP_DE=sway', env_lines)
    self.assertIn('WPRS_DESKTOP_OUTPUTS=2', env_lines)
    self.assertNotIn('WPRS_DESKTOP_DE=weston', env_lines)
    self.assertEqual(stat.S_IMODE(os.stat(env_path).st_mode), 0o600)

  def test_multi_user_web_systemd_pam_and_sysusers_files(self) -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    with open(
        os.path.join(repo_root, 'wprs-web-session.socket'),
        'r',
        encoding='utf-8',
    ) as f:
      socket_text = f.read()

    for expected_line in (
        'ListenStream=/run/wprs-web-session/session.sock',
        'SocketUser=root',
        'SocketGroup=wprs-web',
        'SocketMode=0660',
        'RemoveOnStop=yes',
        'WantedBy=sockets.target',
    ):
      self.assertIn(expected_line, socket_text)

    with open(
        os.path.join(repo_root, 'wprs-web-session.service'),
        'r',
        encoding='utf-8',
    ) as f:
      session_svc_text = f.read()

    for expected_line in (
        'Requires=wprs-web-session.socket',
        'After=wprs-web-session.socket',
        'User=root',
        'ExecStart=/usr/bin/wprs-web-session $WPRS_WEB_SESSION_ARGS',
        'TimeoutStopSec=30',
        'NoNewPrivileges=no',
        'ProtectHome=no',
        'PrivateTmp=no',
        'ProtectKernelModules=yes',
        'ProtectKernelLogs=yes',
        'ProtectClock=yes',
        'ProtectHostname=yes',
        'RestrictRealtime=yes',
        'SystemCallArchitectures=native',
    ):
      self.assertIn(expected_line, session_svc_text)

    self.assertNotIn('PrivateTmp=yes', session_svc_text)

    with open(
        os.path.join(repo_root, 'wprs-web-proxy-system.service'),
        'r',
        encoding='utf-8',
    ) as f:
      proxy_svc_text = f.read()

    for expected_line in (
        'User=wprs-web',
        'Group=wprs-web',
        'Requires=wprs-web-session.socket',
        'After=network-online.target wprs-web-session.socket',
        (
            'ExecStart=/usr/bin/wprs-web-proxy --multi-user'
            ' --session-socket /run/wprs-web-session/session.sock'
            ' $WPRS_WEB_PROXY_ARGS'
        ),
        'LimitNOFILE=65536',
        'TasksMax=256',
        'MemoryMax=512M',
        'NoNewPrivileges=yes',
        'PrivateTmp=yes',
        'ProtectSystem=strict',
        'ProtectHome=yes',
        'ProtectKernelLogs=yes',
        'ProtectClock=yes',
        'ProtectHostname=yes',
        'RestrictAddressFamilies=AF_INET AF_INET6 AF_UNIX',
        'RestrictNamespaces=yes',
        'SystemCallArchitectures=native',
        'CapabilityBoundingSet=',
        'AmbientCapabilities=',
        'MemoryDenyWriteExecute=yes',
    ):
      self.assertIn(expected_line, proxy_svc_text)

    with open(
        os.path.join(repo_root, 'wprs-web.pam'), 'r', encoding='utf-8'
    ) as f:
      pam_text = f.read()

    self.assertIn('pam_unix.so', pam_text)
    self.assertIn('pam_loginuid.so', pam_text)
    self.assertIn('pam_systemd.so', pam_text)
    self.assertLess(
        pam_text.index('pam_loginuid.so'),
        pam_text.index('pam_systemd.so'),
    )

    with open(
        os.path.join(repo_root, 'wprs-web.sysusers'), 'r', encoding='utf-8'
    ) as f:
      sysusers_text = f.read()

    self.assertIn('u wprs-web - "wprs unprivileged web proxy"', sysusers_text)

    # Orphaned preset file must not be re-introduced.
    self.assertFalse(
        os.path.exists(os.path.join(repo_root, 'debian', '50-wprs-web.preset'))
    )

    if shutil.which('systemd-analyze') is not None:
      true_bin = shutil.which('true') or '/bin/true'
      with tempfile.TemporaryDirectory() as verify_dir:
        staged_units = []
        for name, replacements in (
            ('wprs-web-session.socket', []),
            (
                'wprs-web-session.service',
                [
                    (
                        'ExecStart=/usr/bin/wprs-web-session ',
                        f'ExecStart={true_bin} ',
                    )
                ],
            ),
            (
                'wprs-web-proxy-system.service',
                [
                    (
                        'ExecStart=/usr/bin/wprs-web-proxy ',
                        f'ExecStart={true_bin} ',
                    )
                ],
            ),
        ):
          with open(
              os.path.join(repo_root, name), 'r', encoding='utf-8'
          ) as src_f:
            text = src_f.read()

          for old, new in replacements:
            self.assertIn(old, text)
            text = text.replace(old, new, 1)

          staged_path = os.path.join(verify_dir, name)
          with open(staged_path, 'w', encoding='utf-8') as dst_f:
            dst_f.write(text)

          staged_units.append(staged_path)

        verify = subprocess.run(
            [
                'systemd-analyze',
                '--recursive-errors=no',
                'verify',
                *staged_units,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            verify.returncode,
            0,
            f'systemd-analyze verify failed: {verify.stderr or verify.stdout}',
        )

  def test_desktop_defaults_fullscreen_empty_title_prefix_and_outputs_auto(
      self,
  ) -> None:
    # Config file title_prefix_hostname must NOT leak into `wprs desktop`,
    # while explicit CLI --title-prefix is honored.
    cfg_dir = self.enter_context(tempfile.TemporaryDirectory())
    cfg_path = os.path.join(cfg_dir, 'wprs.json')
    with open(cfg_path, 'w', encoding='utf-8') as f:
      json.dump({'title_prefix_hostname': True}, f)

    desktop_args = self.parse_args(
        ['--config-file', cfg_path, 'myhost', 'desktop']
    )
    self.assertTrue(desktop_args.fullscreen)
    self.assertEqual(desktop_args.title_prefix, '')
    self.assertFalse(desktop_args.title_prefix_hostname)
    self.assertFalse(desktop_args.title_prefix_fqdn)

    desktop_cli_prefix = self.parse_args([
        '--config-file',
        cfg_path,
        '--title-prefix=work',
        'myhost',
        'desktop',
        '--no-fullscreen',
    ])
    self.assertFalse(desktop_cli_prefix.fullscreen)
    self.assertEqual(desktop_cli_prefix.title_prefix, 'work')

    attach_args = self.parse_args(
        ['--config-file', cfg_path, 'myhost', 'attach']
    )
    self.assertTrue(attach_args.title_prefix_hostname)

    # detect_local_output_count priority: wprsc ctrl socket -> wlr-randr -> DRM -> 1.
    ctrl_dir = self.enter_context(tempfile.TemporaryDirectory())
    ctrl_sock = os.path.join(ctrl_dir, 'wprsc-ctrl.sock')
    self._start_mock_wprsd_ctrl_server(ctrl_sock, {'output_count': 3})
    self.assertEqual(
        wprs.detect_local_output_count(
            ctrl_sock=ctrl_sock,
            drm_sysfs_dir=os.path.join(ctrl_dir, 'missing-drm'),
            which_fn=lambda _name: None,
        ),
        3,
    )

    fake_randr_bin = self._make_fake_bin({
        'wlr-randr': (
            '#!/bin/sh\n'
            'printf \'[{"name":"DP-1","enabled":true},'
            '{"name":"DP-2","enabled":false},'
            '{"name":"HDMI-A-1","enabled":true}]\\n\'\n'
        ),
    })
    self.assertEqual(
        wprs.detect_local_output_count(
            ctrl_sock=os.path.join(ctrl_dir, 'missing.sock'),
            drm_sysfs_dir=os.path.join(ctrl_dir, 'missing-drm'),
            which_fn=lambda name: (
                os.path.join(fake_randr_bin, name)
                if name == 'wlr-randr'
                else None
            ),
        ),
        2,
    )

    drm_dir = self.enter_context(tempfile.TemporaryDirectory())
    for conn_name, status in (
        ('card0-DP-1', 'connected\n'),
        ('card0-DP-2', 'disconnected\n'),
        ('card0-HDMI-A-1', 'connected\n'),
        ('card0-Writeback-1', 'connected\n'),
    ):
      conn_dir = os.path.join(drm_dir, conn_name)
      os.mkdir(conn_dir)
      with open(os.path.join(conn_dir, 'status'), 'w', encoding='utf-8') as f:
        f.write(status)

    self.assertEqual(
        wprs.detect_local_output_count(
            ctrl_sock=None,
            drm_sysfs_dir=drm_dir,
            which_fn=lambda _name: None,
        ),
        2,
    )
    self.assertEqual(
        wprs.detect_local_output_count(
            ctrl_sock=None,
            drm_sysfs_dir=os.path.join(ctrl_dir, 'missing-drm'),
            which_fn=lambda _name: None,
        ),
        1,
    )

    # `wprs myhost desktop --outputs=auto` attaches first, then queries
    # detect_local_output_count with the active control socket and passes the
    # resolved count to the remote start script.
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value='outputsautohash1234',
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'attach',
            autospec=True,
            return_value=wprs.Capabilities(xwayland=False),
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'detect_local_output_count',
            autospec=True,
            return_value=3,
        )
    )
    mock_run_remote = self.enter_context(
        mock.patch.object(
            wprs, 'run_remote_command', autospec=True, return_value=0
        )
    )
    rc = wprs.main(['myhost', 'desktop', '--de=sway', '--outputs=auto'])
    self.assertEqual(rc, 0)
    self.assertEqual(len(mock_run_remote.mock_calls), 1)
    start_cmd = mock_run_remote.mock_calls[0].args[1]
    self.assertEqual(start_cmd[4], 'sway')
    self.assertEqual(start_cmd[6], '3')
    self.assertEqual(start_cmd[7], '1')

  def test_ctl_reattach_and_info_standby_output(self) -> None:
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value='ctlreattachhash1234',
        )
    )
    mock_ctrl = self.enter_context(
        mock.patch.object(
            wprs,
            '_send_control_request',
            autospec=True,
            return_value='{"state":"reattaching"}',
        )
    )
    stdout_buf = io.StringIO()
    self.enter_context(mock.patch.object(sys, 'stdout', stdout_buf))
    rc = wprs.main(['myhost', 'ctl', 'reattach'])
    self.assertEqual(rc, 0)
    self.assertIn('reattach: reattaching', stdout_buf.getvalue())
    self.assertEqual(
        mock_ctrl.mock_calls[0].args[1],
        {'cmd': 'reattach', 'force': True},
    )

    mock_ctrl.reset_mock()
    mock_ctrl.return_value = '{"state":"already_connected"}'
    stdout_buf = io.StringIO()
    self.enter_context(mock.patch.object(sys, 'stdout', stdout_buf))
    rc_no_force = wprs.main(
        ['myhost', 'ctl', 'reattach', '--no-force', '--json']
    )
    self.assertEqual(rc_no_force, 0)
    self.assertEqual(
        json.loads(stdout_buf.getvalue()), {'state': 'already_connected'}
    )
    self.assertEqual(
        mock_ctrl.mock_calls[0].args[1],
        {'cmd': 'reattach', 'force': False},
    )

  def test_portable_session_labwc_config_lock_reclaim_and_attach(self) -> None:
    import xml.etree.ElementTree as ET

    cfg_root = self.enter_context(tempfile.TemporaryDirectory())
    labwc_dir = os.path.join(cfg_root, 'labwc')
    ctrl_sock = os.path.join(cfg_root, 'wprsc-portable-ctrl.sock')

    rc_path, autostart_path, on_displace_path = wprs.write_portable_labwc_config(
        labwc_dir,
        wprs_bin='/usr/bin/wprs',
        ctrl_sock=ctrl_sock,
        dpms_timeout_s=180,
        lock_timeout_s=360,
    )
    self.assertEqual(stat.S_IMODE(os.stat(labwc_dir).st_mode), 0o700)
    self.assertEqual(stat.S_IMODE(os.stat(rc_path).st_mode), 0o600)
    self.assertEqual(stat.S_IMODE(os.stat(autostart_path).st_mode), 0o700)
    self.assertEqual(stat.S_IMODE(os.stat(on_displace_path).st_mode), 0o700)

    with open(rc_path, 'r', encoding='utf-8') as f:
      rc_xml = f.read()

    root = ET.fromstring(rc_xml)
    ns = {'ob': 'http://openbox.org/3.4/rc'}
    kb = root.find('ob:keyboard', ns)
    mouse = root.find('ob:mouse', ns)
    self.assertIsNotNone(kb)
    self.assertIsNotNone(mouse)
    assert kb is not None and mouse is not None
    self.assertEqual(kb.attrib.get('default'), 'no')
    self.assertEqual(mouse.attrib.get('default'), 'no')
    keybinds = kb.findall('ob:keybind', ns)
    self.assertEqual(
        [kb_el.attrib.get('key') for kb_el in keybinds],
        ['C-A-S-r', 'C-A-S-l', 'C-A-S-q'],
    )
    self.assertIn('--reattach', rc_xml)
    self.assertIn('--lock', rc_xml)

    with open(autostart_path, 'r', encoding='utf-8') as f:
      autostart_text = f.read()

    self.assertIn('kanshi', autostart_text)
    self.assertIn('swayidle -w', autostart_text)
    self.assertIn(shlex.quote("wlopm --off '*'"), autostart_text)
    self.assertIn(shlex.quote("wlopm --on '*'"), autostart_text)
    self.assertIn('timeout 180', autostart_text)
    self.assertIn('timeout 360', autostart_text)

    with open(on_displace_path, 'r', encoding='utf-8') as f:
      self.assertIn('--on-displace', f.read())

    # Duplicate chords fail loudly.
    with self.assertRaises(ValueError):
      wprs.render_labwc_kiosk_rc_xml(
          reattach_cmd='a',
          lock_cmd='b',
          reattach_chord='C-A-S-r',
          lock_chord='C-A-S-r',
      )

    # Dry-run generates config and prints labwc -C ... -S ... without exec.
    dry_dir = os.path.join(cfg_root, 'dry-labwc')
    dry_stdout = io.StringIO()
    self.enter_context(mock.patch.object(sys, 'stdout', dry_stdout))
    rc_dry = wprs.main([
        'portable-session',
        '--dry-run',
        f'--config-dir={dry_dir}',
        f'--control-socket={ctrl_sock}',
        '--wprs-path=/usr/bin/wprs',
    ])
    self.assertEqual(rc_dry, 0)
    dry_out = dry_stdout.getvalue()
    self.assertIn(f'rc_xml: {os.path.join(dry_dir, "rc.xml")}', dry_out)
    self.assertIn('labwc -C', dry_out)
    self.assertIn('--attach', dry_out)

    # Lock-on-displace: foreground locker exit 0 -> reattach(force=True);
    # non-zero exit -> no reattach; loginctl -> no reattach; no locker -> 0.
    mock_reattach = self.enter_context(
        mock.patch.object(
            wprs, '_portable_reattach', autospec=True, return_value=0
        )
    )
    mock_subproc_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(
                args=['/usr/bin/swaylock'], returncode=0
            ),
        )
    )
    self.assertEqual(
        wprs._portable_lock_and_reattach(
            ctrl_sock,
            which_fn=lambda n: '/usr/bin/swaylock' if n == 'swaylock' else None,
        ),
        0,
    )
    self.assertEqual(mock_reattach.mock_calls, [mock.call(ctrl_sock)])

    mock_reattach.reset_mock()
    mock_subproc_run.return_value = subprocess.CompletedProcess(
        args=['/usr/bin/swaylock'], returncode=1
    )
    self.assertEqual(
        wprs._portable_lock_and_reattach(
            ctrl_sock,
            which_fn=lambda n: '/usr/bin/swaylock' if n == 'swaylock' else None,
        ),
        1,
    )
    self.assertEqual(mock_reattach.mock_calls, [])

    mock_reattach.reset_mock()
    mock_subproc_run.return_value = subprocess.CompletedProcess(
        args=['/usr/bin/loginctl', 'lock-session'], returncode=0
    )
    self.assertEqual(
        wprs._portable_lock_and_reattach(
            ctrl_sock,
            which_fn=lambda n: '/usr/bin/loginctl' if n == 'loginctl' else None,
        ),
        0,
    )
    self.assertEqual(mock_reattach.mock_calls, [])

    mock_reattach.reset_mock()
    self.assertEqual(
        wprs._portable_lock_and_reattach(
            ctrl_sock,
            which_fn=lambda _n: None,
        ),
        0,
    )
    self.assertEqual(mock_reattach.mock_calls, [])

    # `--attach` launches wprsc with --standby-on-displace + --on-displace-command,
    # reads live output_count, starts desktop with outputs_explicit=False, waits.
    self.enter_context(
        mock.patch.object(wprs, '_ensure_local_wprsd_ready', autospec=True)
    )
    self.enter_context(
        mock.patch.object(
            wprs, '_wait_for_wprsc_output_count', autospec=True, return_value=2
        )
    )
    fake_proc = mock.create_autospec(subprocess.Popen, instance=True)
    fake_proc.poll.return_value = None
    fake_proc.wait.return_value = 0
    mock_popen = self.enter_context(
        mock.patch.object(
            subprocess, 'Popen', autospec=True, return_value=fake_proc
        )
    )
    mock_subproc_run.reset_mock()
    mock_subproc_run.return_value = subprocess.CompletedProcess(
        args=['sh'], returncode=0
    )
    rc_attach = wprs.main([
        'portable-session',
        '--attach',
        f'--config-dir={labwc_dir}',
        f'--control-socket={ctrl_sock}',
    ])
    self.assertEqual(rc_attach, 0)
    wprsc_argv = mock_popen.mock_calls[0].args[0]
    self.assertIn('--fullscreen', wprsc_argv)
    self.assertIn('--inhibit-shortcuts', wprsc_argv)
    self.assertIn('--standby-on-displace', wprsc_argv)
    self.assertIn('--title-prefix=', wprsc_argv)
    self.assertIn(f'--on-displace-command={on_displace_path}', wprsc_argv)
    desktop_start_argv = mock_subproc_run.mock_calls[0].args[0]
    self.assertEqual(desktop_start_argv[6], '2')
    self.assertEqual(desktop_start_argv[7], '0')
    self.assertEqual(desktop_start_argv[10], '1')

  def test_kwin_dynamic_mirror_env_in_spec_desktop_session_and_inline_script(
      self,
  ) -> None:
    which_plasma = (
        lambda name: f'/usr/bin/{name}'
        if name in {'dbus-run-session', 'kwin_wayland', 'plasma_session'}
        else None
    )

    # Default plasma spec enables dynamic host output mirroring while keeping
    # `--output-count` as a graceful fallback for unpatched upstream KWin.
    mirrored = wprs.build_desktop_launch_spec(
        'plasma', outputs=2, which_fn=which_plasma
    )
    self.assertEqual(
        mirrored.env_set.get('KWIN_WAYLAND_MIRROR_HOST_OUTPUTS'), '1'
    )
    self.assertIn('--output-count', mirrored.argv)
    self.assertIn('2', mirrored.argv)

    # Explicit fixed output count disables mirroring and unsets inherited env.
    fixed = wprs.build_desktop_launch_spec(
        'plasma',
        outputs=2,
        which_fn=which_plasma,
        mirror_host_outputs=False,
    )
    self.assertNotIn('KWIN_WAYLAND_MIRROR_HOST_OUTPUTS', fixed.env_set)
    self.assertIn('KWIN_WAYLAND_MIRROR_HOST_OUTPUTS', fixed.env_unset)
    self.assertIn('--output-count', fixed.argv)

    # `run_desktop_session` honors `WPRS_DESKTOP_MIRROR_OUTPUTS` and fails
    # loudly on invalid values, while explicit `--outputs N` disables mirroring.
    self.assertTrue(wprs._parse_desktop_mirror_outputs_env(''))
    self.assertTrue(wprs._parse_desktop_mirror_outputs_env('1'))
    self.assertFalse(wprs._parse_desktop_mirror_outputs_env('0'))
    self.assertFalse(wprs._parse_desktop_mirror_outputs_env('false'))
    with self.assertRaisesRegex(
        ValueError, re.escape('Invalid WPRS_DESKTOP_MIRROR_OUTPUTS')
    ):
      wprs._parse_desktop_mirror_outputs_env('maybe')

    captured_envs: list[dict[str, str]] = []
    self.enter_context(
        mock.patch.object(
            wprs, 'detect_remote_dmabuf_support', autospec=True, return_value=True
        )
    )
    self.enter_context(
        mock.patch.object(
            shutil, 'which', autospec=True, side_effect=which_plasma
        )
    )
    self.enter_context(
        mock.patch.object(
            os,
            'execvpe',
            autospec=True,
            side_effect=lambda _f, _a, env: captured_envs.append(dict(env)),
        )
    )
    with mock.patch.dict(
        os.environ,
        {
            'WPRS_DESKTOP_DE': 'plasma',
            'WPRS_DESKTOP_OUTPUTS': '2',
            'WPRS_DESKTOP_MIRROR_OUTPUTS': '1',
        },
        clear=False,
    ):
      wprs.run_desktop_session(
          argparse.Namespace(
              de=None, outputs=None, wayland_display=None, wprsd_wayland_display='wprs-0'
          )
      )
      wprs.run_desktop_session(
          argparse.Namespace(
              de='plasma', outputs=2, wayland_display=None, wprsd_wayland_display='wprs-0'
          )
      )

    self.assertEqual(
        captured_envs[0].get('KWIN_WAYLAND_MIRROR_HOST_OUTPUTS'), '1'
    )
    self.assertNotIn('KWIN_WAYLAND_MIRROR_HOST_OUTPUTS', captured_envs[1])

    # Inline POSIX launch script sets or unsets `KWIN_WAYLAND_MIRROR_HOST_OUTPUTS`.
    sim_dir = self.enter_context(tempfile.TemporaryDirectory())
    out_file = os.path.join(sim_dir, 'kwin_env.txt')
    fake_bin = self._make_fake_bin({
        'dbus-run-session': (
            '#!/bin/sh\n'
            'shift\n'
            f'printf "MIRROR=%s\\nARGS=%s\\n" "${{KWIN_WAYLAND_MIRROR_HOST_OUTPUTS-<unset>}}" "$*" > "{out_file}"\n'
        ),
        'kwin_wayland': '#!/bin/sh\nexit 0\n',
        'plasma_session': '#!/bin/sh\nexit 0\n',
    })
    for mirror_val, expected in (('1', 'MIRROR=1'), ('0', 'MIRROR=<unset>')):
      subprocess.run(
          ['sh', '-c', wprs._REMOTE_DESKTOP_INLINE_LAUNCH_SCRIPT],
          env={
              'PATH': f'{fake_bin}:/usr/bin:/bin',
              'XDG_RUNTIME_DIR': sim_dir,
              'WPRS_DESKTOP_DE': 'plasma',
              'WPRS_DESKTOP_OUTPUTS': '2',
              'WPRS_DESKTOP_MIRROR_OUTPUTS': mirror_val,
              'KWIN_WAYLAND_MIRROR_HOST_OUTPUTS': 'stale',
          },
          check=True,
      )
      with open(out_file, 'r', encoding='utf-8') as f:
        text = f.read()

      self.assertIn(expected, text)
      self.assertIn('--output-count 2', text)

  def test_posix_bootstrap_plasma_auto_outputs_reuses_without_restart_and_fixed_restarts(
      self,
  ) -> None:
    sim_dir = self.enter_context(tempfile.TemporaryDirectory())
    state_file = os.path.join(sim_dir, 'unit.active')
    log_file = os.path.join(sim_dir, 'systemctl.log')
    fake_bin = self._make_fake_bin({
        'kwin_wayland': '#!/bin/sh\nexit 0\n',
        'systemctl': (
            '#!/bin/sh\n'
            f'echo "$*" >> "{log_file}"\n'
            'case "$*" in\n'
            '  "--user is-system-running") echo running ;;\n'
            '  "--user show -p LoadState --value wprs-desktop.service") echo loaded ;;\n'
            '  "--user show -p Transient --value wprs-desktop.service") echo no ;;\n'
            '  "--user show -p SubState --value wprs-desktop.service") echo running ;;\n'
            '  "--user show -p ActiveState --value wprs-desktop.service")\n'
            f'    [ -f "{state_file}" ] && echo active || echo inactive ;;\n'
            f'  "--user start wprs-desktop.service") : > "{state_file}" ;;\n'
            f'  "--user restart wprs-desktop.service") : > "{state_file}" ;;\n'
            f'  "--user stop wprs-desktop.service") rm -f "{state_file}" ;;\n'
            'esac\n'
            'exit 0\n'
        ),
    })
    env = {'PATH': f'{fake_bin}:/usr/bin:/bin', 'XDG_RUNTIME_DIR': sim_dir}

    def run_start(
        de: str, outputs: int, outputs_explicit: bool, mirror_outputs: bool
    ) -> subprocess.CompletedProcess[str]:
      cmd = wprs._build_remote_desktop_start_cmd(
          de,
          de_explicit=True,
          outputs=outputs,
          outputs_explicit=outputs_explicit,
          wayland_display='wprs-0',
          mirror_outputs=mirror_outputs,
      )
      return subprocess.run(
          cmd, env=env, check=True, capture_output=True, text=True
      )

    # 1. Start plasma with 2 workstation monitors (`--outputs=auto`).
    p1 = run_start('plasma', 2, True, True)
    self.assertIn('Started wprs-desktop.service', p1.stdout)

    # 2. Reattach from 1-monitor laptop (`--outputs=auto`): KWin dynamically
    #    hotplugs host outputs, so the session MUST be reused with ZERO restart.
    p2 = run_start('plasma', 1, True, True)
    self.assertIn('Reusing active wprs-desktop.service', p2.stdout)

    # 3. Explicit fixed integer `--outputs=2` (`mirror_outputs=False`) restarts
    #    into fixed-count mode.
    p3 = run_start('plasma', 2, True, False)
    self.assertIn('Restarted wprs-desktop.service', p3.stdout)
    with open(os.path.join(sim_dir, 'wprs-desktop.env'), 'r', encoding='utf-8') as f:
      self.assertIn('WPRS_DESKTOP_MIRROR_OUTPUTS=0\n', f.read())

    # 4. Switching back to `--outputs=auto` (`mirror_outputs=True`) restarts
    #    back into dynamic mirroring even when output count matches (2 == 2).
    p4 = run_start('plasma', 2, True, True)
    self.assertIn('Restarted wprs-desktop.service', p4.stdout)
    with open(os.path.join(sim_dir, 'wprs-desktop.env'), 'r', encoding='utf-8') as f:
      self.assertIn('WPRS_DESKTOP_MIRROR_OUTPUTS=1\n', f.read())

  def test_desktop_dbus_reuses_reachable_session_bus_and_supports_isolate_dbus(
      self,
  ) -> None:
    bus_sock = os.path.join(self.runtime_dir, 'bus')
    bus_srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    bus_srv.bind(bus_sock)
    bus_srv.listen(1)
    self.addCleanup(bus_srv.close)

    which_no_dbus_run = lambda name: (
        f'/usr/bin/{name}' if name in {'sway', 'labwc'} else None
    )
    which_with_dbus_run = lambda name: (
        f'/usr/bin/{name}'
        if name in {'dbus-run-session', 'sway', 'labwc'}
        else None
    )

    # (a) Active DBUS_SESSION_BUS_ADDRESS without dbus-run-session launches directly.
    spec_direct = wprs.build_desktop_launch_spec(
        'sway',
        2,
        'wprs-0',
        False,
        which_no_dbus_run,
        env={'DBUS_SESSION_BUS_ADDRESS': f'unix:path={bus_sock}'},
    )
    self.assertEqual(spec_direct.argv, ('sway',))
    self.assertNotIn('DBUS_SESSION_BUS_ADDRESS', spec_direct.env_set)

    # (b) Reachable $XDG_RUNTIME_DIR/bus without DBUS_SESSION_BUS_ADDRESS exports it.
    spec_runtime_bus = wprs.build_desktop_launch_spec(
        'labwc',
        1,
        'wprs-0',
        True,
        which_no_dbus_run,
        env={'XDG_RUNTIME_DIR': self.runtime_dir},
    )
    self.assertEqual(spec_runtime_bus.argv, ('labwc',))
    self.assertEqual(
        spec_runtime_bus.env_set['DBUS_SESSION_BUS_ADDRESS'],
        f'unix:path={bus_sock}',
    )

    # (c) --isolate-dbus wraps in dbus-run-session even with a reachable bus.
    spec_isolated = wprs.build_desktop_launch_spec(
        'sway',
        1,
        'wprs-0',
        False,
        which_with_dbus_run,
        isolate_dbus=True,
        env={'DBUS_SESSION_BUS_ADDRESS': f'unix:path={bus_sock}'},
    )
    self.assertEqual(spec_isolated.argv, ('dbus-run-session', '--', 'sway'))

    # (d) Stale or unset bus with dbus-run-session wraps cleanly.
    spec_stale = wprs.build_desktop_launch_spec(
        'sway',
        1,
        'wprs-0',
        False,
        which_with_dbus_run,
        env={'DBUS_SESSION_BUS_ADDRESS': 'unix:path=/nonexistent/wprs-bus'},
    )
    self.assertEqual(spec_stale.argv, ('dbus-run-session', '--', 'sway'))

    # (e) Unset bus without dbus-run-session fails with an actionable error.
    with self.assertRaisesRegex(
        FileNotFoundError, re.escape('dbus-run-session')
    ):
      wprs.build_desktop_launch_spec(
          'sway', 1, 'wprs-0', False, which_no_dbus_run, env={}
      )

    # (f) Inline POSIX launcher launches directly without dbus-run-session when
    # $XDG_RUNTIME_DIR/bus exists, and wraps when WPRS_DESKTOP_ISOLATE_DBUS=1.
    capture_file = os.path.join(self.runtime_dir, 'inline_dbus.txt')
    fake_bin = self._make_fake_bin({
        'sway': (
            '#!/bin/sh\n'
            f'printf "DIRECT:%s\\n" "$DBUS_SESSION_BUS_ADDRESS" > "{capture_file}"\n'
        ),
    })
    proc = subprocess.run(
        ['sh', '-c', wprs._REMOTE_DESKTOP_INLINE_LAUNCH_SCRIPT],
        env={
            'PATH': f'{fake_bin}:/usr/bin:/bin',
            'XDG_RUNTIME_DIR': self.runtime_dir,
            'WPRS_DESKTOP_DE': 'sway',
            'WPRS_DESKTOP_OUTPUTS': '1',
        },
        check=True,
        capture_output=True,
        text=True,
    )
    self.assertEqual(proc.returncode, 0)
    with open(capture_file, 'r', encoding='utf-8') as f:
      self.assertEqual(f.read().strip(), f'DIRECT:unix:path={bus_sock}')

    # CLI flag --isolate-dbus threads through desktop and desktop-session parsers.
    desktop_parsed = self.parse_args(['desktop', 'myhost', '--isolate-dbus'])
    self.assertTrue(desktop_parsed.isolate_dbus)
    start_cmd = wprs._build_remote_desktop_start_cmd(
        'sway',
        de_explicit=True,
        outputs=1,
        outputs_explicit=True,
        wayland_display='wprs-0',
        isolate_dbus=True,
    )
    self.assertEqual(start_cmd[-1], '1')

  def test_labwc_autostart_quotes_wlopm_glob_and_avoids_loginctl_lock_loop(
      self,
  ) -> None:
    cfg_root = self.enter_context(tempfile.TemporaryDirectory())
    fake_home = os.path.join(cfg_root, 'home')
    os.mkdir(fake_home)
    for name in ('Documents', 'Downloads'):
      open(os.path.join(fake_home, name), 'w', encoding='utf-8').close()

    # Foreground locker installed -> includes swayidle `lock` handler with
    # `--no-loginctl` and quotes `*` inside wlopm commands.
    fg_dir = os.path.join(cfg_root, 'fg')
    _, fg_autostart, _ = wprs.write_portable_labwc_config(
        fg_dir,
        wprs_bin='/usr/bin/wprs',
        ctrl_sock='/tmp/ctrl.sock',
        dpms_timeout_s=300,
        lock_timeout_s=600,
        which_fn=lambda n: '/usr/bin/swaylock' if n == 'swaylock' else None,
    )
    with open(fg_autostart, 'r', encoding='utf-8') as f:
      fg_script = f.read()

    self.assertIn(shlex.quote("wlopm --off '*'"), fg_script)
    self.assertIn(shlex.quote("wlopm --on '*'"), fg_script)
    self.assertIn('--no-loginctl', fg_script)

    # Execute the generated autostart under a real shell in non-empty $HOME
    # with fake swayidle/wlopm to prove inner `sh -c` passes literal `*`.
    wlopm_log = os.path.join(cfg_root, 'wlopm.log')
    swayidle_log = os.path.join(cfg_root, 'swayidle.log')
    swayidle_done = os.path.join(cfg_root, 'swayidle.done')
    fake_bin = self._make_fake_bin({
        'wlopm': (
            '#!/bin/sh\n'
            f'printf "%s\\n" "$@" >> "{wlopm_log}"\n'
        ),
        'swayidle': (
            '#!/bin/sh\n'
            f'printf "%s\\n" "$@" > "{swayidle_log}"\n'
            'while [ "$#" -gt 0 ]; do\n'
            '  case "$1" in\n'
            '    timeout)\n'
            '      if [ "$2" = 300 ]; then\n'
            '        sh -c "$3"\n'
            '      fi\n'
            '      shift 3\n'
            '      ;;\n'
            '    resume)\n'
            '      sh -c "$2"\n'
            '      shift 2\n'
            '      ;;\n'
            '    *)\n'
            '      shift\n'
            '      ;;\n'
            '  esac\n'
            'done\n'
            f': > "{swayidle_done}"\n'
        ),
    })
    subprocess.run(
        ['/bin/sh', fg_autostart],
        cwd=fake_home,
        env={
            'PATH': f'{fake_bin}:/usr/bin:/bin',
            'HOME': fake_home,
        },
        check=True,
    )
    # Wait for backgrounded fake swayidle to finish both timeout and resume.
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and not os.path.exists(swayidle_done):
      time.sleep(0.02)

    with open(wlopm_log, 'r', encoding='utf-8') as f:
      self.assertEqual(f.read().splitlines(), ['--off', '*', '--on', '*'])

    # Loginctl-only host omits `swayidle lock` altogether to prevent D-Bus loop.
    loginctl_dir = os.path.join(cfg_root, 'loginctl')
    _, loginctl_autostart, _ = wprs.write_portable_labwc_config(
        loginctl_dir,
        wprs_bin='/usr/bin/wprs',
        ctrl_sock='/tmp/ctrl.sock',
        dpms_timeout_s=300,
        lock_timeout_s=600,
        which_fn=lambda n: '/usr/bin/loginctl' if n == 'loginctl' else None,
    )
    with open(loginctl_autostart, 'r', encoding='utf-8') as f:
      loginctl_script = f.read()

    self.assertIn('before-sleep', loginctl_script)
    self.assertNotIn(' lock ', loginctl_script)

    # `--lock --no-loginctl` never calls `loginctl lock-session`.
    mock_run = self.enter_context(
        mock.patch.object(subprocess, 'run', autospec=True)
    )
    self.assertEqual(
        wprs._portable_lock_and_reattach(
            '/tmp/ctrl.sock',
            which_fn=lambda n: '/usr/bin/loginctl' if n == 'loginctl' else None,
            allow_loginctl=False,
        ),
        0,
    )
    self.assertEqual(mock_run.mock_calls, [])

  def test_portable_session_attach_preserves_env_skips_dead_wprsc_and_forwards_flags(
      self,
  ) -> None:
    sock = os.path.join(self.runtime_dir, 'wprs.sock')
    open(sock, 'w', encoding='utf-8').close()
    ctrl_sock = os.path.join(self.runtime_dir, 'ctrl.sock')

    # (1) Dead wprsc exits early -> never launches desktop.
    false_bin = shutil.which('false') or '/usr/bin/false'
    dead_args = self.parse_args([
        f'--wprsc-path={false_bin}',
        'portable-session',
        '--attach',
        f'--control-socket={ctrl_sock}',
    ])
    mock_run = self.enter_context(
        mock.patch.object(subprocess, 'run', autospec=True)
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'detect_local_output_count', autospec=True, return_value=1
        )
    )
    rc_dead = wprs.run_portable_session(dead_args)
    self.assertNotEqual(rc_dead, 0)
    self.assertEqual(mock_run.mock_calls, [])

    # (2) Preserves os.environ (WAYLAND_DISPLAY, HOME, PATH, etc.) and cleans up
    # wprsc on exception during desktop launch.
    self.enter_context(
        mock.patch.object(
            wprs, '_wait_for_wprsc_output_count', autospec=True, return_value=1
        )
    )
    self.enter_context(
        mock.patch.dict(
            os.environ,
            {'WAYLAND_DISPLAY': 'wayland-host-7', 'CUSTOM_SENTINEL': 'kept'},
        )
    )
    fake_proc = mock.create_autospec(subprocess.Popen, instance=True)
    fake_proc.poll.return_value = None
    fake_proc.wait.return_value = 0
    mock_popen = self.enter_context(
        mock.patch.object(
            subprocess, 'Popen', autospec=True, return_value=fake_proc
        )
    )
    mock_run.side_effect = RuntimeError('simulated desktop failure')
    attach_args = self.parse_args([
        '--wprsc-wayland-debug=True',
        'portable-session',
        '--attach',
        f'--control-socket={ctrl_sock}',
    ])
    with self.assertRaisesRegex(RuntimeError, 'simulated desktop failure'):
      wprs.run_portable_session(attach_args)

    passed_env = mock_popen.mock_calls[0].kwargs['env']
    self.assertEqual(passed_env['WAYLAND_DISPLAY'], 'wayland-host-7')
    self.assertEqual(passed_env['CUSTOM_SENTINEL'], 'kept')
    self.assertEqual(passed_env['WAYLAND_DEBUG'], '1')
    self.assertEqual(len(fake_proc.terminate.mock_calls), 1)
    self.assertGreaterEqual(len(fake_proc.wait.mock_calls), 1)

    # (3) Dry-run forwards --config-file and --wprsc-wayland-debug=True into labwc -S.
    cfg_file = os.path.join(self.config_dir, 'custom.json')
    with open(cfg_file, 'w', encoding='utf-8') as f:
      f.write('{}\n')

    dry_dir = os.path.join(self.runtime_dir, 'dry-forward')
    dry_stdout = io.StringIO()
    self.enter_context(mock.patch.object(sys, 'stdout', dry_stdout))
    rc_dry = wprs.main([
        f'--config-file={cfg_file}',
        '--wprsc-wayland-debug=True',
        'portable-session',
        '--dry-run',
        f'--config-dir={dry_dir}',
        f'--control-socket={ctrl_sock}',
        '--wprs-path=/usr/bin/wprs',
    ])
    self.assertEqual(rc_dry, 0)
    dry_out = dry_stdout.getvalue()
    self.assertIn(f'--config-file={cfg_file}', dry_out)
    self.assertIn('--wprsc-wayland-debug=True', dry_out)

  def test_ctl_reattach_treats_connection_refused_as_inactive_socket(
      self,
  ) -> None:
    self.enter_context(
        mock.patch.object(
            wprs,
            '_send_control_request',
            autospec=True,
            side_effect=ConnectionRefusedError('stale socket'),
        )
    )
    stderr_buf = io.StringIO()
    with contextlib.redirect_stderr(stderr_buf):
      rc = wprs.main(['ctl', 'localhost', 'reattach'])

    self.assertEqual(rc, 1)
    self.assertIn('No active wprsc control socket found', stderr_buf.getvalue())


class ShadowCommandTest(_WprsTestCase):

  def test_cli_parsing_both_orders_and_all_flags(self) -> None:
    for argv in (
        ['myhost', 'shadow'],
        ['shadow', 'myhost'],
    ):
      args = self.parse_args(argv)
      self.assertEqual(args.subcommands, 'shadow')
      self.assertEqual(args.destination, 'myhost')
      self.assertTrue(args.fullscreen)
      self.assertFalse(args.shadow_fullscreen_explicit)
      self.assertFalse(args.stop)
      self.assertIsNone(args.restore_token_file)
      self.assertFalse(args.no_restore_token)
      self.assertFalse(args.reset_token)
      self.assertFalse(args.no_interactive)
      self.assertIsNone(args.cursor_mode)
      self.assertIsNone(args.fixed_fps)
      self.assertFalse(args.no_input)
      self.assertFalse(args.clipboard)
      self.assertFalse(args.allow_cross_gpu_dmabuf)
      self.assertIsNone(args.session_desktop)
      self.assertIsNone(args.log_level)

    full = self.parse_args([
        '--wprsd-wayland-display=wprs-7',
        'myhost',
        'shadow',
        '--no-fullscreen',
        '--restore-token-file',
        '/tmp/my shadow.token',
        '--reset-token',
        '--no-interactive',
        '--cursor-mode',
        'embedded',
        '--fixed-fps',
        '60',
        '--no-input',
        '--enable-clipboard',
        '--allow-cross-gpu-dmabuf',
        '--session-desktop',
        'KDE',
        '--log-level',
        'debug',
    ])
    self.assertEqual(full.subcommands, 'shadow')
    self.assertEqual(full.destination, 'myhost')
    self.assertEqual(full.wprsd_wayland_display, 'wprs-7')
    self.assertFalse(full.fullscreen)
    self.assertTrue(full.shadow_fullscreen_explicit)
    self.assertEqual(full.restore_token_file, '/tmp/my shadow.token')
    self.assertTrue(full.reset_token)
    self.assertTrue(full.no_interactive)
    self.assertEqual(full.cursor_mode, 'embedded')
    self.assertEqual(full.fixed_fps, 60)
    self.assertTrue(full.no_input)
    self.assertTrue(full.clipboard)
    self.assertTrue(full.allow_cross_gpu_dmabuf)
    self.assertEqual(full.session_desktop, 'KDE')
    self.assertEqual(full.log_level, 'debug')
    self.assertEqual(
        wprs.build_shadow_cli_args(
            restore_token_file=full.restore_token_file,
            no_restore_token=full.no_restore_token,
            reset_token=full.reset_token,
            no_interactive=full.no_interactive,
            cursor_mode=full.cursor_mode,
            fixed_fps=full.fixed_fps,
            no_input=full.no_input,
            clipboard=full.clipboard,
            allow_cross_gpu_dmabuf=full.allow_cross_gpu_dmabuf,
            session_desktop=full.session_desktop,
            log_level=full.log_level,
        ),
        [
            '--restore-token-file',
            '/tmp/my shadow.token',
            '--reset-token',
            '--no-interactive',
            '--cursor-mode',
            'embedded',
            '--fixed-fps',
            '60',
            '--no-input',
            '--clipboard',
            '--allow-cross-gpu-dmabuf',
            '--session-desktop',
            'KDE',
            '--log-level',
            'debug',
        ],
    )

    stop_args = self.parse_args(['myhost', 'shadow', '--stop'])
    self.assertTrue(stop_args.stop)
    self.assertFalse(stop_args.fullscreen)

  def test_cli_validation_rejects_invalid_combinations(self) -> None:
    invalid_argvs = (
        ['myhost', 'shadow', '--stop', '--fullscreen'],
        ['myhost', 'shadow', '--stop', '--no-fullscreen'],
        ['myhost', 'shadow', '--stop', '--reset-token'],
        ['myhost', 'shadow', '--stop', '--no-interactive'],
        ['myhost', 'shadow', '--stop', '--fixed-fps', '60'],
        ['myhost', 'shadow', '--fullscreen', '--no-fullscreen'],
        [
            'myhost',
            'shadow',
            '--no-restore-token',
            '--restore-token-file',
            '/tmp/a.token',
        ],
        ['myhost', 'shadow', '--no-restore-token', '--reset-token'],
        ['myhost', 'shadow', '--fixed-fps', '0'],
        ['myhost', 'shadow', '--fixed-fps', '4294967296'],
        ['myhost', 'shadow', '--cursor-mode', 'bogus'],
        ['myhost', 'shadow', '--log-level', 'verbose'],
        ['myhost', 'shadow', '--restore-token-file', '   '],
        ['myhost', 'shadow', '--session-desktop', 'bad\nval'],
    )
    for argv in invalid_argvs:
      stderr_buf = io.StringIO()
      with contextlib.redirect_stderr(stderr_buf):
        with self.assertRaises(SystemExit) as cm:
          self.parse_args(argv)

      self.assertEqual(cm.exception.code, 2, f'Expected exit 2 for {argv!r}')

  def test_shadow_rejects_direct_transport_destinations(self) -> None:
    for dest in (
        'unix:///tmp/wprs.sock',
        'tcp://127.0.0.1:4444',
        'vsock://2:4444',
        'quic://127.0.0.1:4444',
    ):
      args = self.parse_args([dest, 'shadow'])
      with self.assertRaisesRegex(
          RuntimeError, "Subcommand 'shadow' is not supported"
      ):
        wprs.run_shadow(args)

  def test_shadow_defaults_to_fullscreen_inhibit_shortcuts_and_empty_title(
      self,
  ) -> None:
    cfg_path = os.path.join(self.config_dir, 'shadow-title.json')
    with open(cfg_path, 'w', encoding='utf-8') as f:
      json.dump({'title_prefix_hostname': True}, f)

    dest_hash = 'c' * 64
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value=dest_hash,
        )
    )
    started_cmds: list[list[str]] = []

    def fake_start_wprsc(
        args: argparse.Namespace,
        cmd: list[str],
        wayland_debug: bool,
        *,
        socket_path_override: str | None = None,
        transport_override: str | None = None,
    ) -> wprs.SessionRecord:
      del wayland_debug, socket_path_override, transport_override
      started_cmds.append(list(cmd))
      record = wprs.SessionRecord(
          version=1,
          destination=args.destination,
          destination_hash=dest_hash,
          supervisor='detached',
          unit_name=None,
          pid=os.getpid(),
          log_file=None,
          socket_path=wprs.get_wprs_socket_path(args),
          control_socket_path=wprs.get_wprs_control_socket_path(args),
          wprsc_cmd=list(cmd),
          wprsc_env=wprs.wprsc_env(args.wprsc_wayland_debug),
          ssh_tunnel_args=[],
          started_at='2026-01-01T00:00:00Z',
          transport='ssh',
      )
      wprs.save_session_record(record)
      return record

    self.enter_context(
        mock.patch.object(
            wprs, 'start_wprsc', autospec=True, side_effect=fake_start_wprsc
        )
    )
    self.enter_context(
        mock.patch.object(wprs, 'stop_wprsc', autospec=True)
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'is_session_alive', autospec=True, return_value=True
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'query_capabilities',
            autospec=True,
            return_value=wprs.Capabilities(xwayland=True),
        )
    )
    mock_ctl = self.enter_context(
        mock.patch.object(
            wprs, '_send_control_request', autospec=True, return_value={'ok': True}
        )
    )

    args_default = self.parse_args([
        f'--config-file={cfg_path}',
        '--audio-forwarding=false',
        '--wprsc-args=--ungrab-chord=Ctrl+Alt+Shift+U --standby-on-displace',
        'myhost',
        'shadow',
    ])
    wprs.maybe_start_wprsc(args_default)
    self.assertEqual(len(started_cmds), 1)
    cmd = started_cmds[0]
    self.assertIn('--fullscreen', cmd)
    self.assertIn('--inhibit-shortcuts', cmd)
    self.assertIn('--title-prefix=', cmd)
    self.assertIn('--ungrab-chord=Ctrl+Alt+Shift+U', cmd)
    self.assertIn('--standby-on-displace', cmd)
    self.assertEqual(mock_ctl.mock_calls, [])

    # Re-attaching with --no-fullscreen reuses the active wprsc and sends
    # live set_fullscreen=off over the control socket.
    args_windowed = self.parse_args([
        f'--config-file={cfg_path}',
        '--audio-forwarding=false',
        '--wprsc-args=--ungrab-chord=Ctrl+Alt+Shift+U --standby-on-displace',
        'myhost',
        'shadow',
        '--no-fullscreen',
    ])
    wprs.maybe_start_wprsc(args_windowed)
    self.assertEqual(len(started_cmds), 1)
    self.assertEqual(
        mock_ctl.mock_calls,
        [
            mock.call(
                wprs.get_wprs_control_socket_path(args_windowed),
                {'cmd': 'set_fullscreen', 'action': 'off'},
                timeout_s=10.0,
            )
        ],
    )

  def test_run_shadow_start_and_stop_dispatch(self) -> None:
    mock_attach = self.enter_context(
        mock.patch.object(wprs, 'attach', autospec=True)
    )
    mock_remote = self.enter_context(
        mock.patch.object(
            wprs, 'run_remote_command', autospec=True, return_value=0
        )
    )

    rc = wprs.main([
        '--wprsd-wayland-display=wprs-2',
        'myhost',
        'shadow',
        '--fixed-fps',
        '60',
        '--no-input',
        '--clipboard',
    ])
    self.assertEqual(rc, 0)
    self.assertEqual(len(mock_attach.mock_calls), 1)
    self.assertEqual(len(mock_remote.mock_calls), 1)
    start_cmd = mock_remote.mock_calls[0].args[1]
    self.assertEqual(start_cmd[:2], ['sh', '-c'])
    self.assertEqual(start_cmd[3:8], ['_', 'wprs-2', '0', '0', '0'])
    self.assertEqual(
        start_cmd[9:],
        ['--fixed-fps', '60', '--no-input', '--clipboard'],
    )

    mock_attach.reset_mock()
    mock_remote.reset_mock()

    rc_stop = wprs.main(['shadow', 'myhost', '--stop'])
    self.assertEqual(rc_stop, 0)
    self.assertEqual(mock_attach.mock_calls, [])
    self.assertEqual(len(mock_remote.mock_calls), 1)
    stop_cmd = mock_remote.mock_calls[0].args[1]
    self.assertEqual(stop_cmd, wprs._build_remote_shadow_stop_cmd())

  def test_remote_shadow_installed_systemd_unit_lifecycle(self) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      fake_bin = os.path.join(tmpdir, 'bin')
      os.makedirs(fake_bin)
      state_file = os.path.join(tmpdir, 'svc.active')
      calls_log = os.path.join(tmpdir, 'systemctl.log')

      systemctl_path = os.path.join(fake_bin, 'systemctl')
      with open(systemctl_path, 'w', encoding='utf-8') as f:
        f.write(
            '#!/bin/sh\n'
            f'printf "%s\\n" "$*" >> "{calls_log}"\n'
            'case "$*" in\n'
            '  "--user is-system-running") echo running ;;\n'
            '  "--user show -p LoadState --value wprs-shadow.service") echo loaded ;;\n'
            '  "--user show -p Transient --value wprs-shadow.service") echo no ;;\n'
            '  "--user show -p SubState --value wprs-shadow.service") echo running ;;\n'
            '  "--user show -p ActiveState --value wprs-shadow.service")\n'
            f'    if [ -f "{state_file}" ]; then echo active; else echo inactive; fi ;;\n'
            '  "--user show -p ActiveState --value wprs-shadow-session.service") echo inactive ;;\n'
            '  "--user start wprs-shadow.service"|"--user restart wprs-shadow.service")\n'
            f'    : > "{state_file}" ;;\n'
            '  "--user stop wprs-shadow.service")\n'
            f'    rm -f "{state_file}" ;;\n'
            '  *) exit 0 ;;\n'
            'esac\n'
        )

      os.chmod(systemctl_path, 0o755)
      envfile = os.path.join(tmpdir, 'wprs-shadow.env')
      with open(envfile, 'w', encoding='utf-8') as f:
        f.write('CUSTOM_SHADOW_OPT=keep\nWAYLAND_DISPLAY=old-0\n')

      env = os.environ.copy()
      env['XDG_RUNTIME_DIR'] = tmpdir
      env['PATH'] = f'{fake_bin}:{env.get("PATH", "")}'

      # 1. Start installed unit with --no-interactive.
      p1 = subprocess.run(
          wprs._build_remote_shadow_start_cmd(
              wayland_display='wprs-0', shadow_args=['--no-interactive']
          ),
          env=env,
          capture_output=True,
          text=True,
          check=True,
      )
      self.assertIn('Started wprs-shadow.service (display=wprs-0).', p1.stdout)
      with open(envfile, 'r', encoding='utf-8') as f:
        env_contents = f.read()

      self.assertIn('CUSTOM_SHADOW_OPT=keep\n', env_contents)
      self.assertIn('WAYLAND_DISPLAY=wprs-0\n', env_contents)
      self.assertNotIn('WAYLAND_DISPLAY=old-0\n', env_contents)

      # 2. Reuse active installed unit even when invoked with default empty args.
      p2 = subprocess.run(
          wprs._build_remote_shadow_start_cmd(wayland_display='wprs-0'),
          env=env,
          capture_output=True,
          text=True,
          check=True,
      )
      self.assertIn('Reusing active wprs-shadow.service session.', p2.stdout)

      # 3. Also reuse when started externally without wprs-shadow.active.
      os.unlink(os.path.join(tmpdir, 'wprs-shadow.active'))
      p3 = subprocess.run(
          wprs._build_remote_shadow_start_cmd(wayland_display='wprs-0'),
          env=env,
          capture_output=True,
          text=True,
          check=True,
      )
      self.assertIn('Reusing active wprs-shadow.service session.', p3.stdout)

      # 4. Restart installed unit when display changes under --no-interactive.
      p4 = subprocess.run(
          wprs._build_remote_shadow_start_cmd(
              wayland_display='wprs-3', shadow_args=['--no-interactive']
          ),
          env=env,
          capture_output=True,
          text=True,
          check=True,
      )
      self.assertIn('Restarted wprs-shadow.service (display=wprs-3).', p4.stdout)

      # 5. Stop clears state and stops both static and transient units.
      p5 = subprocess.run(
          wprs._build_remote_shadow_stop_cmd(),
          env=env,
          capture_output=True,
          text=True,
          check=True,
      )
      self.assertIn('Stopped wprs-shadow session', p5.stdout)
      self.assertFalse(os.path.exists(state_file))
      self.assertFalse(os.path.exists(os.path.join(tmpdir, 'wprs-shadow.active')))

      with open(calls_log, 'r', encoding='utf-8') as f:
        calls = f.read().splitlines()

      self.assertIn('--user start wprs-shadow.service', calls)
      self.assertIn('--user restart wprs-shadow.service', calls)
      self.assertIn('--user stop wprs-shadow.service', calls)
      self.assertIn('--user stop wprs-shadow-session.service', calls)

  def test_remote_shadow_transient_systemd_run_and_reset_token(self) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      fake_bin = os.path.join(tmpdir, 'bin')
      os.makedirs(fake_bin)
      tr_state = os.path.join(tmpdir, 'transient.active')
      sdrun_log = os.path.join(tmpdir, 'systemd-run.log')

      systemctl_path = os.path.join(fake_bin, 'systemctl')
      with open(systemctl_path, 'w', encoding='utf-8') as f:
        f.write(
            '#!/bin/sh\n'
            'case "$*" in\n'
            '  "--user is-system-running") echo running ;;\n'
            '  "--user show -p LoadState --value wprs-shadow.service") echo loaded ;;\n'
            '  "--user show -p Transient --value wprs-shadow.service") echo no ;;\n'
            '  "--user show -p ActiveState --value wprs-shadow.service") echo inactive ;;\n'
            '  "--user show -p LoadState --value wprsd.service") echo loaded ;;\n'
            '  "--user show -p ActiveState --value graphical-session.target") echo active ;;\n'
            '  "--user show -p SubState --value wprs-shadow-session.service") echo running ;;\n'
            '  "--user show -p ActiveState --value wprs-shadow-session.service")\n'
            f'    if [ -f "{tr_state}" ]; then echo active; else echo inactive; fi ;;\n'
            '  "--user stop wprs-shadow-session.service")\n'
            f'    rm -f "{tr_state}" ;;\n'
            '  *) exit 0 ;;\n'
            'esac\n'
        )

      os.chmod(systemctl_path, 0o755)
      sdrun_path = os.path.join(fake_bin, 'systemd-run')
      with open(sdrun_path, 'w', encoding='utf-8') as f:
        f.write(
            '#!/bin/sh\n'
            f'printf "===\\n" >> "{sdrun_log}"\n'
            f'for a in "$@"; do printf "%s\\n" "$a" >> "{sdrun_log}"; done\n'
            f': > "{tr_state}"\n'
        )

      os.chmod(sdrun_path, 0o755)
      fake_shadow = os.path.join(fake_bin, 'wprs-shadow')
      with open(fake_shadow, 'w', encoding='utf-8') as f:
        f.write('#!/bin/sh\nexit 0\n')

      os.chmod(fake_shadow, 0o755)
      env = os.environ.copy()
      env['XDG_RUNTIME_DIR'] = tmpdir
      env['PATH'] = f'{fake_bin}:{env.get("PATH", "")}'

      token_path = '/tmp/space path/custom.token'
      p1 = subprocess.run(
          wprs._build_remote_shadow_start_cmd(
              wayland_display='wprs-0',
              shadow_args=[
                  '--restore-token-file',
                  token_path,
                  '--fixed-fps',
                  '60',
              ],
          ),
          env=env,
          capture_output=True,
          text=True,
          check=True,
      )
      self.assertIn(
          'Started transient wprs-shadow-session.service (display=wprs-0).',
          p1.stdout,
      )

      # Identical invocation reuses the running transient unit.
      p2 = subprocess.run(
          wprs._build_remote_shadow_start_cmd(
              wayland_display='wprs-0',
              shadow_args=[
                  '--restore-token-file',
                  token_path,
                  '--fixed-fps',
                  '60',
              ],
          ),
          env=env,
          capture_output=True,
          text=True,
          check=True,
      )
      self.assertIn(
          'Reusing active transient wprs-shadow-session.service session.',
          p2.stdout,
      )

      # --reset-token forces a restart and sets Restart=no so a crash never
      # re-wipes a newly saved token.
      p3 = subprocess.run(
          wprs._build_remote_shadow_start_cmd(
              wayland_display='wprs-0',
              shadow_args=['--reset-token'],
              reset_token=True,
          ),
          env=env,
          capture_output=True,
          text=True,
          check=True,
      )
      self.assertIn(
          'Started transient wprs-shadow-session.service (display=wprs-0).',
          p3.stdout,
      )

      with open(sdrun_log, 'r', encoding='utf-8') as f:
        invocations = [
            block.strip().splitlines()
            for block in f.read().split('===\n')
            if block.strip()
        ]

      self.assertEqual(len(invocations), 2)
      first_args, second_args = invocations
      self.assertIn('--unit=wprs-shadow-session.service', first_args)
      self.assertIn('--property=Requires=wprsd.service', first_args)
      self.assertIn('--property=PartOf=wprsd.service', first_args)
      self.assertIn('--property=PartOf=graphical-session.target', first_args)
      self.assertIn('--property=Restart=on-failure', first_args)
      self.assertEqual(
          first_args[first_args.index('--') + 1 :],
          [
              fake_shadow,
              '--wayland-display',
              'wprs-0',
              '--restore-token-file',
              token_path,
              '--fixed-fps',
              '60',
          ],
      )
      self.assertIn('--property=Restart=no', second_args)
      self.assertEqual(
          second_args[second_args.index('--') + 1 :],
          [fake_shadow, '--wayland-display', 'wprs-0', '--reset-token'],
      )

  def test_remote_shadow_detached_fallback_start_reuse_crash_and_stop(
      self,
  ) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      fake_bin = os.path.join(tmpdir, 'bin')
      os.makedirs(fake_bin)
      # Provide a minimal PATH without systemctl so detached fallback runs.
      for tool in ('sh', 'sleep', 'cat', 'rm', 'mv', 'mktemp', 'tail', 'setsid', 'nohup'):
        resolved = shutil.which(tool)
        if resolved is not None:
          os.symlink(resolved, os.path.join(fake_bin, tool))

      env = os.environ.copy()
      env['XDG_RUNTIME_DIR'] = tmpdir
      env['PATH'] = fake_bin

      # 1. Missing wprs-shadow binary fails loudly.
      p_missing = subprocess.run(
          wprs._build_remote_shadow_start_cmd(wayland_display='wprs-0'),
          env=env,
          capture_output=True,
          text=True,
      )
      self.assertNotEqual(p_missing.returncode, 0)
      self.assertIn('wprs-shadow not found on PATH', p_missing.stderr)

      # 2. Fake wprs-shadow that stays alive starts, reuses, and stops cleanly.
      args_log = os.path.join(tmpdir, 'shadow-args.log')
      fake_shadow = os.path.join(fake_bin, 'wprs-shadow')
      with open(fake_shadow, 'w', encoding='utf-8') as f:
        f.write(
            '#!/bin/sh\n'
            f'printf "%s\\n" "$*" >> "{args_log}"\n'
            'sleep 30\n'
        )

      os.chmod(fake_shadow, 0o755)
      try:
        p1 = subprocess.run(
            wprs._build_remote_shadow_start_cmd(
                wayland_display='wprs-0', shadow_args=['--no-input']
            ),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn('Started detached wprs-shadow session', p1.stdout)
        pid_path = os.path.join(tmpdir, 'wprs-shadow.pid')
        self.assertTrue(os.path.exists(pid_path))

        p2 = subprocess.run(
            wprs._build_remote_shadow_start_cmd(
                wayland_display='wprs-0', shadow_args=['--no-input']
            ),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn('Reusing active detached wprs-shadow session', p2.stdout)

        p_stop = subprocess.run(
            wprs._build_remote_shadow_stop_cmd(),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn('Stopped wprs-shadow session', p_stop.stdout)
        self.assertFalse(os.path.exists(pid_path))

        # 3. Immediate crash surfaces log output and exits non-zero.
        with open(fake_shadow, 'w', encoding='utf-8') as f:
          f.write('#!/bin/sh\necho "portal denied" >&2\nexit 1\n')

        os.chmod(fake_shadow, 0o755)
        p_crash = subprocess.run(
            wprs._build_remote_shadow_start_cmd(wayland_display='wprs-0'),
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(p_crash.returncode, 0)
        self.assertIn('exited immediately', p_crash.stderr)
        self.assertIn('portal denied', p_crash.stderr)
        self.assertFalse(os.path.exists(pid_path))
      finally:
        subprocess.run(
            wprs._build_remote_shadow_stop_cmd(),
            env=env,
            capture_output=True,
            text=True,
        )


class MacOsWawonaLauncherTest(_WprsTestCase):
  """Tests macOS (darwin) runtime-dir, sun_path, and detached supervision."""

  def test_macos_socket_dir_fallback_private_dir_and_symlink_rejection(
      self,
  ) -> None:
    tmp_root = self.enter_context(tempfile.TemporaryDirectory())
    uid = os.getuid()
    self.enter_context(mock.patch.object(sys, 'platform', 'darwin'))
    self.enter_context(
        mock.patch.dict(
            os.environ,
            {'XDG_RUNTIME_DIR': '', 'TMPDIR': tmp_root},
            clear=False,
        )
    )

    expected_dir = os.path.join(tmp_root, f'wprs-{uid}')
    self.assertEqual(wprs.socket_dir(), expected_dir)
    self.assertTrue(os.path.isdir(expected_dir))
    self.assertEqual(stat.S_IMODE(os.lstat(expected_dir).st_mode), 0o700)

    # Explicit XDG_RUNTIME_DIR still takes precedence on macOS.
    explicit_xdg = os.path.join(tmp_root, 'custom-xdg')
    os.mkdir(explicit_xdg, 0o700)
    self.enter_context(
        mock.patch.dict(os.environ, {'XDG_RUNTIME_DIR': explicit_xdg})
    )
    self.assertEqual(wprs.socket_dir(), explicit_xdg)

    # Reject a pre-existing symlink at the fallback directory path.
    os.rmdir(expected_dir)
    target_dir = os.path.join(tmp_root, 'symlink-target')
    os.mkdir(target_dir, 0o755)
    os.symlink(target_dir, expected_dir)
    self.enter_context(mock.patch.dict(os.environ, {'XDG_RUNTIME_DIR': ''}))
    with self.assertRaises(OSError) as cm:
      wprs.socket_dir()

    self.assertIn(cm.exception.errno, (errno.ELOOP, errno.ENOTDIR))

  def test_macos_long_tmpdir_truncates_hashed_sockets_and_ssh_control_path(
      self,
  ) -> None:
    long_tmpdir = '/var/folders/ab/cdefghijklmnopqrstuvwxyz123456/T'
    dest_hash = 'a1b2c3d4e5f60718' * 4
    uid = os.getuid()

    self.enter_context(mock.patch.object(sys, 'platform', 'darwin'))
    self.enter_context(mock.patch.object(wprs, '_UNIX_SUN_PATH_MAX', 103))
    self.enter_context(
        mock.patch.object(wprs, '_ensure_private_dir', autospec=True)
    )
    self.enter_context(
        mock.patch.dict(
            os.environ,
            {'XDG_RUNTIME_DIR': '', 'TMPDIR': long_tmpdir},
            clear=False,
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value=dest_hash,
        )
    )

    args = self.parse_args(['myhost', 'attach'])
    wprs_sock = wprs.get_wprs_socket_path(args)
    ctrl_sock = wprs.get_wprs_control_socket_path(args)
    audio_sock = wprs.get_audiofwd_socket_path(args)
    fido_sock = wprs.get_fidofwd_socket_path(args)
    shell_sock = wprs.get_shellfwd_socket_path(args)
    av_sync_shm = wprs._av_sync_shm_path_for_hash(dest_hash)

    expected_base = os.path.join(long_tmpdir, f'wprs-{uid}')
    self.assertEqual(
        wprs_sock, os.path.join(expected_base, f'wprs_{dest_hash[:16]}.sock')
    )
    self.assertEqual(
        ctrl_sock,
        os.path.join(expected_base, f'wprsc-ctrl_{dest_hash[:16]}.sock'),
    )
    for sock_path in (
        wprs_sock,
        ctrl_sock,
        audio_sock,
        fido_sock,
        shell_sock,
        av_sync_shm,
    ):
      self.assertLessEqual(len(os.fsencode(sock_path)), 103)

    # OpenSSH `%C` expands by 57 bytes, so long macOS TMPDIR falls back to /tmp.
    control_dir = wprs._ssh_control_socket_dir()
    self.assertEqual(control_dir, os.path.join('/tmp', f'wprs-ssh-{uid}'))
    control_path = wprs._ssh_control_path()
    self.assertEqual(control_path, os.path.join(control_dir, 'wprs-%C'))
    self.assertIn(f'ControlPath={control_path}', wprs.ssh_common_args())
    expanded_control_len = (
        len(os.fsencode(control_path.removesuffix('%C'))) + 57
    )
    self.assertLessEqual(expanded_control_len, 103)

  def test_macos_detached_wprsc_and_audiofwd_supervision_info_and_detach(
      self,
  ) -> None:
    dest_hash = 'macos_wawona_session_hash'
    fake_bin = self.enter_context(tempfile.TemporaryDirectory())
    fake_audiofwd = os.path.join(fake_bin, 'audiofwd')
    with open(fake_audiofwd, 'w', encoding='utf-8') as f:
      f.write('#!/bin/sh\nexit 0\n')

    os.chmod(fake_audiofwd, 0o755)

    self.enter_context(mock.patch.object(sys, 'platform', 'darwin'))
    self.enter_context(mock.patch.object(wprs, '_UNIX_SUN_PATH_MAX', 103))
    self.enter_context(
        mock.patch.object(shutil, 'which', autospec=True, return_value=None)
    )
    self.assertFalse(wprs.has_systemd_user())

    self.enter_context(
        mock.patch.object(
            wprs,
            'get_hashed_destination_params',
            autospec=True,
            return_value=dest_hash,
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'prepare_remote_attach',
            autospec=True,
            return_value='/run/user/1000',
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'remote_socket_dir',
            autospec=True,
            return_value='/run/user/1000',
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'query_capabilities',
            autospec=True,
            return_value=wprs.Capabilities(xwayland=False),
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(args=['ssh'], returncode=0),
        )
    )
    wprsc_proc = mock.create_autospec(subprocess.Popen, instance=True)
    wprsc_proc.pid = 8421
    audiofwd_proc = mock.create_autospec(subprocess.Popen, instance=True)
    audiofwd_proc.pid = 8422
    mock_popen = self.enter_context(
        mock.patch.object(
            subprocess,
            'Popen',
            autospec=True,
            side_effect=[wprsc_proc, audiofwd_proc],
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, '_read_proc_starttime', autospec=True, return_value='Mon Dec 21 00:00:00 2026'
        )
    )

    # Default attach on macOS forwards both wprs.sock and audiofwd.sock and
    # supervises detached wprsc + CoreAudio audiofwd with shared --av-sync-shm.
    args = self.parse_args([
        f'--audiofwd-path={fake_audiofwd}',
        'myhost',
        'attach',
    ])
    self.assertTrue(args.audio_forwarding)
    wprs.attach(args)

    self.assertEqual(len(mock_run.mock_calls), 2)
    check_cmd = mock_run.mock_calls[0].args[0]
    self.assertIn('-O', check_cmd)
    self.assertIn('check', check_cmd)
    forward_cmd = mock_run.mock_calls[1].args[0]
    self.assertIn('-O', forward_cmd)
    self.assertIn('forward', forward_cmd)
    self.assertTrue(any('audiofwd' in tok for tok in forward_cmd))
    self.assertEqual(len(mock_popen.mock_calls), 2)
    wprsc_cmd = mock_popen.mock_calls[0].args[0]
    audiofwd_cmd = mock_popen.mock_calls[1].args[0]
    self.assertEqual(wprsc_cmd[0], 'wprsc')
    self.assertEqual(audiofwd_cmd[0], fake_audiofwd)
    self.assertTrue(any(tok.startswith('--av-sync-shm=') for tok in wprsc_cmd))
    self.assertTrue(
        any(tok.startswith('--av-sync-shm=') for tok in audiofwd_cmd)
    )

    session_entry = wprs.find_session_by_hash(dest_hash)
    assert session_entry is not None
    _, record = session_entry
    self.assertEqual(record.supervisor, 'detached')
    self.assertEqual(record.pid, 8421)
    self.assertEqual(record.audiofwd_pid, 8422)

    # `wprs info` reports the active detached session without touching /proc.
    self.enter_context(
        mock.patch.object(wprs, 'is_pid_alive', autospec=True, return_value=True)
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_probe_local_binary',
            autospec=True,
            return_value={'path': '/opt/homebrew/bin/wprsc', 'error': None},
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_resolve_local_wprsd_binary_path',
            autospec=True,
            return_value=None,
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_check_ssh_control_master_silent',
            autospec=True,
            return_value=True,
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            '_probe_remote_doctor',
            autospec=True,
            return_value={'reachable': False, 'error': 'skipped'},
        )
    )
    snap, _ = wprs.collect_info_snapshot(self.parse_args(['info', 'myhost']))
    self.assertEqual(snap['local']['session']['supervisor'], 'detached')
    self.assertTrue(snap['local']['session']['alive'])
    self.assertEqual(snap['local']['session']['pid'], 8421)

    # `wprs detach` stops both detached audiofwd and wprsc and cleans record.
    mock_stop_pid = self.enter_context(
        mock.patch.object(wprs, 'stop_detached_pid', autospec=True)
    )
    wprs.detach(self.parse_args(['myhost', 'detach']))
    stopped_pids = [call.args[0] for call in mock_stop_pid.mock_calls]
    self.assertIn(8421, stopped_pids)
    self.assertIn(8422, stopped_pids)
    self.assertIsNone(wprs.find_session_by_hash(dest_hash))

  def test_macos_read_proc_starttime_uses_proc_pidinfo_without_subprocess(
      self,
  ) -> None:
    self.assertEqual(ctypes.sizeof(wprs._DarwinProcBsdInfo), 136)
    self.enter_context(mock.patch.object(sys, 'platform', 'darwin'))
    mock_run = self.enter_context(
        mock.patch.object(subprocess, 'run', autospec=True)
    )

    def fake_proc_pidinfo(
        pid: int, flavor: int, arg: int, buf_ptr: Any, size: int
    ) -> int:
      self.assertEqual(flavor, wprs._DARWIN_PROC_PIDTBSDINFO)
      self.assertEqual(arg, 0)
      self.assertEqual(size, 136)
      if pid != 4242:
        return 0

      info = ctypes.cast(
          buf_ptr, ctypes.POINTER(wprs._DarwinProcBsdInfo)
      ).contents
      info.pbi_start_tvsec = 1700000000
      info.pbi_start_tvusec = 4200
      return size

    self.enter_context(
        mock.patch.object(wprs, '_darwin_proc_pidinfo_fn', fake_proc_pidinfo)
    )
    self.assertEqual(wprs._read_proc_starttime(4242), '1700000000.004200')
    self.assertIsNone(wprs._read_proc_starttime(9999))
    self.assertEqual(mock_run.mock_calls, [])


if __name__ == '__main__':
  unittest.main()
