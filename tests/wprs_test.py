"""Unit tests for the wprs launcher script."""

import argparse
import contextlib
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
import time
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
    self.runtime_dir = self.enter_context(tempfile.TemporaryDirectory())
    self.state_dir = self.enter_context(tempfile.TemporaryDirectory())
    self.enter_context(
        mock.patch.dict(
            os.environ,
            {
                'XDG_RUNTIME_DIR': self.runtime_dir,
                'XDG_STATE_HOME': self.state_dir,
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

    other_dir = self.enter_context(tempfile.TemporaryDirectory())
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
                wprs.ssh_common_args() + ['-p', '2222', '-G', 'myhost'],
                env=os.environ,
                check=True,
                start_new_session=True,
                capture_output=True,
                text=True,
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
                wprs.ssh_common_args() + ['-O', 'exit', 'myhost'],
                env=os.environ,
            )
        ],
    )

  def test_start_ssh_tunnel_keeps_tty_attached_for_initial_auth(self) -> None:
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(args=['ssh'], returncode=0),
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
                wprs.ssh_common_args() + ['-f', '-N', '-T', '-p', '2222', 'myhost'],
                env=os.environ,
                check=True,
            )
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
    self.assertEqual(out, tmp_dir)

  def test_probe_falls_back_to_tmp_when_all_unset_or_missing(self) -> None:
    fake_bin = self._make_fake_id_bin_dir('999999999')
    out = self._run_probe_locally({
        'PATH': f'{fake_bin}:{os.environ["PATH"]}',
        'TMPDIR': '/nonexistent/wprs-tmp-dir',
    })
    self.assertEqual(out, '/tmp')

  def test_remote_socket_dir_caches_and_rejects_invalid_paths(self) -> None:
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
    self.assertEqual(wprs.remote_socket_dir(args_b), '/tmp')

    args_c = self.parse_args(['host-c', 'attach'])
    self.assertEqual(wprs.remote_socket_dir(args_c), '/tmp')

    # Exactly 3 SSH calls total across 4 lookups (host-a was cached).
    self.assertEqual(len(mock_run.mock_calls), 3)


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

    def fake_popen(
        cmd: list[str], **_kwargs: object
    ) -> subprocess.Popen[bytes]:
      captured_ssh_cmds.append(cmd)
      return real_popen(['sh', '-c', cmd[-1]])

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
            ' "$PULSE_SERVER" "$CUSTOM_VAR" "$OTHER" "$1" > "$2";'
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
    self.assertEqual(ssh_cmd[:-1], wprs.ssh_common_args() + ['myhost'])

    with open(os.path.join(remote_dir, 'out.txt'), 'r', encoding='utf-8') as f:
      output = f.read().strip()

    self.assertEqual(
        output,
        f'{remote_dir}|wprs-0|:100|unix:{remote_dir}/wprs-pulse'
        '|value with spaces|1|hello world; $HOME',
    )
    expected_pidfile = f'{remote_dir}/wprs-cmd-0123456789abcdef.pid'
    self.assertFalse(os.path.exists(expected_pidfile))

  def test_start_remote_command_ctrl_c_sends_sigint_and_exits_130(
      self,
  ) -> None:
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
    self.assertEqual(sigint_cmd[:-1], wprs.ssh_common_args() + ['myhost'])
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

  def test_forward_pulse_sock_quotes_remote_path_with_spaces(self) -> None:
    self.enter_context(
        mock.patch.object(
            wprs, 'remote_socket_dir', autospec=True, return_value='/tmp/my dir'
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'pulse_socket', autospec=True, return_value='/run/pulse/native'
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
    wprs.forward_pulse_sock(args)

    expected_rm_remote = shlex.join(['rm', '-fv', '/tmp/my dir/wprs-pulse'])
    self.assertEqual(
        mock_run.mock_calls,
        [
            mock.call(
                wprs.ssh_common_args() + ['myhost', expected_rm_remote],
                env=os.environ,
            ),
            mock.call(
                wprs.ssh_common_args()
                + [
                    '-O', 'forward',
                    '-R', '/tmp/my dir/wprs-pulse:/run/pulse/native',
                    'myhost',
                ],
                env=os.environ,
                check=True,
            ),
        ],
    )

  def test_forward_wprs_sock_forwards_only_wprs_socket(self) -> None:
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
    wprs.forward_wprs_sock(args)

    self.assertEqual(
        mock_run.mock_calls,
        [
            mock.call(
                wprs.ssh_common_args()
                + [
                    '-O', 'forward',
                    '-L', f'{wprs.get_wprs_socket_path(args)}:/run/user/7/wprs.sock',
                    'myhost',
                ],
                env=os.environ,
                check=True,
            )
        ],
    )

  def test_cancel_socket_forwards_sends_cancel_for_wprs_and_pulse(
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
    self.enter_context(
        mock.patch.object(
            wprs, 'pulse_socket', autospec=True, return_value='/run/pulse/native'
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
                wprs.ssh_common_args()
                + [
                    '-O', 'cancel',
                    '-L', f'{wprs.get_wprs_socket_path(args)}:/run/user/7/wprs.sock',
                    '-R', '/run/user/7/wprs-pulse:/run/pulse/native',
                    'myhost',
                ],
                env=os.environ,
            )
        ],
    )

  def test_create_ssh_auth_sock_symlink_quotes_remote_path(self) -> None:
    remote_dir = self.enter_context(tempfile.TemporaryDirectory(prefix='wprs dir '))
    self.enter_context(
        mock.patch.object(
            wprs, 'remote_socket_dir', autospec=True, return_value=remote_dir
        )
    )
    real_run = subprocess.run

    def fake_run(
        cmd: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
      return real_run(
          ['sh', '-c', cmd[-1]],
          env={'PATH': os.environ['PATH'], 'SSH_AUTH_SOCK': '/tmp/agent.sock'},
          check=True,
          text=True,
      )

    self.enter_context(
        mock.patch.object(subprocess, 'run', autospec=True, side_effect=fake_run)
    )
    args = self.parse_args(['myhost', 'attach'])
    wprs.create_ssh_auth_sock_symlink(args)

    symlink_path = os.path.join(remote_dir, 'wprs-ssh-auth.sock')
    self.assertTrue(os.path.islink(symlink_path))
    self.assertEqual(os.readlink(symlink_path), '/tmp/agent.sock')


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
    ctrl_sock = wprs.get_wprs_control_socket_path(args)
    for sock_path in (wprs_sock, ctrl_sock):
      with open(sock_path, 'w', encoding='utf-8') as f:
        f.write('')

    events: list[str] = []

    def record_start(_args: argparse.Namespace) -> None:
      # Stale forwarded wprs.sock must be removed before tunnel start, while
      # wprsc's local control socket must stay untouched by SSH tunnel setup.
      self.assertFalse(os.path.exists(wprs_sock))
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
            'forward_sockets',
            autospec=True,
            side_effect=lambda _args: events.append('forward_sockets'),
        )
    )
    self.enter_context(
        mock.patch.object(
            wprs,
            'create_ssh_auth_sock_symlink',
            autospec=True,
            side_effect=lambda _args: events.append('symlink'),
        )
    )
    expected_caps = wprs.Capabilities(xwayland=True)
    self.enter_context(
        mock.patch.object(
            wprs, 'maybe_start_wprsc', autospec=True, return_value=expected_caps
        )
    )

    caps = wprs.attach(args)

    self.assertEqual(caps, expected_caps)
    self.assertEqual(
        events,
        ['start_ssh_tunnel', 'wait_for_ssh_tunnel', 'forward_sockets', 'symlink'],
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
    ctrl_sock = wprs.get_wprs_control_socket_path(args)
    for sock_path in (wprs_sock, ctrl_sock):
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
    self.enter_context(
        mock.patch.object(wprs, 'create_ssh_auth_sock_symlink', autospec=True)
    )
    expected_caps = wprs.Capabilities(xwayland=True)
    self.enter_context(
        mock.patch.object(
            wprs, 'maybe_start_wprsc', autospec=True, return_value=expected_caps
        )
    )

    caps = wprs.attach(args)

    self.assertEqual(caps, expected_caps)
    self.assertFalse(os.path.exists(wprs_sock))
    self.assertTrue(os.path.exists(ctrl_sock))
    self.assertEqual(mock_sleep.mock_calls, [mock.call(0.25)])
    self.assertEqual(mock_cancel.mock_calls, [mock.call(args)])
    self.assertEqual(
        mock_forward.mock_calls, [mock.call(args), mock.call(args)]
    )
    self.assertEqual(mock_detach.mock_calls, [])
    self.assertEqual(mock_start.mock_calls, [])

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
    self.enter_context(
        mock.patch.object(wprs, 'create_ssh_auth_sock_symlink', autospec=True)
    )
    expected_caps = wprs.Capabilities(xwayland=False)
    self.enter_context(
        mock.patch.object(
            wprs, 'maybe_start_wprsc', autospec=True, return_value=expected_caps
        )
    )

    args = self.parse_args(['myhost', 'attach'])
    caps = wprs.attach(args)

    self.assertEqual(caps, expected_caps)
    self.assertEqual(mock_cancel.mock_calls, [mock.call(args)])
    self.assertEqual(mock_detach.mock_calls, [mock.call(args)])
    self.assertEqual(mock_start.mock_calls, [mock.call(args)])
    self.assertEqual(mock_wait.mock_calls, [mock.call(args)])
    self.assertEqual(
        mock_forward.mock_calls,
        [mock.call(args), mock.call(args), mock.call(args)],
    )

  def test_attach_skips_cancel_when_tunnel_died_during_forward(self) -> None:
    self.enter_context(
        mock.patch.object(
            wprs,
            'check_ssh_tunnel',
            autospec=True,
            side_effect=[True, False],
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
        mock.patch.object(wprs, 'create_ssh_auth_sock_symlink', autospec=True)
    )
    self.enter_context(
        mock.patch.object(
            wprs, 'maybe_start_wprsc', autospec=True, return_value=None
        )
    )

    args = self.parse_args(['myhost', 'attach'])
    wprs.attach(args)

    self.assertEqual(mock_cancel.mock_calls, [])
    self.assertEqual(mock_detach.mock_calls, [mock.call(args)])
    self.assertEqual(mock_start.mock_calls, [mock.call(args)])
    self.assertEqual(mock_wait.mock_calls, [mock.call(args)])
    self.assertEqual(
        mock_forward.mock_calls, [mock.call(args), mock.call(args)]
    )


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
                  text=True,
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
                text=True,
                timeout=5,
            ),
        ],
    )

    session_path = wprs.session_file_path('myhost', dest_hash)
    self.assertEqual(wprs.load_session_file(session_path), record)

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
            wprs, 'is_systemd_unit_active', autospec=True, return_value=True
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

  def _save_existing_session(
      self,
      args: argparse.Namespace,
      dest_hash: str,
      cmd: list[str],
      *,
      wayland_debug: bool = False,
  ) -> None:
    record = wprs.SessionRecord(
        version=1,
        destination=args.destination,
        destination_hash=dest_hash,
        supervisor='systemd',
        unit_name=wprs.systemd_unit_name(dest_hash),
        pid=2222,
        log_file=None,
        socket_path=wprs.get_wprs_socket_path(args),
        control_socket_path=wprs.get_wprs_control_socket_path(args),
        wprsc_cmd=cmd,
        wprsc_env=wprs.wprsc_env(wayland_debug),
        ssh_tunnel_args=[],
        started_at='2026-12-06T23:00:00Z',
    )
    wprs.save_session_record(record)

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
    ]
    self._save_existing_session(args, dest_hash, cmd, wayland_debug=False)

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
    self.assertEqual(mock_caps.mock_calls, [mock.call(args)])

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
    ]
    self._save_existing_session(old_args, dest_hash, old_cmd)

    new_args = self.parse_args(['--wprsc-args=--foo', 'myhost', 'attach'])
    expected_new_cmd = [
        'wprsc',
        '--foo',
        f'--socket={wprs.get_wprs_socket_path(new_args)}',
        f'--control-socket={wprs.get_wprs_control_socket_path(new_args)}',
    ]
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
    self.enter_context(
        mock.patch.object(
            wprs, 'query_capabilities', autospec=True, return_value=None
        )
    )

    wprs.maybe_start_wprsc(new_args)

    self.assertEqual(mock_stop.mock_calls, [mock.call(new_args)])
    self.assertEqual(
        mock_start.mock_calls, [mock.call(new_args, expected_new_cmd, False)]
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
    ]
    self._save_existing_session(args, dest_hash, cmd, wayland_debug=False)

    mock_alive = self.enter_context(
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
    self.enter_context(
        mock.patch.object(
            wprs, 'query_capabilities', autospec=True, return_value=None
        )
    )

    wprs.maybe_start_wprsc(args)
    self.assertEqual(mock_stop.mock_calls, [mock.call(args)])
    self.assertEqual(mock_start.mock_calls, [mock.call(args, cmd, True)])

    # Same cmd/env, but session is dead -> must restart.
    mock_stop.reset_mock()
    mock_start.reset_mock()
    mock_alive.return_value = False
    args_off = self.parse_args(['myhost', 'attach'])
    wprs.maybe_start_wprsc(args_off)
    self.assertEqual(mock_stop.mock_calls, [mock.call(args_off)])
    self.assertEqual(mock_start.mock_calls, [mock.call(args_off, cmd, False)])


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
      ssh_tunnel_args: list[str] | None = None,
      started_at: str = '2026-12-06T23:00:00Z',
  ) -> tuple[str, Any]:
    record = wprs.SessionRecord(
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
        wprsc_cmd=['wprsc'],
        wprsc_env={'WAYLAND_DEBUG': '0', 'RUST_BACKTRACE': '1'},
        ssh_tunnel_args=ssh_tunnel_args or [],
        started_at=started_at,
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
            side_effect=lambda rec: rec.destination == 'alpha',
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
            'DESTINATION  STATUS   SUPERVISOR  TARGET                           STARTED',
            'alpha        active   systemd     wprs-wprsc-111111111111.service  2026-12-06T23:00:00Z',
            'zeta         stopped  detached    pid=7777                         2026-12-06T22:50:00Z',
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
    self.assertEqual(mock_stop_detached.mock_calls, [mock.call(2002)])
    self.assertEqual(
        mock_run.mock_calls,
        [
            mock.call(
                wprs.ssh_common_args() + ['-p', '2222', '-O', 'exit', 'host-a'],
                env=os.environ,
            ),
            mock.call(
                wprs.ssh_common_args() + ['-O', 'exit', 'host-b'],
                env=os.environ,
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
        mock_stop_detached.mock_calls, [mock.call(3001), mock.call(3002)]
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

    # Destinations literally named after top-level subcommands still work.
    parsed_weird_attach = self.parse_args(['list', 'attach'])
    self.assertEqual(parsed_weird_attach.subcommands, 'attach')
    self.assertEqual(parsed_weird_attach.destination, 'list')

    parsed_weird_run = self.parse_args(['detach', 'run', 'xterm', 'arg1'])
    self.assertEqual(parsed_weird_run.subcommands, 'run')
    self.assertEqual(parsed_weird_run.destination, 'detach')
    self.assertEqual(parsed_weird_run.remote_command, 'xterm')
    self.assertEqual(parsed_weird_run.argument, ['arg1'])

    parsed_weird_detach = self.parse_args(['logs', 'detach'])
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


if __name__ == '__main__':
  unittest.main()
