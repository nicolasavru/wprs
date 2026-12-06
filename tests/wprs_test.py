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
from typing import TypeVar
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
    self.enter_context(
        mock.patch.dict(
            os.environ,
            {
                'XDG_RUNTIME_DIR': self.runtime_dir,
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

  def test_stop_ssh_tunnel_unlinks_control_socket_when_wprs_socket_missing(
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
    with open(ctrl_sock, 'w', encoding='utf-8') as f:
      f.write('')

    self.assertFalse(os.path.exists(wprs_sock))
    self.assertTrue(os.path.exists(ctrl_sock))

    wprs.stop_ssh_tunnel(args)

    self.assertFalse(os.path.exists(ctrl_sock))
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
    self.assertEqual(
        ssh_cmd[:-1], wprs.ssh_common_args(persist=False) + ['--', 'myhost']
    )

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
                wprs.ssh_common_args(persist=False)
                + ['--', 'myhost', expected_rm_remote],
                env=os.environ,
            ),
            mock.call(
                wprs.ssh_common_args(persist=False)
                + [
                    '-O', 'forward',
                    '-R', '/tmp/my dir/wprs-pulse:/run/pulse/native',
                    '--', 'myhost',
                ],
                env=os.environ,
                check=True,
                timeout=wprs._SSH_MUX_TIMEOUT_S,
            ),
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
                wprs.ssh_common_args(persist=False)
                + [
                    '-O', 'cancel',
                    '-L', f'{wprs.get_wprs_socket_path(args)}:/run/user/7/wprs.sock',
                    '-L', f'{wprs.get_wprs_control_socket_path(args)}:/run/user/7/wprsc-ctrl.sock',
                    '-R', '/run/user/7/wprs-pulse:/run/pulse/native',
                    '--', 'myhost',
                ],
                env=os.environ,
                timeout=wprs._SSH_MUX_TIMEOUT_S,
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

  def test_attach_unlinks_stale_sockets_and_waits_before_forwarding(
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
      # Both stale local sockets must already be removed before tunnel start.
      self.assertFalse(os.path.exists(wprs_sock))
      self.assertFalse(os.path.exists(ctrl_sock))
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
    with open(wprs_sock, 'w', encoding='utf-8') as f:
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
            wprs, 'pulse_socket', autospec=True, return_value='/run/pulse/native'
        )
    )
    mock_run = self.enter_context(
        mock.patch.object(
            subprocess,
            'run',
            autospec=True,
            return_value=subprocess.CompletedProcess(
                args=['ssh'], returncode=0, stdout='/run/user/1\n'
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
    wprs.forward_sockets(args)
    wprs.cancel_socket_forwards(args)
    wprs.create_ssh_auth_sock_symlink(args)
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
    args = self.parse_args(['myhost', 'attach'])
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
          [sys.executable, driver],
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
        [sys.executable, '-c', code],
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


if __name__ == '__main__':
  unittest.main()
