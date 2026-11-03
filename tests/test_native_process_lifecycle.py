"""Exercise native process ownership without building or running the solver."""

import json
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import pytest

from hornlab_metal_bem.metal import native

fcntl = pytest.importorskip("fcntl")


@pytest.mark.parametrize("graceful", [False, True])
def test_stopping_finished_unowned_helper_is_noop(monkeypatch, graceful):
    process = Mock(spec=subprocess.Popen)
    process.pid = 1234
    process.poll.return_value = 0
    killpg = Mock()
    monkeypatch.setattr(native.os, "killpg", killpg)

    native._stop_native_process(process, graceful=graceful)

    killpg.assert_not_called()
    process.kill.assert_not_called()
    process.terminate.assert_not_called()
    process.wait.assert_not_called()


@pytest.mark.parametrize("exited_before_stop", [False, True])
def test_stopping_native_group_ignores_eperm_after_exit(monkeypatch, exited_before_stop):
    process = Mock(spec=subprocess.Popen)
    process.pid = 5678
    process._native_pgid = 5678
    process.poll.return_value = 0
    if not exited_before_stop:
        process.poll.side_effect = [None, 0]
    killpg = Mock(side_effect=PermissionError(1, "Operation not permitted"))
    monkeypatch.setattr(native.os, "killpg", killpg)

    native._stop_native_process(process)

    killpg.assert_called_once_with(5678, 0 if exited_before_stop else signal.SIGKILL)


@pytest.mark.parametrize("graceful", [False, True])
def test_stopping_live_native_group_uses_recorded_pgid(monkeypatch, graceful):
    process = Mock(spec=subprocess.Popen)
    process.pid = 5678
    process._native_pgid = 5678
    process.poll.return_value = None
    killpg = Mock()
    monkeypatch.setattr(native.os, "killpg", killpg)

    native._stop_native_process(process, graceful=graceful)

    killpg.assert_called_once_with(5678, signal.SIGTERM if graceful else signal.SIGKILL)
    process.wait.assert_called_once_with(
        timeout=10.0 if graceful else native._NATIVE_PROCESS_KILL_TIMEOUT_S,
    )


def test_stopping_live_native_group_does_not_hide_permission_error(monkeypatch):
    process = Mock(spec=subprocess.Popen)
    process.pid = 5678
    process._native_pgid = 5678
    process.poll.return_value = None
    process.wait.side_effect = subprocess.TimeoutExpired("helper", 0.1)
    monkeypatch.setattr(native.os, "killpg", Mock(side_effect=PermissionError(1, "Operation not permitted")))

    with pytest.raises(PermissionError):
        native._stop_native_process(process)


@pytest.mark.parametrize("operation", ["command_timeout", "stream_cancel", "stream_timeout"])
def test_live_eperm_cleanup_is_bounded_through_native_wrapper(monkeypatch, tmp_path, operation):
    popen = subprocess.Popen
    processes = []

    def launch(*args, **kwargs):
        process = popen(*args, **kwargs)
        processes.append(process)
        wait = process.wait

        def bounded_wait(timeout=None):
            assert timeout is not None, "native cleanup attempted an unbounded wait"
            return wait(timeout=timeout)

        monkeypatch.setattr(process, "wait", bounded_wait)
        return process

    monkeypatch.setattr(native.subprocess, "Popen", launch)
    killpg = Mock(side_effect=PermissionError(1, "Operation not permitted"))
    monkeypatch.setattr(native.os, "killpg", killpg)
    command = [sys.executable, "-c", "import time; time.sleep(10)"]
    status = replace(
        native.discover_native_runtime(run_smoke_test=False),
        available=True, reasons=(), helper_executable_path=Path(sys.executable),
        backend_dir=tmp_path,
    )
    session = native.MetalNativeStandardSession(
        SimpleNamespace(runtime_status=status, manifest_path=tmp_path / "session.json", work_dir=tmp_path),
        None, owns_work_dir=False,
        runtime_config=native.MetalNativeRuntimeConfig(operation_timeout_s=0.02),
    )
    monkeypatch.setattr(native, "_native_helper_command", lambda *args: command)

    try:
        with pytest.raises((PermissionError, RuntimeError), match="Operation not permitted") as error:
            if operation == "command_timeout":
                native._run_native_command(command, cwd=tmp_path, timeout=0.02)
            else:
                session._run_native_helper_streaming(
                    "test", payload_path=tmp_path / "request", result_path=tmp_path / "result",
                    poll=lambda: operation == "stream_cancel",
                )
        assert "Check helper process permissions" in str(error.value)
        assert len(processes) == 1
        process = processes[0]
        assert process.poll() is not None, "direct child survived failed group cleanup"
        assert all(stream is None or stream.closed for stream in (process.stdin, process.stdout, process.stderr))
        assert killpg.call_args_list[0] == call(
            process.pid, signal.SIGTERM if operation == "stream_cancel" else signal.SIGKILL,
        )
    finally:
        for process in processes:
            process.kill()
            process.wait(timeout=2.0)
            for stream in (process.stdin, process.stdout, process.stderr):
                if stream is not None:
                    stream.close()


@pytest.mark.parametrize("failure", ["kill", "wait"])
def test_native_wrapper_closes_pipes_when_direct_cleanup_fails(monkeypatch, failure):
    process = MagicMock(spec=subprocess.Popen)
    process.pid = 5678
    process.__enter__.return_value = process
    process.stdin, process.stdout, process.stderr = Mock(), Mock(), Mock()
    process.poll.return_value = None
    process.wait.side_effect = subprocess.TimeoutExpired("helper", 0.1)
    if failure == "kill":
        process.kill.side_effect = PermissionError(1, "direct kill denied")
    group_error = PermissionError(1, "group kill denied")
    monkeypatch.setattr(native.subprocess, "Popen", Mock(return_value=process))
    monkeypatch.setattr(native.os, "killpg", Mock(side_effect=group_error))

    with pytest.raises(PermissionError, match="group kill denied"), native._native_helper_process(["helper"]):
        pass

    process.kill.assert_called_once_with()
    assert all(kwargs.get("timeout") is not None for args, kwargs in process.wait.call_args_list)
    process.__exit__.assert_not_called()
    for stream in (process.stdin, process.stdout, process.stderr):
        stream.close.assert_called_once_with()


@pytest.mark.parametrize("graceful", [False, True])
def test_eperm_waits_for_exiting_helper_without_retrying_group(monkeypatch, graceful):
    process = Mock(spec=subprocess.Popen)
    process.pid = process._native_pgid = 5678
    process.poll.return_value = None

    def finish(**kwargs):
        process.poll.return_value = 0
        return 0

    process.wait.side_effect = finish
    killpg = Mock(side_effect=PermissionError(1, "Operation not permitted"))
    monkeypatch.setattr(native.os, "killpg", killpg)

    native._stop_native_process(process, graceful=graceful)
    native._stop_native_process(process)

    killpg.assert_called_once_with(5678, signal.SIGTERM if graceful else signal.SIGKILL)
    process.wait.assert_called_once_with(timeout=0.1)
    process.kill.assert_not_called()
    process.terminate.assert_not_called()


def test_stream_stop_handles_eperm_while_helper_exits(monkeypatch, tmp_path):
    process = MagicMock(spec=subprocess.Popen)
    process.pid = 5678
    process.poll.return_value = None
    process.__enter__.return_value = process
    process.stdin = process.stdout = process.stderr = None

    def finish(**kwargs):
        process.poll.return_value = 0
        return 0

    process.wait.side_effect = finish
    monkeypatch.setattr(native.subprocess, "Popen", Mock(return_value=process))
    killpg = Mock(side_effect=PermissionError(1, "Operation not permitted"))
    monkeypatch.setattr(native.os, "killpg", killpg)
    status = replace(
        native.discover_native_runtime(run_smoke_test=False),
        available=True, reasons=(), helper_executable_path=Path(sys.executable),
        backend_dir=tmp_path,
    )
    session = native.MetalNativeStandardSession(
        SimpleNamespace(runtime_status=status, manifest_path=tmp_path / "session.json", work_dir=tmp_path),
        None, owns_work_dir=False, runtime_config=native.MetalNativeRuntimeConfig(persistent_helper=False),
    )

    assert session._run_native_helper_streaming(
        "test", payload_path=tmp_path / "request", result_path=tmp_path / "result",
        poll=lambda: True,
    ) is False

    killpg.assert_called_once_with(5678, signal.SIGTERM)
    process.wait.assert_called_once_with(timeout=0.1)


@pytest.mark.parametrize("pgid", [0, -1, 1234])
@pytest.mark.parametrize("graceful", [False, True])
def test_invalid_group_ownership_only_stops_helper(monkeypatch, pgid, graceful):
    process = Mock(spec=subprocess.Popen)
    process.pid = 5678
    process._native_pgid = pgid
    process.poll.return_value = None
    killpg = Mock()
    monkeypatch.setattr(native.os, "killpg", killpg)

    native._stop_native_process(process, graceful=graceful)

    killpg.assert_not_called()
    (process.terminate if graceful else process.kill).assert_called_once_with()


@pytest.mark.parametrize("error", [ProcessLookupError, PermissionError])
def test_finished_group_is_not_probed_again(monkeypatch, error):
    process = Mock(spec=subprocess.Popen)
    process.pid = process._native_pgid = 5678
    process.poll.return_value = 0
    killpg = Mock(side_effect=error())
    monkeypatch.setattr(native.os, "killpg", killpg)

    native._stop_native_process(process, graceful=True)
    native._stop_native_process(process)

    killpg.assert_called_once_with(5678, 0)


def test_group_disappearing_between_probe_and_signal_is_not_retried(monkeypatch):
    process = Mock(spec=subprocess.Popen)
    process.pid = process._native_pgid = 5678
    process.poll.return_value = 0
    killpg = Mock(side_effect=[None, ProcessLookupError()])
    monkeypatch.setattr(native.os, "killpg", killpg)

    native._stop_native_process(process, graceful=True)
    native._stop_native_process(process)

    assert killpg.call_args_list == [call(5678, 0), call(5678, signal.SIGTERM)]


@pytest.mark.parametrize("graceful", [False, True])
def test_stopping_unowned_live_helper_does_not_signal_group(monkeypatch, graceful):
    process = Mock(spec=subprocess.Popen)
    process.pid = 1234
    process.poll.return_value = None
    killpg = Mock()
    monkeypatch.setattr(native.os, "killpg", killpg)

    native._stop_native_process(process, graceful=graceful)

    killpg.assert_not_called()
    (process.terminate if graceful else process.kill).assert_called_once_with()


@pytest.mark.parametrize("returncode", [0, 1])
@pytest.mark.parametrize("timeout", [None, 0.2])
@pytest.mark.parametrize("deny_group_probe", [False, True])
def test_exited_launcher_cannot_hold_operation_open(
    monkeypatch, tmp_path, returncode, timeout, deny_group_probe,
):
    pid_path = tmp_path / "child.pid"
    launcher = tmp_path / "launcher.py"
    child = (
        "import os, pathlib, time\n"
        f"pathlib.Path({str(pid_path)!r}).write_text(str(os.getpid()))\n"
        "while True: time.sleep(60)\n"
    )
    launcher.write_text(
        "import pathlib, subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-c', {child!r}])\n"
        f"while not pathlib.Path({str(pid_path)!r}).exists(): time.sleep(0.005)\n"
        "print('launcher ended')\n"
        f"sys.exit({returncode})\n"
    )
    finished = threading.Event()
    results = []
    errors = []
    processes = []
    drains = []
    popen = subprocess.Popen

    def launch(*args, **kwargs):
        process = popen(*args, **kwargs)
        processes.append(process)
        # Enter pipe draining with an exited leader and a live descendant.
        process.wait(timeout=2.0)
        communicate = process.communicate
        started = time.monotonic()

        def capture(**kwargs):
            drains.append((time.monotonic() - started, kwargs.get("timeout")))
            return communicate(**kwargs)

        monkeypatch.setattr(process, "communicate", capture)
        return process

    monkeypatch.setattr(native.subprocess, "Popen", launch)
    monkeypatch.setattr(native, "_NATIVE_PROCESS_KILL_TIMEOUT_S", 0.2)
    if deny_group_probe:
        killpg = Mock(side_effect=PermissionError(1, "Operation not permitted"))
        monkeypatch.setattr(native.os, "killpg", killpg)

    def run():
        try:
            results.append(native._run_native_command([sys.executable, str(launcher)], cwd=tmp_path, timeout=timeout))
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
            errors.append(exc)
        finally:
            finished.set()

    worker = threading.Thread(target=run)
    worker.start()
    try:
        assert finished.wait(1.0), "exited launcher's descendant still holds output pipes open"
        assert len(processes) == 1
        process = processes[0]
        assert process.returncode == returncode
        assert process.stdout.closed and process.stderr.closed
        assert len(drains) == 2
        elapsed, drain_timeout = drains[-1]
        assert drain_timeout is not None
        assert 0.0 <= drain_timeout <= native._NATIVE_PROCESS_KILL_TIMEOUT_S
        if timeout is not None:
            assert elapsed + drain_timeout <= timeout + 0.01
        if deny_group_probe:
            assert not results, "incomplete cleanup must not report successful completion"
            assert len(errors) == 1
            assert isinstance(errors[0], RuntimeError)
            assert "cleanup" in str(errors[0]) and "pipes" in str(errors[0])
            assert "Stop any remaining helper processes" in str(errors[0])
            killpg.assert_called_once_with(process.pid, 0)
        else:
            assert not errors
            assert results[0].returncode == returncode
            assert results[0].stdout == "launcher ended\n"
    finally:
        if pid_path.exists():
            try:
                os.kill(int(pid_path.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass
        worker.join(2)
        assert not worker.is_alive()


@pytest.mark.parametrize("operation", [
    "stream_cancel", "stream_error", "stream_timeout",
    "operation_timeout", "smoke_timeout", "validation_timeout", "preparation_timeout",
])
def test_native_launcher_descendants_stop_with_operation(monkeypatch, tmp_path, operation):
    pid_path = tmp_path / "child.pid"
    lock_path = tmp_path / "child.lock"
    child = (
        "import fcntl, os, pathlib, signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f"lock = open({str(lock_path)!r}, 'w')\n"
        "fcntl.flock(lock, fcntl.LOCK_EX)\n"
        f"pathlib.Path({str(pid_path)!r}).write_text(str(os.getpid()))\n"
        "time.sleep(10)\n"
    )
    launcher = tmp_path / "launcher.py"
    launcher.write_text(
        f"#!{sys.executable}\n"
        "import subprocess, sys\n"
        f"subprocess.Popen([sys.executable, '-c', {child!r}]).wait()\n"
    )
    launcher.chmod(0o755)
    timeout_s = 0.4
    status = replace(
        native.discover_native_runtime(run_smoke_test=False),
        available=True, reasons=(), helper_executable_path=launcher,
        backend_dir=tmp_path,
    )
    config = native.MetalNativeRuntimeConfig(operation_timeout_s=timeout_s, smoke_timeout_s=timeout_s)
    session = native.MetalNativeStandardSession(
        SimpleNamespace(runtime_status=status, manifest_path=tmp_path / "session.json", work_dir=tmp_path),
        None, owns_work_dir=False, runtime_config=config,
    )

    def poll():
        if not pid_path.exists():
            return False
        if operation == "stream_error":
            raise ValueError("callback failed")
        return operation == "stream_cancel"

    try:
        if operation.startswith("stream"):
            if operation == "stream_cancel":
                assert session._run_native_helper_streaming(
                    "test", payload_path=Path("request"), result_path=tmp_path / "result", poll=poll,
                ) is False
            else:
                with pytest.raises((RuntimeError, ValueError), match="timed out|callback failed"):
                    session._run_native_helper_streaming(
                        "test", payload_path=Path("request"), result_path=tmp_path / "result", poll=poll,
                    )
        elif operation == "operation_timeout":
            with pytest.raises(RuntimeError, match="timed out"):
                session._run_native_helper("test", payload_path=Path("request"), result_path=tmp_path / "result")
        elif operation == "smoke_timeout":
            ok, _error = native._run_native_smoke_test(status, timeout_s=timeout_s)
            assert not ok
        elif operation == "preparation_timeout":
            sources = tmp_path / "Sources" / "HornlabMetalBemNative"
            sources.mkdir(parents=True)
            (tmp_path / "Package.swift").write_text("// test package\n")
            (sources / "main.swift").write_text("// test source\n")
            status = replace(
                status, helper_executable_path=None, swift_path=str(launcher),
                native_package_dir=tmp_path, is_apple_silicon=True,
            )
            with pytest.raises(RuntimeError, match="Failed to prepare"):
                native._prepare_native_helper(status, config)
        else:
            monkeypatch.setattr(native, "assert_native_runtime_available", lambda *a, **kw: status)
            with pytest.raises(RuntimeError, match="Failed to launch"):
                native.validate_session_with_native_helper(tmp_path / "session.json", tmp_path / "result", config)

        assert pid_path.exists(), "the descendant did not start"
        # A released advisory lock proves the descendant has exited, including
        # when the OS has not reaped its zombie yet. It ignores SIGTERM above.
        with lock_path.open("w") as lock:
            deadline = time.monotonic() + 1.0
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        pytest.fail("launcher descendant survived native operation cleanup")
                    time.sleep(0.01)
    finally:
        # This PID belongs only to the descendant started by this test.
        if pid_path.exists():
            try:
                os.kill(int(pid_path.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass


@pytest.mark.parametrize("returncode", [0, 7])
def test_resolved_helper_preserves_process_and_io(monkeypatch, tmp_path, returncode):
    arguments_path = tmp_path / "arguments.json"
    executable = tmp_path / "native stand-in"
    stdout = "native stdout\n" * 10000
    stderr = "native stderr\n" * 10000
    executable.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        f"pathlib.Path({str(arguments_path)!r}).write_text(json.dumps({{\n"
        "    'args': sys.argv[1:], 'pid': os.getpid(), 'pgid': os.getpgrp(),\n"
        "    'env': os.environ['HORNLAB_METAL_BEM_TEST_VALUE'],\n"
        "}))\n"
        f"sys.stdout.write({stdout!r})\n"
        f"sys.stderr.write({stderr!r})\n"
        f"sys.exit({returncode})\n"
    )
    executable.chmod(0o755)
    monkeypatch.setenv("HORNLAB_METAL_BEM_TEST_VALUE", "preserved")
    status = replace(
        native.discover_native_runtime(run_smoke_test=False),
        helper_executable_path=executable,
    )
    args = ["validate_session", "request with spaces.json", "result.json"]
    with native._native_helper_process(
        native._native_helper_command(status, *args), cwd=tmp_path,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    ) as process:
        actual_stdout, actual_stderr = process.communicate(timeout=10.0)
        assert process.returncode == returncode
        assert actual_stdout == stdout
        assert actual_stderr == stderr
        assert json.loads(arguments_path.read_text()) == {
            "args": args,
            "pid": process.pid,
            "pgid": process.pid,
            "env": "preserved",
        }


@pytest.mark.parametrize("operation", ["one_shot", "streaming", "smoke", "validation"])
def test_incomplete_source_install_cannot_launch_foundation_descendants(
    monkeypatch, tmp_path, operation,
):
    entrypoint = tmp_path / "HornlabMetalBemNative.swift"
    entrypoint.write_text("// packaged script without its SwiftPM sources\n")
    pid_path = tmp_path / "foundation-child.pid"
    executable = tmp_path / "swift stand-in"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import os, pathlib, time\n"
        f"pathlib.Path({str(pid_path)!r}).write_text(str(os.getpid()))\n"
        "time.sleep(10)\n"
    )
    executable.chmod(0o755)
    monkeypatch.setenv("HORNLAB_METAL_BEM_SWIFT", str(executable))
    # A stale status must not re-enable the old Foundation launcher, even when
    # Swift and its real packaged entrypoint are both present.
    status = replace(
        native.discover_native_runtime(run_smoke_test=False),
        available=True, reasons=(), helper_executable_path=None,
        swift_path=str(executable), native_entrypoint=entrypoint, backend_dir=tmp_path,
    )
    config = native.MetalNativeRuntimeConfig(operation_timeout_s=5.0, smoke_timeout_s=5.0)
    session = native.MetalNativeStandardSession(
        SimpleNamespace(runtime_status=status, manifest_path=tmp_path / "session.json", work_dir=tmp_path),
        None, owns_work_dir=False, runtime_config=config,
    )
    try:
        if operation == "smoke":
            ok, error = native._run_native_smoke_test(status, timeout_s=5.0)
            assert not ok
            assert "Build the native helper" in error
            assert "HORNLAB_METAL_BEM_NATIVE" in error
        else:
            with pytest.raises(RuntimeError, match="Build the native helper"):
                if operation == "one_shot":
                    session._run_native_helper("test", payload_path=Path("request"), result_path=tmp_path / "result")
                elif operation == "streaming":
                    session._run_native_helper_streaming(
                        "test", payload_path=Path("request"), result_path=tmp_path / "result", poll=lambda: False,
                    )
                else:
                    monkeypatch.setattr(native, "assert_native_runtime_available", lambda *a, **kw: status)
                    native.validate_session_with_native_helper(tmp_path / "session.json", tmp_path / "result", config)
        assert not pid_path.exists(), "the Foundation fallback was launched"
    finally:
        if pid_path.exists():
            try:
                os.kill(int(pid_path.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass
