"""Exercise native process ownership without building or running the solver."""

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from hornlab_metal_bem.metal import native

fcntl = pytest.importorskip("fcntl")


@pytest.fixture(scope="module")
def packaged_swift_launcher(tmp_path_factory):
    if sys.platform != "darwin":
        pytest.skip("the packaged Swift fallback requires macOS")
    swift = shutil.which("swift")
    if swift is None:
        pytest.skip("Swift is unavailable")
    # Keep interpreter caches inside the test directory, shared across cases.
    cache = tmp_path_factory.mktemp("swift-module-cache")
    return swift, Path(native.__file__).with_name("HornlabMetalBemNative.swift"), cache


@pytest.mark.parametrize("returncode", [0, 1])
def test_exited_launcher_cannot_hold_unbounded_operation_open(tmp_path, returncode):
    pid_path = tmp_path / "child.pid"
    launcher = tmp_path / "launcher.py"
    child = (
        "import os, pathlib, time\n"
        f"pathlib.Path({str(pid_path)!r}).write_text(str(os.getpid()))\n"
        "time.sleep(10)\n"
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

    def run():
        try:
            results.append(native._run_native_command([sys.executable, str(launcher)], cwd=tmp_path, timeout=None))
        finally:
            finished.set()

    worker = threading.Thread(target=run)
    worker.start()
    try:
        assert finished.wait(1.0), "exited launcher's descendant still holds output pipes open"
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
    "operation_timeout", "smoke_timeout", "validation_timeout",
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
        SimpleNamespace(runtime_status=status, manifest_path=tmp_path / "session.json"),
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
def test_source_fallback_cannot_launch_foundation_descendants(
    monkeypatch, tmp_path, packaged_swift_launcher, operation,
):
    swift, entrypoint, cache = packaged_swift_launcher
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
    monkeypatch.setenv("CLANG_MODULE_CACHE_PATH", str(cache))
    # A stale status must not re-enable the old Foundation launcher, even when
    # Swift and its real packaged entrypoint are both present.
    status = replace(
        native.discover_native_runtime(run_smoke_test=False),
        available=True, reasons=(), helper_executable_path=None,
        swift_path=swift, native_entrypoint=entrypoint, backend_dir=tmp_path,
    )
    config = native.MetalNativeRuntimeConfig(operation_timeout_s=5.0, smoke_timeout_s=5.0)
    session = native.MetalNativeStandardSession(
        SimpleNamespace(runtime_status=status, manifest_path=tmp_path / "session.json"),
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
