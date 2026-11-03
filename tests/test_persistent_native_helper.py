"""Process ownership and protocol tests; no Metal device or solve required."""
from __future__ import annotations

import json
import os
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hornlab_metal_bem.metal import native


@pytest.fixture
def helper(tmp_path):
    path = tmp_path / "helper"
    path.write_text(f"#!{sys.executable}\n" + '''
import json
import os
from pathlib import Path
import subprocess
import sys
import time

def run(op, manifest, payload, result):
    data = json.loads(Path(payload).read_text())
    if data.get("child"):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        # Publish readiness only after the PID is complete, before cancellation.
        pid_path = Path(data["child"])
        pid_path.with_suffix(".tmp").write_text(str(child.pid))
        pid_path.with_suffix(".tmp").replace(pid_path)
    if data.get("crash"):
        os._exit(17)
    if data.get("hang"):
        time.sleep(60)
    if data.get("error"):
        raise ValueError("bad request; correct the payload")
    sys.stderr.write("e" * data.get("stderr_bytes", 0))
    if not data.get("missing_result"):
        Path(result).write_text(json.dumps({"value": data.get("value", 0)}))

if sys.argv[1] == "--serve":
    for line in sys.stdin:
        request = json.loads(line)
        response = {"id": request["id"], "geometry_loads": 1, "context_builds": 0}
        try:
            run(request["op"], sys.argv[2], request["payload_path"], request["result_path"])
        except Exception as exc:
            response["error"] = str(exc)
        payload = json.loads(Path(request["payload_path"]).read_text())
        if payload.get("bad_id"):
            response["id"] = "old-request"
        if payload.get("partial_ack"):
            Path(request["response_path"]).touch()
            time.sleep(0.03)
        Path(request["response_path"]).write_text(json.dumps(response))
else:
    run(*sys.argv[1:])
''', encoding="utf-8")
    path.chmod(0o755)
    return path


def make_session(tmp_path, helper, *, persistent=True, timeout=3.0):
    status = native.MetalNativeRuntimeStatus(
        available=True, platform_system="Darwin", platform_machine="arm64",
        is_macos=True, is_apple_silicon=True, swift_path=None, swift_source=None,
        helper_executable_path=helper, helper_source="explicit", backend_dir=tmp_path,
        native_entrypoint=tmp_path / "unused.swift", native_package_dir=tmp_path,
        helper_assets_present=True, smoke_test_ran=False, smoke_test_ok=True,
        smoke_test_error=None, reasons=(),
    )
    root = tmp_path / "session"
    root.mkdir(exist_ok=True)
    return native.MetalNativeStandardSession(
        native.MetalNativeSessionInfo("test", root, root / "session.json", root, status),
        geometry_payload=None, owns_work_dir=False,
        runtime_config=native.MetalNativeRuntimeConfig(
            persistent_helper=persistent, operation_timeout_s=timeout,
        ),
    )


def request(session, data, *, poll=None):
    root = session.info.work_dir
    payload = root / "payload.json"
    result = root / "result.json"
    payload.write_text(json.dumps(data), encoding="utf-8")
    if poll is None:
        session._run_native_helper("evaluate_standard_exterior", payload_path=payload, result_path=result)
        return result.read_bytes()
    return session._run_native_helper_streaming(
        "assemble_solve_evaluate_standard_neumann_batch",
        payload_path=payload, result_path=result, poll=poll,
    )


def wait_for(predicate):
    deadline = time.monotonic() + 3
    while not predicate():
        assert time.monotonic() < deadline
        time.sleep(0.005)


def test_reuses_one_process_across_field_and_batch_requests(tmp_path, helper):
    with make_session(tmp_path, helper) as session:
        assert request(session, {"value": [1, 2]}) == b'{"value": [1, 2]}'
        pid = session.helper_pid
        assert pid is not None
        assert request(session, {"value": 3}, poll=lambda: False)
        assert session.helper_pid == pid
        assert request(session, {"value": 4}) == b'{"value": 4}'
        assert session.helper_pid == pid
    assert session.helper_pid is None
    with pytest.raises(RuntimeError, match="closed"):
        request(session, {})


def test_oneshot_option_returns_identical_bytes(tmp_path, helper):
    data = {"value": [0.125, -2.5, 0]}
    with make_session(tmp_path, helper) as session:
        persistent = request(session, data)
    with make_session(tmp_path, helper, persistent=False) as session:
        assert request(session, data) == persistent
        assert session.helper_pid is None


def test_crashed_operation_fails_then_next_request_restarts(tmp_path, helper):
    with make_session(tmp_path, helper) as session:
        request(session, {})
        pid = session.helper_pid
        with pytest.raises(RuntimeError, match="17.*retry"):
            request(session, {"crash": True})
        assert session.helper_pid is None
        assert request(session, {"value": 7}) == b'{"value": 7}'
        assert session.helper_pid != pid


def test_idle_crash_is_recovered_before_next_request(tmp_path, helper):
    with make_session(tmp_path, helper) as session:
        request(session, {})
        pid = session.helper_pid
        os.kill(pid, signal.SIGKILL)
        wait_for(lambda: session._helper_process.poll() is not None)
        request(session, {})
        assert session.helper_pid != pid


@pytest.mark.parametrize("persistent", [False, True])
@pytest.mark.parametrize("stop", ["timeout", "callback", "exception", "cancel", "close"])
def test_stop_owns_entire_process_tree(tmp_path, helper, persistent, stop):
    session = make_session(tmp_path, helper, persistent=persistent, timeout=0.2 if stop == "timeout" else 3)
    child_file = tmp_path / "child.pid"

    def poll():
        if not child_file.exists():
            return False
        if stop == "exception":
            raise ValueError("callback failed")
        if stop == "cancel":
            session.cancel()
        return stop == "callback"

    closer = None
    if stop == "close":
        def close_later():
            wait_for(child_file.exists)
            session.close()
        closer = threading.Thread(target=close_later)
        closer.start()
    try:
        if stop == "callback":
            assert request(session, {"hang": True, "child": str(child_file)}, poll=poll) is False
        else:
            with pytest.raises((RuntimeError, ValueError), match="timed out|callback failed|cancelled|closed"):
                request(session, {"hang": True, "child": str(child_file)}, poll=poll)
        child_pid = int(child_file.read_text())
        def child_gone():
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                return True
            return False
        wait_for(child_gone)
        assert session.helper_pid is None
        if stop != "close":
            assert request(session, {"value": 8}) == b'{"value": 8}'
    finally:
        session.close()
        if closer:
            closer.join(timeout=3)
            assert not closer.is_alive()


def test_cancel_between_event_check_and_exit_poll_is_reported(tmp_path, helper, monkeypatch):
    real_popen = native.subprocess.Popen
    with make_session(tmp_path, helper) as session:
        ready = tmp_path / "child.pid"
        def start(*args, **kwargs):
            process = real_popen(*args, **kwargs)
            real_poll = process.poll
            armed = True
            def poll():
                nonlocal armed
                if armed and ready.exists():
                    armed = False
                    session.cancel()
                return real_poll()
            process.poll = poll
            return process
        monkeypatch.setattr(native.subprocess, "Popen", start)
        with pytest.raises(RuntimeError, match="cancelled"):
            request(session, {"hang": True, "child": str(ready)})
        assert session.helper_pid is None


@pytest.mark.parametrize("persistent", [False, True])
@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("phase", ["staging", "result-removal"])
def test_cancel_before_dispatch_survives_staging(
    tmp_path, helper, monkeypatch, persistent, warm, phase,
):
    reached = threading.Event()
    resume = threading.Event()
    launches = []
    with make_session(tmp_path, helper, persistent=persistent) as session:
        if warm:
            request(session, {})
        session.geometry_payload = SimpleNamespace(p1_dof_count=1, dp0_dof_count=1)
        real_write = native._write_complex_vector
        real_unlink = Path.unlink
        real_command = native._native_helper_command

        def pause():
            reached.set()
            assert resume.wait(3), "test did not release staging"

        def write(*args, **kwargs):
            if phase == "staging" and not reached.is_set():
                pause()
            return real_write(*args, **kwargs)

        def unlink(path, *args, **kwargs):
            if phase == "result-removal" and path.name == "field-result.json" and not reached.is_set():
                pause()
            return real_unlink(path, *args, **kwargs)

        def command(*args):
            launches.append(args)
            return real_command(*args)

        monkeypatch.setattr(native, "_write_complex_vector", write)
        monkeypatch.setattr(Path, "unlink", unlink)
        monkeypatch.setattr(native, "_native_helper_command", command)

        with ThreadPoolExecutor(max_workers=1) as executor:
            evaluation = executor.submit(
                session.evaluate_standard_exterior,
                250, 5, np.ones(1, dtype=np.complex64), np.ones(1, dtype=np.complex64),
                np.array([[2], [3], [4]]), operation_id="cancel-before-dispatch",
            )
            try:
                assert reached.wait(3), "operation did not reach the staging barrier"
                session.cancel()
            finally:
                resume.set()
            with pytest.raises(RuntimeError, match="cancelled"):
                evaluation.result(timeout=3)
        assert launches == []
        assert session.helper_pid is None
        assert request(session, {"value": 8}) == b'{"value": 8}'


def test_operation_error_discards_worker_and_stale_result(tmp_path, helper):
    with make_session(tmp_path, helper) as session:
        request(session, {"value": "old"})
        with pytest.raises(RuntimeError, match="correct the payload"):
            request(session, {"error": True})
        assert session.helper_pid is None
        assert not (session.info.work_dir / "result.json").exists()
        assert not list(session.info.work_dir.glob(".helper-response-*"))


def test_large_stderr_does_not_block_protocol(tmp_path, helper):
    with make_session(tmp_path, helper) as session:
        assert request(session, {"stderr_bytes": 2 * 1024 * 1024}) == b'{"value": 0}'


def test_partial_ack_is_not_consumed(tmp_path, helper):
    with make_session(tmp_path, helper) as session:
        assert request(session, {"partial_ack": True, "value": 9}) == b'{"value": 9}'


@pytest.mark.parametrize("data, message", [({"bad_id": True}, "ID mismatch"), ({"missing_result": True}, "did not write")])
def test_protocol_failure_discards_helper(tmp_path, helper, data, message):
    with make_session(tmp_path, helper) as session:
        with pytest.raises(RuntimeError, match=message):
            request(session, data)
        assert session.helper_pid is None


def test_cancel_on_final_poll_releases_helper(tmp_path, helper):
    with make_session(tmp_path, helper) as session:
        # Statistics become visible only after consuming the complete ack.
        assert request(session, {}, poll=lambda: bool(session.helper_diagnostics)) is False
        assert session.helper_pid is None


def test_callback_cannot_submit_nested_request(tmp_path, helper):
    with make_session(tmp_path, helper) as session:
        def poll():
            session._run_native_helper(
                "evaluate_standard_exterior", payload_path=session.info.work_dir / "payload.json",
                result_path=session.info.work_dir / "nested.json",
            )
        with pytest.raises(RuntimeError, match="active request"):
            request(session, {"hang": True}, poll=poll)
        assert session.helper_pid is None


def test_runtime_setting_and_binary_changes_start_fresh_helper(tmp_path, helper, monkeypatch):
    with make_session(tmp_path, helper) as session:
        request(session, {})
        pid = session.helper_pid
        monkeypatch.setenv("HORNLAB_METAL_BEM_NATIVE_TEST_SETTING", "changed")
        request(session, {})
        assert session.helper_pid != pid
        pid = session.helper_pid
        helper.write_text(helper.read_text() + "\n# changed helper\n")
        request(session, {})
        assert session.helper_pid != pid


def test_sessions_have_independent_lifetimes(tmp_path, helper):
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    with make_session(tmp_path, helper) as first, make_session(other_dir, helper) as other:
        request(first, {})
        request(other, {})
        other_pid = other.helper_pid
        first.close()
        request(other, {})
        assert other.helper_pid == other_pid


def test_close_removes_owned_files_after_stopping_helper(tmp_path, helper):
    session = make_session(tmp_path, helper)
    session._owns_work_dir = True
    request(session, {})
    pid = session.helper_pid
    session.close()
    session.close()
    assert not session.info.work_dir.exists()
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_abandoned_session_releases_idle_helper(tmp_path, helper):
    import gc
    import weakref

    session = make_session(tmp_path, helper)
    request(session, {})
    pid = session.helper_pid
    reference = weakref.ref(session)
    del session
    gc.collect()
    assert reference() is None
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_no_swiftpm_launcher_when_binary_is_missing(tmp_path, helper):
    with make_session(tmp_path, helper) as session:
        status = replace(session.info.runtime_status, helper_executable_path=None, swift_path="swift")
        with pytest.raises(RuntimeError, match="Build.*helper|Build.*native"):
            native._native_helper_command(status, "--serve")


@pytest.fixture
def compiled_runtime():
    status = native.discover_native_runtime(run_smoke_test=False)
    if not status.available or status.helper_executable_path is None:
        pytest.skip("built native helper unavailable")
    return status


@pytest.mark.parametrize("image", [None, "yz", "xz", "xy", "yz+xz", "ground-yz", "ground-xz", "ground-xy"])
@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_native_replays_match_oneshot_bytes(tmp_path, monkeypatch, compiled_runtime, image, mode):
    from hornlab_metal_bem.mesh import make_pure_function_spaces
    from hornlab_metal_bem.metal.geometry import build_metal_geometry_buffers
    from tests.test_field_traces import _sphere_mesh

    if mode == "optimized":
        import subprocess
        smoke = subprocess.run([str(compiled_runtime.helper_executable_path), "--smoke"], capture_output=True, check=False)
        if smoke.returncode:
            pytest.skip("Metal device unavailable in this sandbox")
    monkeypatch.setenv("HORNLAB_METAL_BEM_NATIVE_FIELD_MODE", mode)
    ground = image.removeprefix("ground-") if image and image.startswith("ground-") else None
    symmetry = None if ground else image
    mesh = _sphere_mesh("yz" if symmetry in {"xz", "xy"} else symmetry)
    if symmetry == "xz":
        mesh.grid.vertices[:] = mesh.grid.vertices[[2, 0, 1]]
    elif symmetry == "xy":
        mesh.grid.vertices[:] = mesh.grid.vertices[[1, 2, 0]]
    if ground:
        # The complete sphere is above every coordinate plane.
        mesh.grid.vertices[:] += 2
    p1, dp0 = make_pure_function_spaces(mesh.grid)
    buffers = build_metal_geometry_buffers(mesh.grid, mesh.physical_tags, p1, dp0)
    pressure = np.arange(p1.global_dof_count) * (0.2 + 0.15j)
    neumann = np.arange(dp0.global_dof_count) * (0.03 - 0.01j)
    points = np.array([[3, 3.1, 3.2], [3.5, 2.4, 4.2], [2.5, 3.4, 3.6]], dtype=np.float32)
    config = native.MetalNativeRuntimeConfig(operation_timeout_s=10)

    def create(persistent, name):
        return native.MetalNativeStandardSession.create_session(
            geometry_buffers=buffers, runtime_status=compiled_runtime,
            runtime_config=replace(config, persistent_helper=persistent),
            work_dir=tmp_path / name, session_id="parity",
            symmetry_plane=symmetry, ground_plane=ground,
        )

    with create(True, "persistent") as retained, create(False, "oneshot") as oneshot:
        assert retained.validate_contract()["status"] == "ok"
        pid = retained.helper_pid
        for index, frequency in enumerate((250.0, 500.0, 1000.0)):
            shifted = points + np.float32(index * 0.1)
            args = (frequency, frequency / 50, pressure, neumann, shifted)
            cached = retained.evaluate_standard_exterior(*args, operation_id=f"field-{index}")
            fresh = oneshot.evaluate_standard_exterior(*args, operation_id=f"field-{index}")
            assert cached.pressure_real_f32.read_bytes() == fresh.pressure_real_f32.read_bytes()
            assert cached.pressure_imag_f32.read_bytes() == fresh.pressure_imag_f32.read_bytes()
            manifests = []
            for session in (retained, oneshot):
                manifest = json.loads((session.info.work_dir / f"field-{index}" / "field-result.json").read_text())
                manifest.pop("field_seconds")
                manifests.append(manifest)
            assert manifests[0] == manifests[1]
            assert retained.helper_pid == pid
            assert retained.helper_diagnostics == {"geometry_loads": 1, "context_builds": int(mode == "optimized")}
        for path in retained.info.geometry_dir.iterdir():
            assert path.read_bytes() == (oneshot.info.geometry_dir / path.name).read_bytes()


def test_native_trace_replay_uses_caller_lifetime_and_rejects_mesh_changes(tmp_path, monkeypatch, compiled_runtime):
    from hornlab_metal_bem.field_traces import evaluate_exterior_from_traces
    from hornlab_metal_bem.mesh import make_pure_function_spaces
    from tests.test_field_traces import _sphere_mesh

    monkeypatch.setenv("HORNLAB_METAL_BEM_NATIVE_FIELD_MODE", "reference")
    mesh = _sphere_mesh(None)
    p1, dp0 = make_pure_function_spaces(mesh.grid)
    with native.MetalNativeStandardSession.create_session(
        grid=mesh.grid, physical_tags=mesh.physical_tags, p1_space=p1, dp0_space=dp0,
        runtime_status=compiled_runtime, work_dir=tmp_path / "trace-replay",
    ) as session:
        args = (mesh, 250, 5, np.ones(p1.global_dof_count, dtype=np.complex64), np.ones(dp0.global_dof_count, dtype=np.complex64), np.array([[3, 4, 5]]))
        first = evaluate_exterior_from_traces(*args, native_session=session)
        pid = session.helper_pid
        second = evaluate_exterior_from_traces(*args, native_session=session)
        assert first.tobytes() == second.tobytes()
        assert session.helper_pid == pid
        assert not list(session.info.work_dir.glob("field-traces-*"))
        mesh.physical_tags[0] += 1
        with pytest.raises(ValueError, match="mesh changed.*new native session"):
            evaluate_exterior_from_traces(*args, native_session=session)
        mesh.physical_tags[0] -= 1
        with pytest.raises(ValueError, match="image mode changed"):
            evaluate_exterior_from_traces(*args, native_session=session, ground_plane="yz", ground_plane_min_clearance_m=0)


def test_native_frequency_batches_reuse_context(tmp_path, monkeypatch, compiled_runtime):
    import subprocess

    from tests.test_metal_native import _tiny_geometry_buffers

    smoke = subprocess.run([str(compiled_runtime.helper_executable_path), "--smoke"], capture_output=True, check=False)
    if smoke.returncode:
        pytest.skip("Metal device unavailable in this sandbox")
    monkeypatch.setenv("HORNLAB_METAL_BEM_NATIVE_ASSEMBLY_MODE", "corrected")
    buffers = _tiny_geometry_buffers()
    with native.MetalNativeStandardSession.create_session(
        geometry_buffers=buffers, runtime_status=compiled_runtime, work_dir=tmp_path / "batch",
    ) as session, native.MetalNativeStandardSession.create_session(
        geometry_buffers=buffers, runtime_status=compiled_runtime, work_dir=tmp_path / "oneshot",
        runtime_config=native.MetalNativeRuntimeConfig(persistent_helper=False),
    ) as oneshot:
        for index in range(2):
            args = ([250, 500], [5, 10], np.ones((2, 2), dtype=np.complex64))
            retained = session.assemble_standard_neumann_batch(*args, operation_id=f"batch-{index}")
            fresh = oneshot.assemble_standard_neumann_batch(*args, operation_id=f"batch-{index}")
            for cached_case, fresh_case in zip(retained, fresh):
                for name in ("matrix_real_f32", "matrix_imag_f32", "rhs_real_f32", "rhs_imag_f32"):
                    assert getattr(cached_case, name).read_bytes() == getattr(fresh_case, name).read_bytes()
            assert session.helper_diagnostics == {"geometry_loads": 1, "context_builds": 1}


def test_environment_can_select_oneshot_for_public_callers(tmp_path, helper, monkeypatch):
    monkeypatch.setenv("HORNLAB_METAL_BEM_PERSISTENT_HELPER", "0")
    with make_session(tmp_path, helper) as session:
        assert request(session, {"value": 5}) == b'{"value": 5}'
        assert session.helper_pid is None


def test_explicit_shader_changes_restart_worker(tmp_path, helper, monkeypatch):
    shader = tmp_path / "test.metallib"
    shader.write_bytes(b"old")
    monkeypatch.setenv("HORNLAB_METAL_BEM_METALLIB", str(shader))
    with make_session(tmp_path, helper) as session:
        request(session, {})
        pid = session.helper_pid
        shader.write_bytes(b"changed")
        request(session, {})
        assert session.helper_pid != pid


def test_repeated_streaming_batch_uses_fresh_request_directory(tmp_path, monkeypatch):
    from types import SimpleNamespace

    session = native.MetalNativeStandardSession(
        SimpleNamespace(work_dir=tmp_path, session_id="streaming"),
        SimpleNamespace(dp0_dof_count=1, p1_dof_count=1, aperture_tag=None),
        owns_work_dir=False, runtime_config=None,
    )
    directories = []

    def stream(**kwargs):
        directory = kwargs["case_results_dir"]
        assert not directory.exists()
        directory.mkdir()
        (directory / "case-0000.json").write_text('{"old": true}')
        directories.append(directory)
        return []

    monkeypatch.setattr(session, "_stream_assemble_solve_evaluate", stream)
    with session:
        for _ in range(2):
            assert session.assemble_solve_evaluate_standard_neumann_batch(
                [250], [5], np.ones((1, 1), dtype=np.complex64), np.array([[2], [3], [4]]),
                operation_id="repeated", on_case_result=lambda *args: None,
            ) == []
    assert directories[0] != directories[1]


def test_streaming_case_waits_for_complete_manifest(tmp_path, monkeypatch):
    from tests.test_metal_native import _minimal_dense_solve_field_case

    with make_session(tmp_path, tmp_path / "unused") as session:
        cases_dir = session.info.work_dir / "cases"
        cases_dir.mkdir()
        case = {**_minimal_dense_solve_field_case(), "case_id": "case-0000"}
        payload_path = session.info.work_dir / "request.json"
        payload_path.write_text(json.dumps({
            "session_id": case["session_id"], "batch_id": case["batch_id"], "cases": [case],
        }))
        def streaming(op, *, payload_path, result_path, poll):
            path = cases_dir / "case-0000.json"
            path.touch()
            assert poll() is False
            path.write_text(json.dumps(case))
            assert poll() is False
            result_path.write_text(json.dumps({"cases": [case]}))
            return True
        monkeypatch.setattr(session, "_run_native_helper_streaming", streaming)
        delivered = []
        result = session._stream_assemble_solve_evaluate(
            payload_path=payload_path, result_path=session.info.work_dir / "result.json",
            case_results_dir=cases_dir, expected_count=1,
            on_case_result=lambda index, solved: delivered.append(index),
        )
        assert len(result) == 1
        assert delivered == [0]


@pytest.mark.parametrize("persistent", [False, True])
def test_session_retains_shared_process_owner(tmp_path, helper, monkeypatch, persistent):
    from contextlib import contextmanager

    original = native._native_helper_process
    entered = []
    exited = []

    @contextmanager
    def owned(*args, **kwargs):
        with original(*args, **kwargs) as process:
            entered.append(process)
            try:
                yield process
            finally:
                exited.append(process)

    monkeypatch.setattr(native, "_native_helper_process", owned)
    with make_session(tmp_path, helper, persistent=persistent) as session:
        assert request(session, {"value": 12}) == b'{"value": 12}'
        assert len(entered) == 1
        assert entered[0]._native_pgid == (entered[0].pid if persistent else None)
        assert len(exited) == int(not persistent)
    assert exited == entered
    assert entered[0].poll() is not None


@pytest.mark.parametrize("persistent", [False, True])
def test_session_closes_diagnostics_when_cleanup_fails(tmp_path, helper, monkeypatch, persistent):
    session = make_session(tmp_path, helper, persistent=persistent)
    stop = native._stop_native_process
    streams = []

    def fail_after_stop(process, **kwargs):
        streams.extend((session._helper_stdout, session._helper_stderr))
        stop(process, **kwargs)
        raise PermissionError("group cleanup denied; check helper permissions and retry")

    try:
        if persistent:
            request(session, {})
        monkeypatch.setattr(native, "_stop_native_process", fail_after_stop)
        with pytest.raises((PermissionError, RuntimeError), match="group cleanup denied"):
            if persistent:
                session.close()
            else:
                request(session, {})
        assert len(streams) == 2
        assert all(stream.closed for stream in streams)
        assert session._helper_stdout is None and session._helper_stderr is None
        assert session.helper_pid is None
    finally:
        monkeypatch.setattr(native, "_stop_native_process", stop)
        session.close()
        for stream in streams:
            stream.close()
