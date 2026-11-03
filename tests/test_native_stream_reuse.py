"""Streaming protocol checks without launching the native helper."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from hornlab_metal_bem.metal.native import MetalNativeStandardSession


def _session(tmp_path):
    session = MetalNativeStandardSession(
        SimpleNamespace(work_dir=tmp_path, session_id="session"),
        SimpleNamespace(dp0_dof_count=1, p1_dof_count=1, aperture_tag=None),
        owns_work_dir=False,
        runtime_config=None,
    )
    session._dense_solve_field_result = lambda record, *args, **kwargs: record
    return session


def _batch(session, frequency, callback):
    return session.assemble_solve_evaluate_standard_neumann_batch(
        np.array([frequency]),
        np.array([1.0], dtype=np.float32),
        np.ones((1, 1), dtype=np.complex64),
        np.array([[0.0, 0.0, 1.0]], dtype=np.float32),
        on_case_result=callback,
    )


@pytest.mark.parametrize("stop_second", [False, True])
def test_repeated_default_streams_preserve_artifacts_and_deliver_new_cases(
    monkeypatch, tmp_path, stop_second
):
    session = _session(tmp_path)
    seen = []
    artifacts = []

    def run(op, *, payload_path, result_path, poll):
        # Poll before this execution has written anything, as the real runner does.
        before = list(seen)
        assert poll() is False
        assert seen == before, "a previous execution was delivered before new output"
        payload = json.loads(payload_path.read_text())
        case = payload["cases"][0]
        record = {
            "session_id": payload["session_id"],
            "batch_id": payload["batch_id"],
            "case_id": case["case_id"],
            "frequency_hz": case["frequency_hz"],
        }
        case_dir = tmp_path / payload["case_results_dir"]
        case_dir.mkdir(parents=True, exist_ok=True)
        case_path = case_dir / "case-0000.json"
        case_path.write_text(json.dumps(record))
        result_path.write_text(json.dumps({"cases": [record]}))
        artifacts.append((payload_path, payload_path.read_bytes(), case_path, case_path.read_bytes()))
        return not poll()

    monkeypatch.setattr(session, "_run_native_helper_streaming", run)

    def callback(index, result):
        assert index == 0
        seen.append(result["frequency_hz"])
        return not (stop_second and result["frequency_hz"] == 200.0)

    first = _batch(session, 100.0, callback)
    second = _batch(session, 200.0, callback)
    assert seen == [100.0, 200.0]
    assert first[0]["frequency_hz"] == 100.0
    assert second[0]["frequency_hz"] == 200.0
    assert artifacts[0][0] != artifacts[1][0]
    for payload_path, payload_bytes, case_path, case_bytes in artifacts:
        assert payload_path.read_bytes() == payload_bytes
        assert case_path.read_bytes() == case_bytes


@pytest.mark.parametrize("key", ["session_id", "batch_id", "case_id", "frequency_hz"])
def test_stream_rejects_case_from_another_request(monkeypatch, tmp_path, key):
    session = _session(tmp_path)
    seen = []

    def run(op, *, payload_path, result_path, poll):
        payload = json.loads(payload_path.read_text())
        case = payload["cases"][0]
        record = {
            "session_id": payload["session_id"], "batch_id": payload["batch_id"],
            "case_id": case["case_id"], "frequency_hz": case["frequency_hz"],
        }
        record[key] = -1 if key == "frequency_hz" else "another-request"
        case_dir = tmp_path / payload["case_results_dir"]
        case_dir.mkdir(parents=True)
        (case_dir / "case-0000.json").write_text(json.dumps(record))
        result_path.write_text(json.dumps({"cases": [record]}))
        return not poll()

    monkeypatch.setattr(session, "_run_native_helper_streaming", run)
    with pytest.raises(RuntimeError, match="case.*identity.*rerun"):
        _batch(session, 100.0, lambda index, result: seen.append(result))
    assert seen == []
