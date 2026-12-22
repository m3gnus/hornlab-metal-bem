"""Boundary Lab cancellation with a bounded stand-in for native work."""

import threading
from types import SimpleNamespace

import pytest

import hornlab_metal_bem as api
from hornlab_metal_bem import boundary_lab as bl


@pytest.mark.parametrize("close_session", [False, True])
def test_close_waits_for_worker_and_replacement_cannot_revive_it(monkeypatch, close_session):
    release = threading.Event()
    closing = threading.Event()
    closed = threading.Event()
    replacement_started = threading.Event()
    finish_replacement = threading.Event()
    callback_results = []
    replacement_rows = []
    calls = []

    def solve(mesh, sources, config, frequencies_hz):
        calls.append(config)
        config.on_frequency_result(0, 100.0, {})
        if len(calls) == 1:
            assert release.wait(5)
            callback_results.append(config.on_frequency_result(1, 200.0, {}))
        else:
            replacement_started.set()
            assert finish_replacement.wait(5)
            callback_results.append(config.on_frequency_result(1, 200.0, {}))

    monkeypatch.setattr(api, "solve_multi_source", solve)
    monkeypatch.setattr(bl, "solve_config_from_boundary_lab", lambda cfg, **kw: (SimpleNamespace(**kw), None))
    monkeypatch.setattr(bl, "_channel_basis_sources", lambda cfg: ([], [{2: 1.0}]))
    monkeypatch.setattr(bl, "_boundary_lab_channel_configs_by_name", lambda cfg: {})
    monkeypatch.setattr(bl, "_frequency_result_from_channel_basis_entry", lambda *a, **kw: "row")
    session = bl.BoundaryLabSession({"config": {"mesh_file": "unused.msh"}, "frequencies_hz": [100.0, 200.0]})
    first = session.solve_stream()
    assert next(first) == "row"

    def close():
        closing.set()
        (session.close if close_session else first.close)()
        closed.set()

    closer = threading.Thread(target=close)
    replacement = session.solve_stream()
    reader = threading.Thread(target=lambda: replacement_rows.extend(replacement))
    closer.start()
    try:
        assert closing.wait(1)
        # Exceeds the old one-second join timeout.
        assert not closed.wait(1.1), "close returned while native work was active"
        reader.start()
        assert not replacement_started.wait(0.05)
        release.set()
        closer.join(2)
        assert not closer.is_alive()
        assert callback_results == [False]
        assert replacement_started.wait(2)
        # A late close of the first stream, while its replacement is between
        # two rows, cannot cancel the replacement.
        first.close()
        finish_replacement.set()
        reader.join(2)
        assert not reader.is_alive()
        assert callback_results == [False, True]
        assert replacement_rows == ["row", "row"]
    finally:
        release.set()
        finish_replacement.set()
        closer.join(2)
        if reader.ident is not None:
            reader.join(2)
        session.close()
