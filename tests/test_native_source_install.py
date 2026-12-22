"""Source-only runtime preparation without compiling Swift or using Metal."""

import hashlib
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from hornlab_metal_bem.metal import native


@pytest.fixture
def source_runtime(monkeypatch, tmp_path):
    monkeypatch.setattr(native.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(native.platform, "machine", lambda: "arm64")
    monkeypatch.delenv("HORNLAB_METAL_BEM_NATIVE", raising=False)
    package = tmp_path / "native_helper"
    sources = package / "Sources" / "HornlabMetalBemNative"
    sources.mkdir(parents=True)
    (package / "Package.swift").write_text("// packaged manifest\n")
    (sources / "main.swift").write_text("// packaged sources\n")
    return native.MetalNativeRuntimeConfig(
        backend_dir=tmp_path, swift_executable="test-swift", operation_timeout_s=3.0,
    )


def test_source_only_discovery_is_available_without_building(monkeypatch, source_runtime):
    def unexpected_build(*args, **kwargs):
        pytest.fail("discovery without a smoke test must not build the helper")

    monkeypatch.setattr(native, "_run_native_command", unexpected_build)
    status = native.discover_native_runtime(source_runtime)

    assert status.available, status.reasons
    assert status.helper_assets_present
    assert status.helper_executable_path is None
    assert not status.smoke_test_ran


@pytest.mark.parametrize("operation", ["validation", "one_shot", "streaming"])
def test_source_preparation_runs_binary_directly_and_preserves_output(
    monkeypatch, tmp_path, source_runtime, operation,
):
    if os.name != "posix":
        pytest.skip("executable stand-ins use a POSIX shebang")
    # Compare identical helper bytes selected prebuilt and prepared from sources.
    result_bytes = b'{"status":"ok","values":[1.25,-0.0],"shape":[2]}\n'
    helper_body = (
        f"#!{sys.executable}\n"
        "import pathlib, sys\n"
        "if sys.argv[1] != '--smoke':\n"
        f"    pathlib.Path(sys.argv[-1]).write_bytes({result_bytes!r})\n"
    )
    binary = tmp_path / "native_helper" / ".build" / "debug" / "HornlabMetalBemNative"
    build_log = tmp_path / "build.json"
    builder = tmp_path / "swift stand-in"
    builder.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        f"pathlib.Path({str(build_log)!r}).write_text(json.dumps({{\n"
        "    'args': sys.argv[1:], 'pid': os.getpid(), 'pgid': os.getpgrp(),\n"
        "}))\n"
        f"binary = pathlib.Path({str(binary)!r})\n"
        "binary.parent.mkdir(parents=True)\n"
        f"binary.write_text({helper_body!r})\n"
        "binary.chmod(0o755)\n"
    )
    builder.chmod(0o755)
    config = native.replace(source_runtime, swift_executable=str(builder))
    manifest = tmp_path / "session.json"
    manifest.write_text("{}")
    result_path = tmp_path / "result.json"

    if operation == "validation":
        assert native.validate_session_with_native_helper(manifest, result_path, config) == json.loads(result_bytes)
        status = native.discover_native_runtime(config)
    else:
        status = native.discover_native_runtime(config, run_smoke_test=True)
        session = native.MetalNativeStandardSession(
            SimpleNamespace(runtime_status=status, manifest_path=manifest),
            None, owns_work_dir=False, runtime_config=config,
        )
        if operation == "one_shot":
            session._run_native_helper("test", payload_path=manifest, result_path=result_path)
        else:
            assert session._run_native_helper_streaming(
                "test", payload_path=manifest, result_path=result_path, poll=lambda: False,
            )

    assert status.available, status.reasons
    assert status.helper_executable_path == binary
    assert status.helper_source == "swift-package"
    if operation == "one_shot":
        # Results name the helper that was built, not the Swift that built it.
        assert native._native_runtime_identity(status) == {
            "helper": {
                "name": "HornlabMetalBemNative", "source": "swift-package",
                "sha256": hashlib.sha256(helper_body.encode()).hexdigest(),
            },
            "swift": None,
        }
    build = json.loads(build_log.read_text())
    assert build["pid"] == build["pgid"]
    assert build["args"] == [
        "build", "--package-path", str(status.native_package_dir),
        "-c", "debug", "--product", "HornlabMetalBemNative", "--jobs", "1",
        "--disable-automatic-resolution",
    ]
    assert result_path.read_bytes() == result_bytes
    assert binary.read_text() == helper_body

    def unexpected_rebuild(*args, **kwargs):
        pytest.fail("the prepared helper must be reused without SwiftPM")

    monkeypatch.setattr(native, "_find_swift", unexpected_rebuild)
    prebuilt_result = tmp_path / "prebuilt.json"
    command = native._native_helper_command(status, "validate_session", str(manifest), str(prebuilt_result))
    assert command == [str(binary), "validate_session", str(manifest), str(prebuilt_result)]
    completed = native._run_native_command(command, cwd=tmp_path, timeout=3.0)
    assert completed.returncode == 0
    assert prebuilt_result.read_bytes() == result_path.read_bytes()


@pytest.mark.parametrize("failure", ["exit", "timeout", "launch", "missing_binary"])
def test_source_preparation_failure_has_a_remedy(monkeypatch, source_runtime, failure):
    calls = []

    def failed_build(command, **kwargs):
        calls.append((command, kwargs))
        if failure == "timeout":
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        if failure == "launch":
            raise OSError("cannot start Swift")
        return subprocess.CompletedProcess(command, 1 if failure == "exit" else 0, "", "compiler detail")

    monkeypatch.setattr(native, "_run_native_command", failed_build)
    status = native.discover_native_runtime(source_runtime, run_smoke_test=True)

    assert not status.available
    assert not status.smoke_test_ran
    assert len(calls) == 1
    assert calls[0][1]["timeout"] == source_runtime.operation_timeout_s
    assert "prepare" in "; ".join(status.reasons).lower()
    assert "HORNLAB_METAL_BEM_NATIVE" in "; ".join(status.reasons)


@pytest.mark.parametrize("missing", ["swift", "package", "sources", "platform"])
def test_source_preparation_needs_supported_prerequisites(monkeypatch, source_runtime, missing):
    if missing == "swift":
        monkeypatch.setattr(native, "_find_swift", lambda config: (None, None))
    elif missing == "platform":
        monkeypatch.setattr(native.platform, "system", lambda: "Linux")
    else:
        path = source_runtime.backend_dir / "native_helper"
        path /= "Package.swift" if missing == "package" else "Sources/HornlabMetalBemNative/main.swift"
        path.unlink()

    def unexpected_build(*args, **kwargs):
        pytest.fail("unsupported or incomplete source installs must not launch SwiftPM")

    monkeypatch.setattr(native, "_run_native_command", unexpected_build)
    status = native.discover_native_runtime(source_runtime, run_smoke_test=True)
    assert not status.available
    assert not status.smoke_test_ran
