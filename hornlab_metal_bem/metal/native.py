"""Discovery and execution for the native Swift/Metal helper."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import shutil
import signal
import subprocess
import tempfile
import time
import warnings
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from functools import wraps
from pathlib import Path
from threading import Event, RLock
from typing import Any
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


_DEFAULT_SWIFT_ENV_VAR = "HORNLAB_METAL_BEM_SWIFT"
_DEFAULT_HELPER_ENV_VAR = "HORNLAB_METAL_BEM_NATIVE"
_DEFAULT_NATIVE_ENTRYPOINT = "HornlabMetalBemNative.swift"
_DEFAULT_NATIVE_PACKAGE_DIR = "native_helper"
_DEFAULT_NATIVE_BINARY_NAME = "HornlabMetalBemNative"
_DEFAULT_SMOKE_TIMEOUT_S = 20.0
_NATIVE_PROCESS_KILL_TIMEOUT_S = 1.0
_NATIVE_HELPER_BUILD_REQUIRED = (
    "Native helper executable not found. Build the native helper with "
    "`swift build -c release` in hornlab_metal_bem/metal/native_helper before "
    "starting native operations, or select a prebuilt helper with "
    "HORNLAB_METAL_BEM_NATIVE or helper_executable."
)


def _stop_native_process(process: subprocess.Popen, *, graceful: bool = False) -> None:
    """Stop only the private process group created for this helper execution."""
    running = process.poll() is None
    pgid = getattr(process, "_native_pgid", None)
    # Only our start_new_session launch makes the helper its group leader.
    # Never signal another group (or all groups via a zero/negative PGID).
    if pgid != process.pid or not isinstance(pgid, int) or pgid <= 0:
        pgid = None
    if not running and pgid is None:
        return
    if os.name == "posix" and pgid is not None:
        try:
            if not running:
                # The leader can exit while descendants still hold its pipes.
                # Probe the recorded group before signalling those descendants.
                os.killpg(pgid, 0)
            os.killpg(pgid, signal.SIGTERM if graceful else signal.SIGKILL)
            if not graceful:
                process._native_pgid = None
        except ProcessLookupError:
            process._native_pgid = None
        except PermissionError as exc:
            # macOS can report EPERM for a group that disappeared after poll().
            # Allow the exiting leader to become waitable before classifying
            # this as a real permission failure. Do not retry a retired group.
            if process.poll() is None:
                try:
                    process.wait(timeout=0.1)
                except subprocess.TimeoutExpired:
                    # A denied group signal must not strand the direct child.
                    # Descendants may still be alive, so report the group
                    # permission failure even if this bounded fallback works.
                    try:
                        process.kill()
                        process.wait(timeout=_NATIVE_PROCESS_KILL_TIMEOUT_S)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
                    raise PermissionError(
                        exc.errno,
                        f"Could not stop the native helper process group ({exc.strerror}). "
                        "Check helper process permissions and stop any remaining helper "
                        "processes before retrying.",
                    ) from exc
            process._native_pgid = None
            return
    elif running:
        (process.terminate if graceful else process.kill)()
    try:
        process.wait(timeout=10.0 if graceful else _NATIVE_PROCESS_KILL_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        if not graceful:
            raise
        _stop_native_process(process)


@contextmanager
def _native_helper_process(command: list[str], **kwargs: Any):
    # Launch the resolved executable directly. The old Foundation/SwiftPM
    # fallback could create child process groups that escaped this ownership.
    process = subprocess.Popen(command, start_new_session=os.name == "posix", **kwargs)
    if os.name == "posix":
        # start_new_session makes this PID the PGID, even if it exits before
        # an os.getpgid() lookup could record it.
        process._native_pgid = process.pid
    try:
        yield process
    finally:
        try:
            _stop_native_process(process)
        finally:
            # Popen.__exit__ waits without a deadline, including when cleanup
            # failed. Own the pipes explicitly so failures can leave promptly.
            for stream in (process.stdout, process.stderr, process.stdin):
                if stream is not None:
                    try:
                        stream.close()
                    except BrokenPipeError:
                        pass  # A failed request can leave buffered input after the helper exits.


def _run_native_command(
    command: list[str], *, cwd: Path, timeout: float | None, env: Any = None,
) -> subprocess.CompletedProcess:
    """Capture one native command under the same ownership as streaming calls."""
    with _native_helper_process(
        command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
    ) as process:
        deadline = time.monotonic() + timeout if timeout is not None else None
        while True:
            remaining = max(0.0, deadline - time.monotonic()) if deadline is not None else None
            try:
                stdout, stderr = process.communicate(
                    timeout=min(0.1, remaining) if remaining is not None else 0.1,
                )
                break
            except subprocess.TimeoutExpired as exc:
                if process.poll() is not None:
                    # EOF can outlive the launcher when descendants inherit
                    # its pipes. Finish ownership before waiting for that EOF.
                    _stop_native_process(process)
                    drain_timeout = _NATIVE_PROCESS_KILL_TIMEOUT_S
                    if deadline is not None:
                        drain_timeout = min(drain_timeout, max(0.0, deadline - time.monotonic()))
                    try:
                        stdout, stderr = process.communicate(timeout=drain_timeout)
                    except subprocess.TimeoutExpired as drain_error:
                        raise RuntimeError(
                            "Could not finish native helper cleanup: output pipes remained "
                            "open after the helper exited. Stop any remaining helper processes "
                            "and check helper process permissions before retrying."
                        ) from drain_error
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(
                        command, timeout, output=exc.output, stderr=exc.stderr,
                    ) from exc
        return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


def _session_operation(method):
    @wraps(method)
    def serialized(self, *args, **kwargs):
        # Include staging and callbacks, so concurrent callers cannot overwrite
        # one another's request/result files or shared native buffers.
        with self._operation_lock:
            with self._process_lock:
                self._ensure_open()
                if self._operation_depth == 0:
                    # Each outer operation owns its token, including staging.
                    # Nested dispatch must retain cancellation for that token.
                    self._cancel_requested = Event()
                self._operation_depth += 1
            try:
                return method(self, *args, **kwargs)
            finally:
                self._operation_depth -= 1
    return serialized


@dataclass(frozen=True)
class MetalNativeRuntimeConfig:
    """Discovery inputs for the package-owned Swift/Metal helper."""

    helper_executable: str | None = None
    helper_env_var: str = _DEFAULT_HELPER_ENV_VAR
    swift_executable: str | None = None
    swift_env_var: str = _DEFAULT_SWIFT_ENV_VAR
    backend_dir: Path | None = None
    native_entrypoint: str = _DEFAULT_NATIVE_ENTRYPOINT
    native_package_dir: str = _DEFAULT_NATIVE_PACKAGE_DIR
    native_binary_name: str = _DEFAULT_NATIVE_BINARY_NAME
    smoke_timeout_s: float = _DEFAULT_SMOKE_TIMEOUT_S

    # Wall-clock limit for one helper operation (assembly/solve/field batch).
    # None means unbounded, matching dense solves whose runtime scales with
    # mesh size; set a limit to turn a wedged GPU/helper hang into an error.
    operation_timeout_s: float | None = None
    # Set False for older helpers or to compare with the one-shot protocol.
    persistent_helper: bool = True

    @property
    def resolved_backend_dir(self) -> Path:
        if self.backend_dir is not None:
            return Path(self.backend_dir)
        return Path(__file__).resolve().parent


@dataclass(frozen=True)
class MetalNativeRuntimeStatus:
    """Result of native Swift/Metal helper discovery."""

    available: bool
    platform_system: str
    platform_machine: str
    is_macos: bool
    is_apple_silicon: bool
    swift_path: str | None
    swift_source: str | None
    helper_executable_path: Path | None
    helper_source: str | None
    backend_dir: Path
    native_entrypoint: Path
    native_package_dir: Path
    helper_assets_present: bool
    smoke_test_ran: bool
    smoke_test_ok: bool
    smoke_test_error: str | None
    reasons: tuple[str, ...]

    @property
    def unavailable_reasons(self) -> tuple[str, ...]:
        return self.reasons


@dataclass(frozen=True)
class MetalNativeSessionInfo:
    """Created-session metadata for the Swift/Metal native helper path."""

    session_id: str
    work_dir: Path
    manifest_path: Path
    geometry_dir: Path
    runtime_status: MetalNativeRuntimeStatus


def _file_sha256(path: str | Path | None) -> str | None:
    """Content identity, or null when a runtime artifact is unavailable."""
    if path is None:
        return None
    try:
        with Path(path).open("rb") as source:
            digest = hashlib.sha256()
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _native_runtime_identity(status: MetalNativeRuntimeStatus) -> dict[str, Any]:
    """Identify the selected helper at solve entry without archiving local paths."""
    helper = status.helper_executable_path
    return {
        "helper": {
            "name": Path(helper).name if helper is not None else status.native_entrypoint.name,
            "source": status.helper_source if helper is not None else "swift-script",
            "sha256": _file_sha256(helper if helper is not None else status.native_entrypoint),
        },
        "swift": None if helper is not None else {
            "name": Path(status.swift_path).name if status.swift_path else None,
            "sha256": _file_sha256(status.swift_path),
        },
    }


def _metal_library_identity(batch: dict[str, Any]) -> dict[str, str | None]:
    """Identify the shader actually reported by the completed native batch."""
    source = batch.get("resident_context_metal_library_source")
    if not isinstance(source, str) or source not in {"source", "metallib"}:
        source = None
    path = batch.get("resident_context_metal_library_path") if source == "metallib" else None
    return {"source": source, "sha256": _file_sha256(path) if isinstance(path, str) else None}


def discover_native_runtime(
    config: MetalNativeRuntimeConfig | None = None,
    *,
    run_smoke_test: bool = False,
) -> MetalNativeRuntimeStatus:
    """Inspect native Swift/Metal helper prerequisites."""
    if config is None:
        config = MetalNativeRuntimeConfig()

    system = platform.system()
    machine = platform.machine()
    normalized_machine = machine.lower()
    is_macos = system == "Darwin"
    is_apple_silicon = is_macos and normalized_machine in {"arm64", "aarch64"}

    swift_path, swift_source = _find_swift(config)
    backend_dir = config.resolved_backend_dir
    native_entrypoint = backend_dir / config.native_entrypoint
    native_package_dir = backend_dir / config.native_package_dir
    helper_executable_path, helper_source = _find_helper_executable(
        config,
        native_package_dir,
    )
    helper_assets_present = (
        helper_executable_path is not None
        or native_entrypoint.is_file()
        or (native_package_dir / "Package.swift").is_file()
    )

    reasons: list[str] = []
    if not is_macos:
        reasons.append("Native Metal helper requires macOS.")
    elif not is_apple_silicon:
        reasons.append("Native Metal helper requires Apple Silicon macOS.")

    can_prepare_helper = swift_path is not None and _native_package_sources_present(
        native_package_dir, config.native_binary_name,
    )
    if helper_executable_path is None and not can_prepare_helper:
        reasons.append(_NATIVE_HELPER_BUILD_REQUIRED)

    if not helper_assets_present:
        reasons.append(
            "Packaged Swift/Metal helper is not installed under "
            f"{backend_dir}."
        )

    status = MetalNativeRuntimeStatus(
        available=not reasons,
        platform_system=system,
        platform_machine=machine,
        is_macos=is_macos,
        is_apple_silicon=is_apple_silicon,
        swift_path=swift_path,
        swift_source=swift_source,
        helper_executable_path=helper_executable_path,
        helper_source=helper_source,
        backend_dir=backend_dir,
        native_entrypoint=native_entrypoint,
        native_package_dir=native_package_dir,
        helper_assets_present=helper_assets_present,
        smoke_test_ran=False,
        smoke_test_ok=False,
        smoke_test_error=None,
        reasons=tuple(reasons),
    )
    if run_smoke_test and status.available:
        try:
            status = _prepare_native_helper(status, config)
        except RuntimeError as exc:
            return replace(status, available=False, reasons=(*status.reasons, str(exc)))
        smoke_test_ok, smoke_test_error = _run_native_smoke_test(
            status, timeout_s=config.smoke_timeout_s,
        )
        if not smoke_test_ok:
            reasons.append(
                "Packaged Swift/Metal helper smoke test failed"
                + (f": {smoke_test_error}" if smoke_test_error else ".")
            )
        status = replace(
            status,
            available=not reasons,
            smoke_test_ran=True,
            smoke_test_ok=smoke_test_ok,
            smoke_test_error=smoke_test_error,
            reasons=tuple(reasons),
        )
    return status


def assert_native_runtime_available(
    config: MetalNativeRuntimeConfig | None = None,
    *,
    run_smoke_test: bool = False,
) -> MetalNativeRuntimeStatus:
    """Return native helper discovery status or raise with clear blockers."""
    status = discover_native_runtime(config, run_smoke_test=run_smoke_test)
    if status.available:
        return status

    raise RuntimeError(
        "Swift/Metal native helper is unavailable: "
        + "; ".join(status.unavailable_reasons)
    )


def validate_session_with_native_helper(
    session_manifest_path: Path,
    result_path: Path,
    config: MetalNativeRuntimeConfig | None = None,
) -> dict[str, Any]:
    """Run the native helper's contract validator for one session manifest."""
    status = assert_native_runtime_available(config, run_smoke_test=True)
    command = _native_helper_command(
        status,
        "validate_session",
        str(session_manifest_path),
        str(result_path),
    )
    try:
        result = _run_native_command(
            command,
            cwd=status.backend_dir,
            timeout=(config or MetalNativeRuntimeConfig()).smoke_timeout_s,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"Failed to launch Swift/Metal native helper: {exc}") from exc

    if result.returncode != 0:
        stderr = result.stderr.strip()
        stdout = result.stdout.strip()
        message = stderr or stdout or f"Swift helper exited with {result.returncode}"
        raise RuntimeError(f"Swift/Metal native helper failed: {message}")
    if not Path(result_path).is_file():
        raise RuntimeError(f"Swift/Metal native helper did not write {result_path}")
    return json.loads(Path(result_path).read_text(encoding="utf-8"))


class MetalNativeStandardSession:
    """Session wrapper for native helper contract validation."""

    def __init__(
        self,
        info: MetalNativeSessionInfo,
        geometry_payload: Any,
        *,
        owns_work_dir: bool,
        runtime_config: MetalNativeRuntimeConfig | None,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        self.info = info
        self.geometry_payload = geometry_payload
        self._owns_work_dir = owns_work_dir
        self._runtime_config = runtime_config
        self._extra_env = dict(extra_env) if extra_env else None
        self._closed = False
        self._operation_lock = RLock()
        self._operation_depth = 0
        self._process_lock = RLock()
        self._cancel_requested = Event()
        self._helper_process: subprocess.Popen | None = None
        self._helper_owner: Any = None
        self._helper_stdout: Any = None
        self._helper_stderr: Any = None
        self._helper_launch_key: Any = None
        self._active_request = False
        self.helper_diagnostics: dict[str, Any] = {}
        self.last_batch_diagnostics: dict[str, Any] = {}

    @classmethod
    def create_session(
        cls,
        grid: Any | None = None,
        physical_tags: Any | None = None,
        p1_space: Any | None = None,
        dp0_space: Any | None = None,
        *,
        geometry_buffers: Any | None = None,
        runtime_config: MetalNativeRuntimeConfig | None = None,
        work_dir: Path | None = None,
        session_id: str | None = None,
        keep_artifacts: bool = False,
        regular_triangle_order: int = 4,
        duffy_1d_order: int = 4,
        precision: str = "complex64",
        symmetry_plane: str | None = None,
        ground_plane: str | None = None,
        ground_plane_min_clearance_m: float = 0.0,
        aperture_tag: int | None = None,
        velocity_source_tags: Any | None = None,
        check_open_edges: bool = True,
        require_plane_contact: bool = True,
        runtime_status: MetalNativeRuntimeStatus | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> "MetalNativeStandardSession":
        """Create a Python-written session after native helper discovery.

        Pass an already-validated ``runtime_status`` to skip the discovery
        smoke test (a helper subprocess) when the caller just ran one.

        ``check_open_edges`` (default ``True``) enforces that every open
        boundary edge of a symmetry-reduced mesh lies on a requested symmetry
        plane. Pass ``False`` for open shells whose rim is a real free edge of
        the full (reduced + mirrored) geometry; see
        :func:`validate_native_symmetry_plane`. ``require_plane_contact=False``
        accepts a complete body whose mirror images are further physical
        copies, so it need not reach the plane.

        ``ground_plane`` names a rigid half-space boundary instead. It uses the
        SAME image kernel as ``symmetry_plane`` -- the helper is told about one
        mirror plane either way -- but the mesh contract is different: the body
        is complete and need not touch the plane, so it is checked by
        :func:`validate_native_ground_plane`. The two are mutually exclusive;
        the caller's ``SolveConfig`` already refuses the combination, and this
        repeats the check because the session is a public entry point.
        """
        from .geometry import build_metal_geometry_buffers
        from .geometry import validate_native_ground_plane
        from .geometry import validate_native_infinite_baffle_aperture
        from .geometry import validate_native_symmetry_plane
        from .session import GeometryPayload, write_geometry_buffers, write_json_manifest

        # The native helper currently hardcodes its quadrature rules; these
        # manifest fields are recorded but not yet honored, so reject silent
        # accuracy expectations until the helper reads them.
        if regular_triangle_order != 4 or duffy_1d_order != 4:
            raise ValueError(
                "regular_triangle_order and duffy_1d_order are fixed at 4; "
                "the native helper does not yet honor quadrature overrides"
            )
        if precision != "complex64":
            raise ValueError(
                "precision is fixed at 'complex64'; the native helper does not "
                "yet honor precision overrides"
            )

        status = runtime_status
        if status is None or not status.available:
            status = discover_native_runtime(runtime_config, run_smoke_test=True)
        if not status.available:
            raise RuntimeError(
                "Swift/Metal native helper is unavailable for session creation: "
                + "; ".join(status.unavailable_reasons)
            )
        status = _prepare_native_helper(status, runtime_config or MetalNativeRuntimeConfig())

        if geometry_buffers is None:
            if grid is None or physical_tags is None or p1_space is None:
                raise ValueError(
                    "grid, physical_tags, and p1_space are required when "
                    "geometry_buffers is not provided"
                )
            geometry_buffers = build_metal_geometry_buffers(
                grid,
                physical_tags,
                p1_space,
                dp0_space,
            )
        if symmetry_plane is not None and ground_plane is not None:
            raise ValueError(
                "symmetry_plane and ground_plane are mutually exclusive; the "
                "native helper carries one mirror-plane set per session"
            )
        symmetry_plane = validate_native_symmetry_plane(
            geometry_buffers,
            symmetry_plane,
            check_open_edges=check_open_edges,
            require_plane_contact=require_plane_contact,
        )
        ground_plane = validate_native_ground_plane(
            geometry_buffers,
            ground_plane,
            min_clearance_m=ground_plane_min_clearance_m,
        )
        if ground_plane is not None:
            # The manifest carries a single image-plane field. A rigid ground
            # plane and a mirror-reduced symmetry plane produce the identical
            # image sum -- reflect the trial point and its normal, add the
            # kernel -- so the helper needs no new mode. Everything that DOES
            # differ (surface-power scaling, frame projection, sphere dedupe,
            # mesh validation) is resolved on the Python side before this
            # point.
            symmetry_plane = ground_plane
        aperture_tag = validate_native_infinite_baffle_aperture(
            geometry_buffers,
            aperture_tag,
            velocity_source_tags=velocity_source_tags,
            symmetry_plane=symmetry_plane,
        )

        session_id = session_id or f"native-metal-{uuid4().hex[:12]}"
        owns_work_dir = work_dir is None and not keep_artifacts
        created_temp_dir = work_dir is None
        root = (
            Path(tempfile.mkdtemp(prefix="hornlab-native-metal-session-"))
            if work_dir is None
            else Path(work_dir)
        )
        try:
            geometry_dir = root / "geometry"
            mesh = write_geometry_buffers(
                geometry_buffers,
                geometry_dir,
                relative_to=root,
            )
            payload = GeometryPayload(
                session_id=session_id,
                mesh=mesh,
                p1_dof_count=geometry_buffers.p1_dof_count,
                dp0_dof_count=geometry_buffers.dp0_dof_count,
                regular_triangle_order=regular_triangle_order,
                duffy_1d_order=duffy_1d_order,
                precision=precision,
                symmetry_plane=symmetry_plane,
                aperture_tag=aperture_tag,
            )
            manifest_path = write_json_manifest(payload, root / "session.json")
        except BaseException:
            if created_temp_dir:
                shutil.rmtree(root, ignore_errors=True)
            raise
        info = MetalNativeSessionInfo(
            session_id=session_id,
            work_dir=root,
            manifest_path=manifest_path,
            geometry_dir=geometry_dir,
            runtime_status=status,
        )
        return cls(
            info,
            payload,
            owns_work_dir=owns_work_dir,
            runtime_config=runtime_config,
            extra_env=extra_env,
        )

    @_session_operation
    def validate_contract(self, *, result_name: str = "native-result.json") -> dict[str, Any]:
        """Run the Swift helper's session contract validator."""
        self._ensure_open()
        result_path = self.info.work_dir / result_name
        self._run_native_helper(
            "validate_session", payload_path=self.info.manifest_path, result_path=result_path,
        )
        return json.loads(result_path.read_text(encoding="utf-8"))

    @_session_operation
    def assert_replay_geometry(
        self, buffers: Any, *, symmetry_plane: str | None, ground_plane: str | None,
        ground_plane_min_clearance_m: float, check_open_edges: bool,
    ) -> None:
        """Validate a retained session against the current replay inputs."""
        from .geometry import (
            validate_native_ground_plane,
            validate_native_symmetry_plane,
        )

        payload = self.geometry_payload
        if (
            payload.symmetry_plane != (symmetry_plane or ground_plane)
            or payload.aperture_tag is not None
            or payload.p1_dof_count != buffers.p1_dof_count
            or payload.dp0_dof_count != buffers.dp0_dof_count
        ):
            raise ValueError("Replay geometry or image mode changed; create a new native session.")
        validate_native_symmetry_plane(buffers, symmetry_plane, check_open_edges=check_open_edges)
        validate_native_ground_plane(
            buffers, ground_plane, min_clearance_m=ground_plane_min_clearance_m,
        )
        # Compare with staged inputs; caller-owned arrays may have changed.
        for descriptor in payload.mesh.values():
            array = getattr(buffers, Path(descriptor.path).stem)
            if (tuple(array.shape) != tuple(descriptor.shape)
                    or array.tobytes(order="C") != (self.info.work_dir / descriptor.path).read_bytes()):
                raise ValueError("Replay mesh changed; close this session and create a new native session.")

    @_session_operation
    def assemble_standard_neumann(
        self,
        frequency_hz: float,
        k_real: float,
        neumann_dp0: NDArray[Any],
        *,
        formulation: str = "standard",
        k_imag: float = 0.0,
        operation_id: str | None = None,
    ) -> Any:
        """Assemble a standard-Neumann system through the native helper.

        This remains an experimental helper route for promotion validation. It
        is not wired into production solve routing.

        ``k_imag`` is the non-negative imaginary wavenumber part, following the
        same convention as the fused solve batch: ``k = k_real * (1 + i*shift)``
        means ``k_imag = k_real * shift``. The default of zero assembles the
        real-k ``standard`` operator this op has always produced, byte for byte.

        Pass a positive value to obtain the ``complex_k`` operator instead. That
        matters for anything studying conditioning or compressibility: on a
        closed body the real-k operator carries uncured interior resonances, and
        measurements taken on it do not describe what a ``complex_k`` solve sees.
        """
        from .session import (
            AssemblyPayload,
            DenseAssemblyResult,
            read_json_manifest,
            write_json_manifest,
        )

        self._ensure_open()
        k_imag_value = float(np.float32(k_imag))
        if not np.isfinite(k_imag_value) or k_imag_value < 0.0:
            raise ValueError("k_imag must be finite and non-negative")
        if formulation not in {"standard", "burton_miller"}:
            raise ValueError("unsupported native formulation")
        if formulation == "burton_miller" and k_imag_value != 0.0:
            raise ValueError("burton_miller requires real k")
        if formulation == "burton_miller" and self.geometry_payload.aperture_tag is not None:
            raise ValueError("burton_miller does not support coupled infinite-baffle solves")
        neumann = _require_complex_vector(
            "neumann_dp0",
            neumann_dp0,
            self.geometry_payload.dp0_dof_count,
        )
        op_id = operation_id or _operation_id("native-assembly", frequency_hz)
        op_dir = self.info.work_dir / op_id
        inputs_dir = op_dir / "inputs"
        outputs_dir = op_dir / "outputs"
        neumann_desc = _write_complex_vector(
            neumann,
            inputs_dir / "neumann",
            relative_to=self.info.work_dir,
        )
        n = self.geometry_payload.p1_dof_count
        outputs = {
            **_complex_output_descriptors(
                outputs_dir,
                key_prefix="A",
                file_prefix="A",
                shape=(n, n),
                relative_to=self.info.work_dir,
            ),
            **_complex_output_descriptors(
                outputs_dir,
                key_prefix="rhs",
                file_prefix="rhs",
                shape=(n,),
                relative_to=self.info.work_dir,
            ),
        }
        payload = AssemblyPayload(
            session_id=self.info.session_id,
            frequency_hz=frequency_hz,
            k_real_f32=float(np.float32(k_real)),
            k_imag_f32=k_imag_value,
            formulation=formulation,
            neumann_dp0=neumann_desc,
            outputs=outputs,
        )
        payload_path = write_json_manifest(payload, op_dir / "assembly.json")
        result_path = op_dir / "assembly-result.json"
        self._run_native_helper(
            "assemble_standard_neumann",
            payload_path=payload_path,
            result_path=result_path,
        )
        result = read_json_manifest(result_path)
        if formulation == "burton_miller" and result.get("formulation") != "burton_miller":
            raise RuntimeError("native helper did not acknowledge burton_miller formulation")
        _warn_if_zero_image_duffy_pairs(result)
        # Fail loudly rather than silently returning a real-k operator when a
        # shift was requested: an older helper simply ignores the new field, and
        # a conditioning study run against the wrong operator looks entirely
        # plausible while measuring nothing it claims to.
        if k_imag_value != 0.0:
            acknowledged = result.get("k_imag_f32")
            if acknowledged is None or float(acknowledged) != k_imag_value:
                raise RuntimeError(
                    "native helper did not acknowledge k_imag_f32="
                    f"{k_imag_value!r} (reported {acknowledged!r}); it predates "
                    "complex-k support on assemble_standard_neumann, so the "
                    "returned matrix is the real-k operator"
                )
        return DenseAssemblyResult(
            session_id=str(result["session_id"]),
            frequency_hz=float(result["frequency_hz"]),
            matrix_real_f32=self.info.work_dir / result["matrix_real_f32"],
            matrix_imag_f32=self.info.work_dir / result["matrix_imag_f32"],
            rhs_real_f32=self.info.work_dir / result["rhs_real_f32"],
            rhs_imag_f32=self.info.work_dir / result["rhs_imag_f32"],
            matrix_shape=tuple(int(v) for v in result["matrix_shape"]),
            rhs_shape=tuple(int(v) for v in result["rhs_shape"]),
            matrix_layout=str(result["matrix_layout"]),
        )

    @_session_operation
    def assemble_standard_neumann_batch(
        self,
        frequency_hz: NDArray[Any],
        k_real: NDArray[Any],
        neumann_dp0: NDArray[Any],
        *,
        operation_id: str = "assembly-batch",
    ) -> list[Any]:
        """Assemble multiple standard-Neumann systems in one native helper run."""
        from .session import (
            BatchAssemblyPayload,
            DenseAssemblyResult,
            read_json_manifest,
            write_json_manifest,
        )

        self._ensure_open()
        frequencies = np.asarray(frequency_hz, dtype=np.float64)
        k_values = np.asarray(k_real, dtype=np.float32)
        neumann_values = np.asarray(neumann_dp0)
        if frequencies.ndim != 1 or frequencies.size == 0:
            raise ValueError("frequency_hz must be a non-empty 1D array")
        if k_values.shape != frequencies.shape:
            raise ValueError("k_real must have the same shape as frequency_hz")
        if neumann_values.shape != (
            frequencies.size,
            self.geometry_payload.dp0_dof_count,
        ):
            raise ValueError(
                "neumann_dp0 must have shape "
                f"{(frequencies.size, self.geometry_payload.dp0_dof_count)}, "
                f"got {neumann_values.shape}"
            )
        if not np.issubdtype(neumann_values.dtype, np.complexfloating):
            raise ValueError("neumann_dp0 must be complex")
        if not np.all(np.isfinite(neumann_values)):
            raise ValueError("neumann_dp0 must contain only finite values")

        op_dir = self.info.work_dir / operation_id
        inputs_dir = op_dir / "inputs"
        outputs_root = op_dir / "outputs"
        n = self.geometry_payload.p1_dof_count
        cases: list[dict[str, Any]] = []
        for idx, (freq, kval) in enumerate(zip(frequencies, k_values)):
            case_id = f"case-{idx:04d}-{float(freq):.6g}hz"
            case_input = inputs_dir / case_id
            case_output = outputs_root / case_id
            neumann = _write_complex_vector(
                np.ascontiguousarray(neumann_values[idx], dtype=np.complex64),
                case_input / "neumann",
                relative_to=self.info.work_dir,
            )
            outputs = {
                "matrix_layout": "row_major_c",
                **_descriptor_manifests(
                    {
                        **_complex_output_descriptors(
                            case_output,
                            key_prefix="A",
                            file_prefix="A",
                            shape=(n, n),
                            relative_to=self.info.work_dir,
                        ),
                        **_complex_output_descriptors(
                            case_output,
                            key_prefix="rhs",
                            file_prefix="rhs",
                            shape=(n,),
                            relative_to=self.info.work_dir,
                        ),
                    }
                ),
            }
            cases.append(
                {
                    "case_id": case_id,
                    "frequency_hz": float(freq),
                    "k_real_f32": float(np.float32(kval)),
                    "neumann_dp0": _descriptor_manifests(neumann),
                    "outputs": outputs,
                }
            )

        payload = BatchAssemblyPayload(
            session_id=self.info.session_id,
            cases=tuple(cases),
        )
        payload_path = write_json_manifest(payload, op_dir / "assembly-batch.json")
        result_path = op_dir / "assembly-batch-result.json"
        self._run_native_helper(
            "assemble_standard_neumann_batch",
            payload_path=payload_path,
            result_path=result_path,
        )
        result = read_json_manifest(result_path)
        case_results = _case_results_from_manifest(
            result,
            expected_count=int(frequencies.size),
            op="assemble_standard_neumann_batch",
        )
        for case_result in case_results:
            _warn_if_zero_image_duffy_pairs(case_result)
        return [
            DenseAssemblyResult(
                session_id=str(case_result["session_id"]),
                frequency_hz=float(case_result["frequency_hz"]),
                matrix_real_f32=self.info.work_dir
                / case_result["matrix_real_f32"],
                matrix_imag_f32=self.info.work_dir
                / case_result["matrix_imag_f32"],
                rhs_real_f32=self.info.work_dir / case_result["rhs_real_f32"],
                rhs_imag_f32=self.info.work_dir / case_result["rhs_imag_f32"],
                matrix_shape=tuple(int(v) for v in case_result["matrix_shape"]),
                rhs_shape=tuple(int(v) for v in case_result["rhs_shape"]),
                matrix_layout=str(case_result["matrix_layout"]),
            )
            for case_result in case_results
        ]

    @_session_operation
    def assemble_solve_standard_neumann_batch(
        self,
        frequency_hz: NDArray[Any],
        k_real: NDArray[Any],
        neumann_dp0: NDArray[Any],
        *,
        operation_id: str = "assembly-solve-batch",
    ) -> list[Any]:
        """Assemble and directly solve standard-Neumann systems in one helper run."""
        from .session import (
            BatchAssemblySolvePayload,
            DenseSolveResult,
            read_json_manifest,
            write_json_manifest,
        )

        self._ensure_open()
        frequencies = np.asarray(frequency_hz, dtype=np.float64)
        k_values = np.asarray(k_real, dtype=np.float32)
        neumann_values = np.asarray(neumann_dp0)
        if frequencies.ndim != 1 or frequencies.size == 0:
            raise ValueError("frequency_hz must be a non-empty 1D array")
        if k_values.shape != frequencies.shape:
            raise ValueError("k_real must have the same shape as frequency_hz")
        if neumann_values.shape != (
            frequencies.size,
            self.geometry_payload.dp0_dof_count,
        ):
            raise ValueError(
                "neumann_dp0 must have shape "
                f"{(frequencies.size, self.geometry_payload.dp0_dof_count)}, "
                f"got {neumann_values.shape}"
            )
        if not np.issubdtype(neumann_values.dtype, np.complexfloating):
            raise ValueError("neumann_dp0 must be complex")
        if not np.all(np.isfinite(neumann_values)):
            raise ValueError("neumann_dp0 must contain only finite values")

        op_dir = self.info.work_dir / operation_id
        inputs_dir = op_dir / "inputs"
        outputs_root = op_dir / "outputs"
        n = self.geometry_payload.p1_dof_count
        cases: list[dict[str, Any]] = []
        for idx, (freq, kval) in enumerate(zip(frequencies, k_values)):
            case_id = f"case-{idx:04d}-{float(freq):.6g}hz"
            case_input = inputs_dir / case_id
            case_output = outputs_root / case_id
            neumann = _write_complex_vector(
                np.ascontiguousarray(neumann_values[idx], dtype=np.complex64),
                case_input / "neumann",
                relative_to=self.info.work_dir,
            )
            outputs = _descriptor_manifests(
                _complex_output_descriptors(
                    case_output,
                    key_prefix="pressure",
                    file_prefix="pressure",
                    shape=(n,),
                    relative_to=self.info.work_dir,
                )
            )
            cases.append(
                {
                    "case_id": case_id,
                    "frequency_hz": float(freq),
                    "k_real_f32": float(np.float32(kval)),
                    "neumann_dp0": _descriptor_manifests(neumann),
                    "outputs": outputs,
                }
            )

        payload = BatchAssemblySolvePayload(
            session_id=self.info.session_id,
            cases=tuple(cases),
        )
        payload_path = write_json_manifest(
            payload,
            op_dir / "assembly-solve-batch.json",
        )
        result_path = op_dir / "assembly-solve-batch-result.json"
        self._run_native_helper(
            "assemble_solve_standard_neumann_batch",
            payload_path=payload_path,
            result_path=result_path,
        )
        result = read_json_manifest(result_path)
        case_results = _case_results_from_manifest(
            result,
            expected_count=int(frequencies.size),
            op="assemble_solve_standard_neumann_batch",
        )
        for case_result in case_results:
            _warn_if_zero_image_duffy_pairs(case_result)
        return [
            DenseSolveResult(
                session_id=str(case_result["session_id"]),
                frequency_hz=float(case_result["frequency_hz"]),
                pressure_real_f32=self.info.work_dir
                / case_result["pressure_real_f32"],
                pressure_imag_f32=self.info.work_dir
                / case_result["pressure_imag_f32"],
                shape=tuple(int(v) for v in case_result["shape"]),
                assembly_s=float(case_result["assembly_seconds"]),
                dense_solve_s=float(case_result["dense_solve_seconds"]),
                lapack_info=int(case_result["lapack_info"]),
            )
            for case_result in case_results
        ]

    @_session_operation
    def assemble_solve_evaluate_standard_neumann_batch(
        self,
        frequency_hz: NDArray[Any],
        k_real: NDArray[Any],
        neumann_dp0: NDArray[Any],
        observation_points: NDArray[Any],
        *,
        formulation: str = "standard",
        k_imag_f32: NDArray[Any] | None = None,
        impedance_sources: (
            dict[int, complex]
            | list[dict[int, complex] | None]
            | None
        ) = None,
        batch_id: str = "batch",
        operation_id: str = "assembly-solve-field-batch",
        source_tags: list[int] | tuple[int, ...] | None = None,
        impedance_source_tag: int | None = None,
        write_surface_pressure: bool = True,
        write_batched_field: bool = False,
        on_case_result: Any | None = None,
        dense_solve_dtype: str = "float32",
        chief_points: NDArray[Any] | None = None,
        chief_weight: float = 1.0,
        extra_neumann_dp0: NDArray[Any] | None = None,
        extra_impedance_source_tags: (
            list[int | None] | tuple[int | None, ...] | None
        ) = None,
    ) -> list[Any]:
        """Assemble, solve, and evaluate field in one resident helper run.

        When ``on_case_result`` is provided, the helper streams per-case
        result manifests to disk as each case completes and
        ``on_case_result(index, result)`` fires per case while the batch is
        still running. Returning exactly ``False`` from the callback
        terminates the helper; the cases solved so far are returned. Streamed
        results do not carry whole-batch diagnostics (the batch is still in
        flight when each case completes).

        ``extra_neumann_dp0`` (shape ``(n_extra, n_freq, dp0_dof_count)``)
        adds additional velocity sources per case: the helper assembles and
        factors each case's operator ONCE and back-substitutes one RHS per
        source (multi-RHS). Per-extra-source outputs land in each result's
        ``extra_sources`` tuple; the primary source's outputs are unchanged.
        ``extra_impedance_source_tags`` optionally names the tag whose
        area-averaged pressure becomes each extra source's ``impedance``
        reduction (one entry per extra source, ``None`` to skip). Requires a
        helper binary with multi-source support; the per-case ``multi_source``
        acknowledgement fails loudly on a stale binary.
        """
        if formulation not in {"standard", "complex_k", "burton_miller"}:
            raise ValueError("unsupported native formulation")
        from .session import (
            BatchAssemblySolveFieldPayload,
            read_json_manifest,
            write_binary_array,
            write_json_manifest,
            _require_observation_points_3xn,
        )

        self._ensure_open()
        self.last_batch_diagnostics = {}
        if on_case_result is not None and write_batched_field:
            raise ValueError(
                "on_case_result streaming requires per-case field outputs; "
                "disable write_batched_field"
            )
        frequencies = np.asarray(frequency_hz, dtype=np.float64)
        k_values = np.asarray(k_real, dtype=np.float32)
        k_imag_values = (
            np.zeros_like(k_values, dtype=np.float32)
            if k_imag_f32 is None
            else np.asarray(k_imag_f32, dtype=np.float32)
        )
        neumann_values = np.asarray(neumann_dp0)
        if frequencies.ndim != 1 or frequencies.size == 0:
            raise ValueError("frequency_hz must be a non-empty 1D array")
        if k_values.shape != frequencies.shape:
            raise ValueError("k_real must have the same shape as frequency_hz")
        if k_imag_values.shape != frequencies.shape:
            raise ValueError("k_imag_f32 must have the same shape as frequency_hz")
        if np.any(k_imag_values < 0):
            raise ValueError("k_imag_f32 must be non-negative")
        if neumann_values.shape != (
            frequencies.size,
            self.geometry_payload.dp0_dof_count,
        ):
            raise ValueError(
                "neumann_dp0 must have shape "
                f"{(frequencies.size, self.geometry_payload.dp0_dof_count)}, "
                f"got {neumann_values.shape}"
            )
        if not np.issubdtype(neumann_values.dtype, np.complexfloating):
            raise ValueError("neumann_dp0 must be complex")
        if not np.all(np.isfinite(neumann_values)):
            raise ValueError("neumann_dp0 must contain only finite values")
        extra_neumann_values: NDArray[Any] | None = None
        n_extra_sources = 0
        if extra_neumann_dp0 is not None:
            extra_neumann_values = np.asarray(extra_neumann_dp0)
            if extra_neumann_values.ndim != 3 or extra_neumann_values.shape[1:] != (
                frequencies.size,
                self.geometry_payload.dp0_dof_count,
            ):
                raise ValueError(
                    "extra_neumann_dp0 must have shape "
                    f"(n_extra, {frequencies.size}, "
                    f"{self.geometry_payload.dp0_dof_count}), "
                    f"got {extra_neumann_values.shape}"
                )
            if extra_neumann_values.shape[0] == 0:
                raise ValueError("extra_neumann_dp0 must be None or non-empty")
            if not np.issubdtype(extra_neumann_values.dtype, np.complexfloating):
                raise ValueError("extra_neumann_dp0 must be complex")
            if not np.all(np.isfinite(extra_neumann_values)):
                raise ValueError(
                    "extra_neumann_dp0 must contain only finite values"
                )
            n_extra_sources = int(extra_neumann_values.shape[0])
        if extra_impedance_source_tags is not None:
            if n_extra_sources == 0:
                raise ValueError(
                    "extra_impedance_source_tags requires extra_neumann_dp0"
                )
            if len(extra_impedance_source_tags) != n_extra_sources:
                raise ValueError(
                    "extra_impedance_source_tags must have one entry per "
                    f"extra source ({n_extra_sources}), got "
                    f"{len(extra_impedance_source_tags)}"
                )
            for tag in extra_impedance_source_tags:
                if tag is not None and int(tag) < 0:
                    raise ValueError(
                        "extra_impedance_source_tags entries must be "
                        "non-negative integers or None"
                    )
        def _beta_payload(
            sources: dict[int, complex] | None,
        ) -> dict[str, list[float]] | None:
            if not sources:
                return None
            out: dict[str, list[float]] = {}
            for tag, beta in sources.items():
                tag_value = int(tag)
                beta_value = complex(beta)
                if tag_value < 0:
                    raise ValueError("impedance_sources tags must be non-negative")
                if not np.isfinite(beta_value.real) or not np.isfinite(
                    beta_value.imag
                ):
                    raise ValueError("impedance_sources values must be finite")
                out[str(tag_value)] = [
                    float(np.float32(beta_value.real)),
                    float(np.float32(beta_value.imag)),
                ]
            return out

        # Accept either a single dict (back-compat: one Robin payload reused
        # for every case) or a per-frequency list of dicts (one per case, for
        # impedance_source_callback / beta(f)). Build one payload per case.
        if isinstance(impedance_sources, list):
            if len(impedance_sources) != frequencies.size:
                raise ValueError(
                    "impedance_sources list must have one dict per frequency "
                    f"({frequencies.size}), got {len(impedance_sources)}"
                )
            impedance_payloads = [_beta_payload(d) for d in impedance_sources]
        else:
            shared = _beta_payload(impedance_sources)
            impedance_payloads = [shared] * int(frequencies.size)
        expect_complex_k_per_case = [
            bool(k_imag != 0.0) for k_imag in k_imag_values
        ]
        # Complex-k and Robin capabilities are checked PER CASE: either can be
        # active on some frequencies and absent on others, so batch-global
        # expectations would falsely flag ordinary real-k/no-Robin cases as
        # coming from a stale helper binary at _dense_solve_field_result.
        expect_robin_per_case = [payload is not None for payload in impedance_payloads]
        if dense_solve_dtype not in {"float32", "float64"}:
            raise ValueError("dense_solve_dtype must be 'float32' or 'float64'")
        # The dtype routes to the helper via env var (HORNLAB_METAL_BEM_NATIVE_
        # DENSE_SOLVE_DTYPE) set sweep-globally in sweep._native_env_overrides;
        # this kwarg only drives the capability handshake so a stale binary that
        # predates float64 support errors loudly instead of silently running f32.
        expect_float64 = dense_solve_dtype == "float64"
        expect_multi_source = n_extra_sources > 0
        aperture_tag_value = self.geometry_payload.aperture_tag
        expect_coupled_ib = aperture_tag_value is not None
        if formulation == "burton_miller":
            if expect_coupled_ib:
                raise ValueError("burton_miller does not support coupled infinite-baffle solves")
            if any(expect_robin_per_case):
                raise ValueError("burton_miller requires prescribed-Neumann boundaries")
            if any(expect_complex_k_per_case) or chief_points is not None:
                raise ValueError("burton_miller requires real k and no CHIEF points")
            if expect_multi_source:
                raise ValueError("burton_miller extra_neumann_dp0 is unsupported")

        points_3xn = _require_observation_points_3xn(observation_points)
        n_obs = int(points_3xn.shape[1])
        # Each invocation owns its inputs and outputs, including when callers
        # reuse the default operation label. Keep earlier artifacts intact.
        op_dir = self.info.work_dir / operation_id / uuid4().hex
        inputs_dir = op_dir / "inputs"
        outputs_root = op_dir / "outputs"
        source_tag_values = (
            [int(tag) for tag in source_tags] if source_tags is not None else None
        )
        if source_tag_values is not None and any(tag < 0 for tag in source_tag_values):
            raise ValueError("source_tags must be non-negative integers")
        impedance_tag_value = (
            int(impedance_source_tag) if impedance_source_tag is not None else None
        )
        if impedance_tag_value is not None and impedance_tag_value < 0:
            raise ValueError("impedance_source_tag must be a non-negative integer")
        obs_desc = write_binary_array(
            points_3xn,
            inputs_dir / "obs_points_3xn_f32.bin",
            dtype=np.float32,
            relative_to=self.info.work_dir,
        )
        # Shared CHIEF interior overdetermination points (3, m) f32, written once
        # like obs_points. When present, every case's dense solve becomes an
        # overdetermined least-squares (zgels) solve in the helper. The kwarg
        # presence also drives the capability handshake (expect_chief) so a stale
        # binary that predates CHIEF errors loudly instead of silently ignoring it.
        chief_desc = None
        expect_chief = chief_points is not None
        if expect_chief:
            chief_arr = np.asarray(chief_points, dtype=np.float32)
            if chief_arr.ndim != 2 or chief_arr.shape[0] != 3:
                raise ValueError("chief_points must have shape (3, m)")
            if chief_arr.shape[1] == 0:
                raise ValueError("chief_points must be non-empty when set")
            if not np.all(np.isfinite(chief_arr)):
                raise ValueError("chief_points must be finite")
            if not (np.isfinite(chief_weight) and float(chief_weight) > 0):
                raise ValueError("chief_weight must be finite and positive")
            chief_desc = write_binary_array(
                np.ascontiguousarray(chief_arr),
                inputs_dir / "chief_points_3xm_f32.bin",
                dtype=np.float32,
                relative_to=self.info.work_dir,
            )
        n = self.geometry_payload.p1_dof_count
        # Multi-source cases append one field row per source per case, so the
        # batched layout is (n_freq * sources_per_case, n_obs) with source 0
        # first within each case block.
        sources_per_case = 1 + n_extra_sources
        batch_outputs: dict[str, Any] | None = None
        if write_batched_field:
            batch_outputs = _descriptor_manifests(
                _complex_output_descriptors(
                    outputs_root,
                    key_prefix="observation_pressure",
                    file_prefix="obs_pressure",
                    shape=(frequencies.size * sources_per_case, n_obs),
                    relative_to=self.info.work_dir,
                )
            )
        cases: list[dict[str, Any]] = []
        for idx, (freq, kval, kimag) in enumerate(
            zip(frequencies, k_values, k_imag_values)
        ):
            case_id = f"case-{idx:04d}-{float(freq):.6g}hz"
            case_input = inputs_dir / case_id
            case_output = outputs_root / case_id
            neumann = _write_complex_vector(
                np.ascontiguousarray(neumann_values[idx], dtype=np.complex64),
                case_input / "neumann",
                relative_to=self.info.work_dir,
            )
            outputs = _solve_field_output_manifests(
                case_output,
                surface_shape=(n,),
                field_shape=(n_obs,),
                write_field=not write_batched_field,
                write_surface=write_surface_pressure,
                relative_to=self.info.work_dir,
            )
            extra_sources_payload: list[dict[str, Any]] = []
            for extra_idx in range(n_extra_sources):
                assert extra_neumann_values is not None
                source_dir = case_input / f"extra-source-{extra_idx + 1:02d}"
                source_output = case_output / f"extra-source-{extra_idx + 1:02d}"
                extra_neumann = _write_complex_vector(
                    np.ascontiguousarray(
                        extra_neumann_values[extra_idx, idx], dtype=np.complex64
                    ),
                    source_dir / "neumann",
                    relative_to=self.info.work_dir,
                )
                extra_outputs = _solve_field_output_manifests(
                    source_output,
                    surface_shape=(n,),
                    field_shape=(n_obs,),
                    write_field=not write_batched_field,
                    write_surface=write_surface_pressure,
                    relative_to=self.info.work_dir,
                )
                extra_tag = (
                    extra_impedance_source_tags[extra_idx]
                    if extra_impedance_source_tags is not None
                    else None
                )
                extra_sources_payload.append(
                    {
                        "neumann_dp0": _descriptor_manifests(extra_neumann),
                        "outputs": extra_outputs,
                        **(
                            {"impedance_source_tag": int(extra_tag)}
                            if extra_tag is not None
                            else {}
                        ),
                    }
                )
            cases.append(
                {
                    "case_id": case_id,
                    "frequency_hz": float(freq),
                    "k_real_f32": float(np.float32(kval)),
                    **({"formulation": "burton_miller"} if formulation == "burton_miller" else {}),
                    "k_imag_f32": float(np.float32(kimag)),
                    "field_k_real_f32": float(np.float32(kval)),
                    "neumann_dp0": _descriptor_manifests(neumann),
                    "observation_points": obs_desc.to_manifest(),
                    "outputs": outputs,
                    **(
                        {"extra_sources": extra_sources_payload}
                        if extra_sources_payload
                        else {}
                    ),
                    **(
                        {"source_tags": source_tag_values}
                        if source_tag_values is not None
                        else {}
                    ),
                    **(
                        {"impedance_source_tag": impedance_tag_value}
                        if impedance_tag_value is not None
                        else {}
                    ),
                    **(
                        {"impedance_sources": impedance_payloads[idx]}
                        if impedance_payloads[idx]
                        else {}
                    ),
                    **(
                        {"aperture_tag": int(aperture_tag_value)}
                        if aperture_tag_value is not None
                        else {}
                    ),
                    **(
                        {
                            "chief_points": chief_desc.to_manifest(),
                            "chief_weight": float(chief_weight),
                        }
                        if chief_desc is not None
                        else {}
                    ),
                }
            )

        case_results_dir = op_dir / "case-results"
        payload = BatchAssemblySolveFieldPayload(
            session_id=self.info.session_id,
            batch_id=batch_id,
            cases=tuple(cases),
            batch_outputs=batch_outputs,
            case_results_dir=(
                case_results_dir.relative_to(self.info.work_dir).as_posix()
                if on_case_result is not None
                else None
            ),
        )
        payload_path = write_json_manifest(
            payload,
            op_dir / "assembly-solve-field-batch.json",
        )
        result_path = op_dir / "assembly-solve-field-batch-result.json"

        if on_case_result is not None:
            # Reusing a batch ID must not replay case files from an older
            # completed/cancelled request before the new helper writes them.
            if case_results_dir.exists():
                shutil.rmtree(case_results_dir)
            return self._stream_assemble_solve_evaluate(
                payload_path=payload_path,
                result_path=result_path,
                case_results_dir=case_results_dir,
                expected_count=int(frequencies.size),
                on_case_result=on_case_result,
                expect_complex_k_per_case=expect_complex_k_per_case,
                expect_robin_per_case=expect_robin_per_case,
                expect_float64=expect_float64,
                expect_chief=expect_chief,
                expect_multi_source=expect_multi_source,
                expect_coupled_ib=expect_coupled_ib,
                expect_bm=formulation == "burton_miller",
            )

        self._run_native_helper(
            "assemble_solve_evaluate_standard_neumann_batch",
            payload_path=payload_path,
            result_path=result_path,
        )
        result = read_json_manifest(result_path)
        case_results = _case_results_from_manifest(
            result,
            expected_count=int(frequencies.size),
            op="assemble_solve_evaluate_standard_neumann_batch",
        )
        batch_diagnostics = _native_batch_diagnostics(result)
        self.last_batch_diagnostics = batch_diagnostics
        return [
            self._dense_solve_field_result(
                case_result,
                batch_diagnostics,
                expect_complex_k=expect_complex_k_per_case[idx],
                expect_robin=expect_robin_per_case[idx],
                expect_float64=expect_float64,
                expect_chief=expect_chief,
                expect_multi_source=expect_multi_source,
                expect_coupled_ib=expect_coupled_ib,
                expect_bm=formulation == "burton_miller",
            )
            for idx, case_result in enumerate(case_results)
        ]

    def _dense_solve_field_result(
        self,
        case_result: dict[str, Any],
        batch_diagnostics: dict[str, Any],
        expect_complex_k: bool = False,
        expect_robin: bool = False,
        expect_float64: bool = False,
        expect_chief: bool = False,
        expect_multi_source: bool = False,
        expect_coupled_ib: bool = False,
        expect_bm: bool = False,
    ) -> Any:
        from .session import DenseSolveFieldResult, ExtraSourceSolveResult

        work_dir = self.info.work_dir
        pressure_real = case_result.get("pressure_real_f32")
        pressure_imag = case_result.get("pressure_imag_f32")
        diagnostics = _native_case_diagnostics(
            case_result,
            batch_diagnostics=batch_diagnostics,
        )
        if expect_bm and diagnostics.get("assembly_mode") != "burton_miller":
            raise RuntimeError("native helper did not acknowledge burton_miller formulation")
        _warn_if_zero_image_duffy_pairs(case_result)
        if expect_complex_k and diagnostics.get("complex_k") is not True:
            raise RuntimeError(
                "native helper acknowledged no complex-k support; the helper "
                "binary predates k_imag_f32. Rebuild with "
                "`swift build -c release` in "
                "hornlab_metal_bem/metal/native_helper or unset "
                "HORNLAB_METAL_BEM_NATIVE."
            )
        if expect_robin and diagnostics.get("robin_boundary") is not True:
            raise RuntimeError(
                "native helper acknowledged no Robin boundary support; the "
                "helper binary predates impedance_sources. Rebuild with "
                "`swift build -c release` in "
                "hornlab_metal_bem/metal/native_helper or unset "
                "HORNLAB_METAL_BEM_NATIVE."
            )
        if expect_float64 and diagnostics.get("dense_solve_dtype") != "float64":
            raise RuntimeError(
                "native helper did not run the float64 dense solve. Either the "
                "helper binary predates dense_solve_dtype (rebuild with "
                "`swift build -c release` in "
                "hornlab_metal_bem/metal/native_helper or unset "
                "HORNLAB_METAL_BEM_NATIVE), or the helper env lacks "
                "HORNLAB_METAL_BEM_NATIVE_DENSE_SOLVE_DTYPE=float64 — solve()/"
                "solve_frequencies() set it automatically, but direct session "
                "callers must pass it in extra_env themselves (this kwarg only "
                "drives the capability handshake)."
            )
        if expect_chief and diagnostics.get("chief_points") is not True:
            raise RuntimeError(
                "native helper acknowledged no CHIEF support; the helper binary "
                "predates chief_points. Rebuild with "
                "`swift build -c release` in "
                "hornlab_metal_bem/metal/native_helper or unset "
                "HORNLAB_METAL_BEM_NATIVE."
            )
        if expect_multi_source and case_result.get("multi_source") is not True:
            raise RuntimeError(
                "native helper acknowledged no multi-source support; the "
                "helper binary predates extra_sources (multi-RHS). Rebuild "
                "with `swift build -c release` in "
                "hornlab_metal_bem/metal/native_helper or unset "
                "HORNLAB_METAL_BEM_NATIVE."
            )
        if expect_coupled_ib and diagnostics.get("coupled_ib") is not True:
            raise RuntimeError(
                "native helper acknowledged no coupled infinite-baffle support; "
                "the helper binary predates aperture_tag. Rebuild with "
                "`swift build -c release` in "
                "hornlab_metal_bem/metal/native_helper or unset "
                "HORNLAB_METAL_BEM_NATIVE."
            )
        extra_sources = tuple(
            ExtraSourceSolveResult(
                source_index=int(raw["source_index"]),
                pressure_real_f32=(
                    work_dir / str(raw["pressure_real_f32"])
                    if raw.get("pressure_real_f32") is not None
                    else None
                ),
                pressure_imag_f32=(
                    work_dir / str(raw["pressure_imag_f32"])
                    if raw.get("pressure_imag_f32") is not None
                    else None
                ),
                pressure_shape=tuple(int(v) for v in raw["pressure_shape"]),
                field_real_f32=work_dir / raw["observation_pressure_real_f32"],
                field_imag_f32=work_dir / raw["observation_pressure_imag_f32"],
                field_shape=tuple(int(v) for v in raw["field_shape"]),
                field_s=float(raw.get("field_seconds", 0.0)),
                field_row_index=(
                    int(raw["field_row_index"])
                    if raw.get("field_row_index") is not None
                    else None
                ),
                field_batch_shape=(
                    tuple(int(v) for v in raw["field_batch_shape"])
                    if raw.get("field_batch_shape") is not None
                    else None
                ),
                impedance=_complex_from_manifest(raw.get("impedance")),
                surface_pressure_avg=_complex_map_from_manifest(
                    raw.get("surface_pressure_avg")
                ),
            )
            for raw in case_result.get("extra_source_results") or ()
        )
        return DenseSolveFieldResult(
            session_id=str(case_result["session_id"]),
            batch_id=str(case_result["batch_id"]),
            frequency_hz=float(case_result["frequency_hz"]),
            pressure_real_f32=(
                work_dir / str(pressure_real)
                if pressure_real is not None
                else None
            ),
            pressure_imag_f32=(
                work_dir / str(pressure_imag)
                if pressure_imag is not None
                else None
            ),
            pressure_shape=tuple(int(v) for v in case_result["pressure_shape"]),
            field_real_f32=work_dir
            / case_result["observation_pressure_real_f32"],
            field_imag_f32=work_dir
            / case_result["observation_pressure_imag_f32"],
            field_shape=tuple(int(v) for v in case_result["field_shape"]),
            assembly_s=float(case_result["assembly_seconds"]),
            dense_solve_s=float(case_result["dense_solve_seconds"]),
            field_s=float(case_result["field_seconds"]),
            lapack_info=int(case_result["lapack_info"]),
            field_row_index=(
                int(case_result["field_row_index"])
                if case_result.get("field_row_index") is not None
                else None
            ),
            field_batch_shape=(
                tuple(int(v) for v in case_result["field_batch_shape"])
                if case_result.get("field_batch_shape") is not None
                else None
            ),
            impedance=_complex_from_manifest(case_result.get("impedance")),
            surface_pressure_avg=_complex_map_from_manifest(
                case_result.get("surface_pressure_avg")
            ),
            diagnostics=diagnostics,
            extra_sources=extra_sources,
        )

    def _stream_assemble_solve_evaluate(
        self,
        *,
        payload_path: Path,
        result_path: Path,
        case_results_dir: Path,
        expected_count: int,
        on_case_result: Any,
        expect_complex_k_per_case: list[bool] | None = None,
        expect_robin_per_case: list[bool] | None = None,
        expect_float64: bool = False,
        expect_chief: bool = False,
        expect_multi_source: bool = False,
        expect_coupled_ib: bool = False,
        expect_bm: bool = False,
    ) -> list[Any]:
        """Run one batch helper invocation, firing callbacks per case.

        Per-case results are tailed from ``case_results_dir`` while the
        helper is still solving later frequencies. A ``False`` return from
        ``on_case_result`` terminates the helper early; the cases already
        solved are returned and their outputs stay on disk. Helpers that
        predate streamed case results fall back to the one-shot protocol:
        callbacks then fire from the final batch manifest after exit.
        """
        from .session import read_json_manifest

        if expect_complex_k_per_case is None:
            expect_complex_k_per_case = [False] * expected_count
        if expect_robin_per_case is None:
            expect_robin_per_case = [False] * expected_count
        op = "assemble_solve_evaluate_standard_neumann_batch"
        solved_fields: list[Any] = []
        request = read_json_manifest(payload_path)

        def validate_case_identity(case: dict[str, Any], index: int) -> None:
            expected = {
                "session_id": request["session_id"],
                "batch_id": request["batch_id"],
                "case_id": request["cases"][index]["case_id"],
                "frequency_hz": request["cases"][index]["frequency_hz"],
            }
            if any(case.get(key) != value for key, value in expected.items()):
                raise RuntimeError(
                    f"Native streamed case {index} identity does not match the request; "
                    "rerun the batch with the current native helper."
                )

        def consume_available_cases() -> bool:
            """Fire callbacks for ready case files; True when stop requested."""
            while len(solved_fields) < expected_count:
                case_path = case_results_dir / f"case-{len(solved_fields):04d}.json"
                if not case_path.is_file():
                    return False
                try:
                    case_result = json.loads(case_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    return False  # An atomic write can briefly expose an empty destination.
                validate_case_identity(case_result, len(solved_fields))
                solved = self._dense_solve_field_result(
                    case_result,
                    {},
                    expect_complex_k=expect_complex_k_per_case[len(solved_fields)],
                    expect_robin=expect_robin_per_case[len(solved_fields)],
                    expect_float64=expect_float64,
                    expect_chief=expect_chief,
                    expect_multi_source=expect_multi_source,
                    expect_coupled_ib=expect_coupled_ib,
                    expect_bm=expect_bm,
                )
                solved_fields.append(solved)
                if on_case_result(len(solved_fields) - 1, solved) is False:
                    return True
            return False

        completed = self._run_native_helper_streaming(
            op,
            payload_path=payload_path,
            result_path=result_path,
            poll=consume_available_cases,
        )
        if not completed:
            return solved_fields

        result = read_json_manifest(result_path)
        case_results = _case_results_from_manifest(
            result,
            expected_count=expected_count,
            op=op,
        )
        batch_diagnostics = _native_batch_diagnostics(result)
        self.last_batch_diagnostics = batch_diagnostics
        # One-shot fallback: a helper without streamed case results writes
        # only the final manifest, so fire the remaining callbacks from it.
        for index in range(len(solved_fields), expected_count):
            validate_case_identity(case_results[index], index)
            solved = self._dense_solve_field_result(
                case_results[index],
                batch_diagnostics,
                expect_complex_k=expect_complex_k_per_case[index],
                expect_robin=expect_robin_per_case[index],
                expect_float64=expect_float64,
                expect_chief=expect_chief,
                expect_multi_source=expect_multi_source,
                expect_coupled_ib=expect_coupled_ib,
                expect_bm=expect_bm,
            )
            solved_fields.append(solved)
            if on_case_result(index, solved) is False:
                break
        return solved_fields

    @_session_operation
    def evaluate_standard_exterior(
        self,
        frequency_hz: float,
        k_real: float,
        pressure_p1: NDArray[Any],
        neumann_dp0: NDArray[Any],
        observation_points: NDArray[Any],
        *,
        batch_id: str = "batch",
        operation_id: str | None = None,
    ) -> Any:
        """Evaluate exterior pressure via the native helper reference path."""
        from .session import (
            FieldPayload,
            FieldResult,
            read_json_manifest,
            write_binary_array,
            write_json_manifest,
            _require_observation_points_3xn,
        )

        self._ensure_open()
        pressure = _require_complex_vector(
            "pressure_p1",
            pressure_p1,
            self.geometry_payload.p1_dof_count,
        )
        neumann = _require_complex_vector(
            "neumann_dp0",
            neumann_dp0,
            self.geometry_payload.dp0_dof_count,
        )
        points_3xn = _require_observation_points_3xn(observation_points)
        n_obs = int(points_3xn.shape[1])
        op_id = operation_id or _operation_id("native-field", frequency_hz)
        op_dir = self.info.work_dir / op_id
        inputs_dir = op_dir / "inputs"
        outputs_dir = op_dir / "outputs"

        pressure_desc = _write_complex_vector(
            pressure,
            inputs_dir / "pressure",
            real_name="pressure_re_f32.bin",
            imag_name="pressure_im_f32.bin",
            relative_to=self.info.work_dir,
        )
        neumann_desc = _write_complex_vector(
            neumann,
            inputs_dir / "neumann",
            real_name="neumann_re_f32.bin",
            imag_name="neumann_im_f32.bin",
            relative_to=self.info.work_dir,
        )
        obs_desc = write_binary_array(
            points_3xn,
            inputs_dir / "obs_points_3xn_f32.bin",
            dtype=np.float32,
            relative_to=self.info.work_dir,
        )
        output = _complex_output_descriptors(
            outputs_dir,
            key_prefix="pressure",
            file_prefix="obs_pressure",
            shape=(n_obs,),
            relative_to=self.info.work_dir,
        )
        payload = FieldPayload(
            session_id=self.info.session_id,
            batch_id=batch_id,
            frequency_hz=frequency_hz,
            k_real_f32=float(np.float32(k_real)),
            pressure_p1=pressure_desc,
            neumann_dp0=neumann_desc,
            observation_points=obs_desc,
            output=output,
        )
        payload_path = write_json_manifest(payload, op_dir / "field.json")
        result_path = op_dir / "field-result.json"
        self._run_native_helper(
            "evaluate_standard_exterior",
            payload_path=payload_path,
            result_path=result_path,
        )
        result = read_json_manifest(result_path)
        return FieldResult(
            session_id=str(result["session_id"]),
            batch_id=str(result["batch_id"]),
            frequency_hz=float(result["frequency_hz"]),
            pressure_real_f32=self.info.work_dir / result["pressure_real_f32"],
            pressure_imag_f32=self.info.work_dir / result["pressure_imag_f32"],
            shape=tuple(int(v) for v in result["shape"]),
        )

    @_session_operation
    def evaluate_standard_exterior_batch(
        self,
        frequency_hz: NDArray[Any],
        k_real: NDArray[Any],
        pressure_p1: NDArray[Any],
        neumann_dp0: NDArray[Any],
        observation_points: NDArray[Any],
        *,
        batch_id: str = "batch",
        operation_id: str = "field-batch",
    ) -> list[Any]:
        """Evaluate exterior pressure for multiple frequencies in one helper run."""
        from .session import (
            BatchFieldPayload,
            FieldResult,
            read_json_manifest,
            write_binary_array,
            write_json_manifest,
            _require_observation_points_3xn,
        )

        self._ensure_open()
        frequencies = np.asarray(frequency_hz, dtype=np.float64)
        k_values = np.asarray(k_real, dtype=np.float32)
        pressure_values = np.asarray(pressure_p1)
        neumann_values = np.asarray(neumann_dp0)
        if frequencies.ndim != 1 or frequencies.size == 0:
            raise ValueError("frequency_hz must be a non-empty 1D array")
        if k_values.shape != frequencies.shape:
            raise ValueError("k_real must have the same shape as frequency_hz")
        if pressure_values.shape != (
            frequencies.size,
            self.geometry_payload.p1_dof_count,
        ):
            raise ValueError(
                "pressure_p1 must have shape "
                f"{(frequencies.size, self.geometry_payload.p1_dof_count)}, "
                f"got {pressure_values.shape}"
            )
        if neumann_values.shape != (
            frequencies.size,
            self.geometry_payload.dp0_dof_count,
        ):
            raise ValueError(
                "neumann_dp0 must have shape "
                f"{(frequencies.size, self.geometry_payload.dp0_dof_count)}, "
                f"got {neumann_values.shape}"
            )
        if not np.issubdtype(pressure_values.dtype, np.complexfloating):
            raise ValueError("pressure_p1 must be complex")
        if not np.issubdtype(neumann_values.dtype, np.complexfloating):
            raise ValueError("neumann_dp0 must be complex")
        if not np.all(np.isfinite(pressure_values)) or not np.all(
            np.isfinite(neumann_values)
        ):
            raise ValueError("field inputs must contain only finite values")

        points_3xn = _require_observation_points_3xn(observation_points)
        n_obs = int(points_3xn.shape[1])
        op_dir = self.info.work_dir / operation_id
        inputs_dir = op_dir / "inputs"
        outputs_root = op_dir / "outputs"
        obs_desc = write_binary_array(
            points_3xn,
            inputs_dir / "obs_points_3xn_f32.bin",
            dtype=np.float32,
            relative_to=self.info.work_dir,
        )

        cases: list[dict[str, Any]] = []
        for idx, (freq, kval) in enumerate(zip(frequencies, k_values)):
            case_id = f"case-{idx:04d}-{float(freq):.6g}hz"
            case_input = inputs_dir / case_id
            case_output = outputs_root / case_id
            pressure_desc = _write_complex_vector(
                np.ascontiguousarray(pressure_values[idx], dtype=np.complex64),
                case_input / "pressure",
                real_name="pressure_re_f32.bin",
                imag_name="pressure_im_f32.bin",
                relative_to=self.info.work_dir,
            )
            neumann_desc = _write_complex_vector(
                np.ascontiguousarray(neumann_values[idx], dtype=np.complex64),
                case_input / "neumann",
                real_name="neumann_re_f32.bin",
                imag_name="neumann_im_f32.bin",
                relative_to=self.info.work_dir,
            )
            output = _descriptor_manifests(
                _complex_output_descriptors(
                    case_output,
                    key_prefix="pressure",
                    file_prefix="obs_pressure",
                    shape=(n_obs,),
                    relative_to=self.info.work_dir,
                )
            )
            cases.append(
                {
                    "case_id": case_id,
                    "frequency_hz": float(freq),
                    "k_real_f32": float(np.float32(kval)),
                    "pressure_p1": _descriptor_manifests(pressure_desc),
                    "neumann_dp0": _descriptor_manifests(neumann_desc),
                    "output": output,
                }
            )

        payload = BatchFieldPayload(
            session_id=self.info.session_id,
            batch_id=batch_id,
            observation_points=obs_desc,
            cases=tuple(cases),
        )
        payload_path = write_json_manifest(payload, op_dir / "field-batch.json")
        result_path = op_dir / "field-batch-result.json"
        self._run_native_helper(
            "evaluate_standard_exterior_batch",
            payload_path=payload_path,
            result_path=result_path,
        )
        result = read_json_manifest(result_path)
        case_results = _case_results_from_manifest(
            result,
            expected_count=int(frequencies.size),
            op="evaluate_standard_exterior_batch",
        )
        return [
            FieldResult(
                session_id=str(case_result["session_id"]),
                batch_id=str(case_result["batch_id"]),
                frequency_hz=float(case_result["frequency_hz"]),
                pressure_real_f32=self.info.work_dir
                / case_result["pressure_real_f32"],
                pressure_imag_f32=self.info.work_dir
                / case_result["pressure_imag_f32"],
                shape=tuple(int(v) for v in case_result["shape"]),
            )
            for case_result in case_results
        ]

    @property
    def helper_pid(self) -> int | None:
        """PID of this session's helper, or None before launch/after release."""
        with self._process_lock:
            return self._helper_process.pid if self._helper_process is not None else None

    def _stop_helper(self, *, graceful: bool = False) -> None:
        with self._process_lock:
            process, self._helper_process = self._helper_process, None
            owner, self._helper_owner = self._helper_owner, None
            self._helper_launch_key = None
            try:
                try:
                    if graceful and process is not None:
                        _stop_native_process(process, graceful=True)
                finally:
                    if owner is not None:
                        owner.__exit__(None, None, None)
            finally:
                self._helper_stdout = self._helper_stderr = None

    def cancel(self) -> None:
        """Cancel the active request and release its entire owned process tree.

        May be called from another thread. The next operation starts a fresh
        helper; a cancelled request is never retried or allowed to publish late.
        """
        with self._process_lock:
            self._cancel_requested.set()
            self._stop_helper()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.cancel()
        with self._operation_lock:
            if self._owns_work_dir and self.info.work_dir.exists():
                shutil.rmtree(self.info.work_dir)

    cleanup = close

    def __enter__(self) -> "MetalNativeStandardSession":
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        # Explicit close/context managers are preferred; do not strand an idle
        # helper when the owning replay context is evicted or garbage-collected.
        if hasattr(self, "_process_lock"):
            self.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("MetalNativeStandardSession is closed")

    def _run_native_helper(self, op: str, *, payload_path: Path, result_path: Path) -> None:
        self._execute_native_operation(op, payload_path=payload_path, result_path=result_path)

    def _run_native_helper_streaming(
        self, op: str, *, payload_path: Path, result_path: Path, poll: Any,
    ) -> bool:
        return self._execute_native_operation(
            op, payload_path=payload_path, result_path=result_path, poll=poll,
        )

    @_session_operation
    def _execute_native_operation(
        self, op: str, *, payload_path: Path, result_path: Path, poll: Any = None,
    ) -> bool:
        status = self.info.runtime_status
        if not status.available:
            raise RuntimeError(
                "Swift/Metal native helper is unavailable for execution: "
                + "; ".join(status.unavailable_reasons)
            )
        config = self._runtime_config or MetalNativeRuntimeConfig()
        persistent = config.persistent_helper and os.environ.get("HORNLAB_METAL_BEM_PERSISTENT_HELPER", "1") != "0"
        if self._active_request:
            raise RuntimeError("Native session already has an active request; use another session inside callbacks.")
        self._active_request = True
        timeout_s = config.operation_timeout_s
        deadline = time.monotonic() + timeout_s if timeout_s is not None else None
        request_id = uuid4().hex
        response_path = self.info.work_dir / f".helper-response-{request_id}.json"
        incomplete_response_since = None
        try:
            result_path.unlink(missing_ok=True)
            self.helper_diagnostics = {}
            with self._process_lock:
                self._ensure_open()
                if self._cancel_requested.is_set():
                    raise RuntimeError("Native helper request cancelled; retry to start a fresh helper.")
                env = {**os.environ, **(self._extra_env or {})}
                helper_path = status.helper_executable_path
                helper_stat = helper_path.stat() if helper_path is not None else None
                shader_path = env.get("HORNLAB_METAL_BEM_METALLIB")
                shader_stat = Path(shader_path).stat() if shader_path and Path(shader_path).is_file() else None
                def identity(stat):
                    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns) if stat else None

                launch_key = (env, identity(helper_stat), identity(shader_stat), persistent)
                if self._helper_process is not None and self._helper_process.poll() is not None:
                    self._stop_helper()
                if self._helper_process is not None and self._helper_launch_key != launch_key:
                    self._stop_helper()
                if self._helper_process is not None:
                    # Reset only idle-worker diagnostics; never erase an error
                    # a newly launched helper emitted before Popen returned.
                    for stream in (self._helper_stdout, self._helper_stderr):
                        stream.seek(0)
                        stream.truncate()
                if self._helper_process is None:
                    args = (
                        ["--serve", str(self.info.manifest_path)] if persistent else
                        [op, str(self.info.manifest_path), *(
                            [] if op == "validate_session" else [str(payload_path)]
                        ), str(result_path)]
                    )
                    # Retain the same owner used by one-shot commands. The
                    # stack also closes diagnostics if launch or cleanup fails.
                    with ExitStack() as owner:
                        self._helper_stdout = owner.enter_context(tempfile.TemporaryFile(mode="w+b"))
                        self._helper_stderr = owner.enter_context(tempfile.TemporaryFile(mode="w+b"))
                        self._helper_process = owner.enter_context(_native_helper_process(
                            _native_helper_command(status, *args), cwd=status.backend_dir,
                            stdin=subprocess.PIPE if persistent else subprocess.DEVNULL,
                            stdout=self._helper_stdout, stderr=self._helper_stderr, env=env,
                        ))
                        self._helper_owner = owner.pop_all()
                    self._helper_launch_key = launch_key
                process = self._helper_process
                if persistent:
                    request = {
                        "id": request_id, "op": op, "payload_path": str(payload_path),
                        "result_path": str(result_path), "response_path": str(response_path),
                    }
                    process.stdin.write((json.dumps(request) + "\n").encode("utf-8"))
                    process.stdin.flush()
            while True:
                if self._cancel_requested.is_set():
                    raise RuntimeError("Native helper request cancelled; retry to start a fresh helper.")
                if poll is not None and poll():
                    self._stop_helper(graceful=True)
                    return False
                if self._cancel_requested.is_set():
                    raise RuntimeError("Native helper request cancelled; retry to start a fresh helper.")
                if persistent and response_path.is_file():
                    # Foundation's atomic write may briefly expose an empty
                    # destination before rename. Never consume a partial ack.
                    try:
                        response = json.loads(response_path.read_text(encoding="utf-8"))
                    except json.JSONDecodeError:
                        incomplete_response_since = incomplete_response_since or time.monotonic()
                        if time.monotonic() - incomplete_response_since > 1.0:
                            raise RuntimeError("Invalid native helper response; rebuild the helper and retry.")
                    else:
                        if not isinstance(response, dict) or response.get("id") != request_id:
                            raise RuntimeError("Native helper response ID mismatch; retry with a fresh session.")
                        if response.get("error") is not None:
                            raise RuntimeError(f"Native helper failed during {op}: {response['error']}")
                        self.helper_diagnostics = {
                            key: response[key] for key in ("geometry_loads", "context_builds") if key in response
                        }
                        break
                if process.poll() is not None:
                    if process.returncode != 0 or persistent:
                        with self._process_lock:
                            if self._cancel_requested.is_set():
                                raise RuntimeError("Native helper request cancelled; retry to start a fresh helper.")
                            self._helper_stderr.seek(0)
                            message = self._helper_stderr.read().decode("utf-8", errors="replace").strip()
                        raise RuntimeError(
                            f"Native helper exited with {process.returncode} during {op}: {message}. "
                            "Check the helper installation and retry to start a fresh helper. "
                            "For an older binary select MetalNativeRuntimeConfig(persistent_helper=False)."
                        )
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    raise RuntimeError(
                        f"Swift/Metal native helper timed out after {timeout_s}s during {op}; "
                        "retry with a longer operation_timeout_s or a smaller batch."
                    )
                time.sleep(0.005)
            if not result_path.is_file():
                raise RuntimeError(
                    f"Native helper did not write {result_path.name}; rebuild the helper and retry."
                )
            if poll is not None and poll():
                self._stop_helper(graceful=True)
                return False
            if self._cancel_requested.is_set():
                raise RuntimeError("Native helper request cancelled; retry to start a fresh helper.")
            return True
        except OSError as exc:
            self._stop_helper()
            raise RuntimeError(
                f"Failed to communicate with the native helper: {exc}; rebuild the helper and retry."
            ) from exc
        except BaseException:
            self._stop_helper()
            raise
        finally:
            self._active_request = False
            response_path.unlink(missing_ok=True)
            if not persistent:
                self._stop_helper()


def _find_swift(
    config: MetalNativeRuntimeConfig,
) -> tuple[str | None, str | None]:
    if config.swift_executable:
        return config.swift_executable, "explicit"

    env_path = os.environ.get(config.swift_env_var)
    if env_path:
        return env_path, config.swift_env_var

    path_swift = shutil.which("swift")
    if path_swift:
        return path_swift, "PATH"

    return None, None


def _find_helper_executable(
    config: MetalNativeRuntimeConfig,
    native_package_dir: Path,
) -> tuple[Path | None, str | None]:
    if config.helper_executable:
        helper = Path(config.helper_executable)
        if not helper.is_file():
            raise ValueError(
                f"helper_executable {helper} does not exist or is not a file"
            )
        return helper, "explicit"

    env_path = os.environ.get(config.helper_env_var)
    if env_path:
        helper = Path(env_path)
        if helper.is_file():
            return helper, config.helper_env_var
        logger.warning(
            "%s points at %s, which does not exist; falling back to "
            "compiled-package discovery",
            config.helper_env_var,
            helper,
        )

    candidates = (
        native_package_dir / ".build" / "release" / config.native_binary_name,
        native_package_dir / ".build" / "debug" / config.native_binary_name,
    )
    sources_dir = native_package_dir / "Sources" / config.native_binary_name
    swift_inputs = [
        *sorted(sources_dir.glob("*.swift")),
        native_package_dir / "Package.swift",
    ]
    for candidate in candidates:
        if candidate.is_file():
            # Wheel installers extract files sequentially, so a packaged
            # helper can appear fractionally older than its source even
            # though both came from the same build. Reserve the warning
            # for a meaningful timestamp gap.
            newer = [
                path
                for path in swift_inputs
                if path.is_file()
                and candidate.stat().st_mtime + 2.0 < path.stat().st_mtime
            ]
            if newer:
                logger.warning(
                    "Native helper binary %s is older than %s; numeric changes "
                    "in the source are not active until `swift build -c release`",
                    candidate,
                    ", ".join(path.name for path in newer),
                )
            return candidate, "swift-package"

    return None, None


def _native_package_sources_present(package_dir: Path, binary_name: str) -> bool:
    return (package_dir / "Package.swift").is_file() and any(
        (package_dir / "Sources" / binary_name).rglob("*.swift")
    )


def _prepare_native_helper(
    status: MetalNativeRuntimeStatus,
    config: MetalNativeRuntimeConfig,
) -> MetalNativeRuntimeStatus:
    """Build source-only installs under our process owner, then select the binary."""
    if status.helper_executable_path is not None:
        return status
    helper, source = _find_helper_executable(config, status.native_package_dir)
    if helper is None:
        if not status.is_apple_silicon or status.swift_path is None or not _native_package_sources_present(
            status.native_package_dir, config.native_binary_name,
        ):
            raise RuntimeError(_NATIVE_HELPER_BUILD_REQUIRED)
        # The old `swift run` source fallback used SwiftPM's default debug
        # configuration. Prepare that same product, with no solver invocation
        # hidden behind SwiftPM or the Foundation script launcher.
        command = [
            status.swift_path, "build", "--package-path", str(status.native_package_dir),
            "-c", "debug", "--product", config.native_binary_name, "--jobs", "1",
            "--disable-automatic-resolution",
        ]
        try:
            result = _run_native_command(
                command, cwd=status.backend_dir, timeout=config.operation_timeout_s,
            )
            if result.returncode != 0:
                detail = (result.stderr or result.stdout).strip()
                raise RuntimeError(detail or f"Swift build exited with {result.returncode}")
            helper, source = _find_helper_executable(config, status.native_package_dir)
            if helper is None:
                raise RuntimeError("Swift build completed without writing the native helper executable")
        except (OSError, subprocess.TimeoutExpired, RuntimeError) as exc:
            raise RuntimeError(f"Failed to prepare the native helper: {exc}. {_NATIVE_HELPER_BUILD_REQUIRED}") from exc
    return replace(status, helper_executable_path=helper, helper_source=source)


def _native_helper_command(
    status: MetalNativeRuntimeStatus,
    *args: str,
) -> list[str]:
    if status.helper_executable_path is None:
        raise RuntimeError(_NATIVE_HELPER_BUILD_REQUIRED)
    return [str(status.helper_executable_path), *args]


def _run_native_smoke_test(
    status: MetalNativeRuntimeStatus,
    *,
    timeout_s: float,
) -> tuple[bool, str | None]:
    try:
        result = _run_native_command(
            _native_helper_command(status, "--smoke"),
            cwd=status.native_entrypoint.parent,
            timeout=timeout_s,
        )
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)

    if result.returncode == 0:
        return True, None

    stderr = result.stderr.strip()
    stdout = result.stdout.strip()
    message = stderr or stdout or f"Swift helper exited with {result.returncode}"
    return False, message.splitlines()[-1]


def _operation_id(prefix: str, frequency_hz: float) -> str:
    freq = f"{float(frequency_hz):.6f}".replace(".", "p").replace("-", "m")
    return f"{prefix}-{freq}-{uuid4().hex[:8]}"


def _require_complex_vector(
    name: str,
    value: NDArray[Any],
    expected_len: int,
) -> NDArray[np.complex64]:
    array = np.asarray(value)
    if array.shape != (expected_len,):
        raise ValueError(
            f"{name} must have shape {(expected_len,)}, got {array.shape}"
        )
    if not np.issubdtype(array.dtype, np.complexfloating):
        raise ValueError(f"{name} must be a complex vector")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return np.ascontiguousarray(array, dtype=np.complex64)


def _complex_output_descriptors(
    directory: Path,
    *,
    key_prefix: str,
    file_prefix: str,
    shape: tuple[int, ...],
    relative_to: Path,
) -> dict[str, Any]:
    """Describe the split float32 files for one complex native output."""
    from .session import BinaryArrayDescriptor

    return {
        f"{key_prefix}_{component}_f32": BinaryArrayDescriptor(
            path=(directory / f"{file_prefix}_{suffix}_f32.bin")
            .relative_to(relative_to)
            .as_posix(),
            shape=shape,
            dtype="float32",
        )
        for component, suffix in (("real", "re"), ("imag", "im"))
    }


def _descriptor_manifests(descriptors: dict[str, Any]) -> dict[str, Any]:
    return {
        key: descriptor.to_manifest()
        for key, descriptor in descriptors.items()
    }


def _solve_field_output_manifests(
    directory: Path,
    *,
    surface_shape: tuple[int, ...],
    field_shape: tuple[int, ...],
    write_field: bool,
    write_surface: bool,
    relative_to: Path,
) -> dict[str, Any]:
    outputs: dict[str, Any] = {}
    if write_field:
        outputs.update(
            _descriptor_manifests(
                _complex_output_descriptors(
                    directory,
                    key_prefix="observation_pressure",
                    file_prefix="obs_pressure",
                    shape=field_shape,
                    relative_to=relative_to,
                )
            )
        )
    if write_surface:
        outputs.update(
            _descriptor_manifests(
                _complex_output_descriptors(
                    directory,
                    key_prefix="pressure",
                    file_prefix="pressure",
                    shape=surface_shape,
                    relative_to=relative_to,
                )
            )
        )
    return outputs


def _write_complex_vector(
    vector: NDArray[np.complex64],
    directory: Path,
    *,
    real_name: str = "neumann_re_f32.bin",
    imag_name: str = "neumann_im_f32.bin",
    relative_to: Path,
) -> dict[str, Any]:
    from .session import write_binary_array

    return {
        "real_f32": write_binary_array(
            np.ascontiguousarray(np.real(vector), dtype=np.float32),
            directory / real_name,
            dtype=np.float32,
            relative_to=relative_to,
        ),
        "imag_f32": write_binary_array(
            np.ascontiguousarray(np.imag(vector), dtype=np.float32),
            directory / imag_name,
            dtype=np.float32,
            relative_to=relative_to,
        ),
    }


def _case_results_from_manifest(
    result: dict[str, Any],
    *,
    expected_count: int,
    op: str,
) -> list[Any]:
    cases = result.get("cases")
    if not isinstance(cases, list):
        raise RuntimeError(f"Swift/Metal native helper {op} result missing cases")
    if len(cases) != expected_count:
        raise RuntimeError(
            f"Swift/Metal native helper {op} returned {len(cases)} case(s), "
            f"expected {expected_count}"
        )
    return cases


def _native_batch_diagnostics(result: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "implementation",
        "session_id",
        "batch_id",
        "symmetry_plane",
        "case_count",
        "assembly_seconds",
        "regular_assembly_seconds",
        "dense_solve_seconds",
        "field_seconds",
        "resident_context_seconds",
        "resident_context_device_seconds",
        "resident_context_library_seconds",
        "resident_context_pipeline_seconds",
        "resident_context_metal_library_source",
        "resident_context_metal_library_path",
        "resident_context_metal_library_cache_hit",
        "resident_context_pipeline_cache_hit",
        "resident_duffy_reduction_plan_seconds",
        "wall_seconds",
        "resident_reuse",
    )
    return {key: result[key] for key in keys if key in result}


def _native_case_diagnostics(
    case_result: dict[str, Any],
    *,
    batch_diagnostics: dict[str, Any],
) -> dict[str, Any]:
    keys = (
        "case_id",
        "implementation",
        "assembly_implementation",
        "solve_implementation",
        "field_implementation",
        "assembly_mode",
        "field_mode",
        "regular_assembly_seconds",
        "lapack_info",
        "dense_solve_rcond",
        "dense_solve_condition_1norm",
        "dense_solve_refine_iterations",
        "dense_solve_refine_residual_rel",
        "dense_solve_dtype",
        "chief_points",
        "chief_points_count",
        "chief_residual_rel",
        "chief_solver",
        "assembly_k_imag_f32",
        "field_k_real_f32",
        "complex_k",
        "robin_boundary",
        "field_uses_total_neumann",
        "coupled_ib",
        "aperture_tag",
        "aperture_triangles",
        "aperture_p1_dofs",
        "aperture_velocity_basis",
        "aperture_velocity_dofs",
        "ib_field",
        "ib_aperture_transform_seconds",
        "ib_aperture_slp_duffy",
        "ib_aperture_dof_count",
        "ib_aperture_rcond",
        "ib_aperture_assembly_implementation",
        "ib_coupled_solve",
        "ib_aperture_metal_dispatch",
        "symmetry_plane",
        "pressure_shape",
        "field_shape",
        "field_row_index",
        "field_batch_shape",
        "field_output_layout",
        "duffy_corrections",
        "near_quadrature",
        "near_quadrature_level",
        "near_quadrature_kh",
        "metal_dispatch",
        "field_metal_dispatch",
    )
    diagnostics = {key: case_result[key] for key in keys if key in case_result}
    if batch_diagnostics:
        diagnostics["batch"] = dict(batch_diagnostics)
    return diagnostics


def _warn_if_zero_image_duffy_pairs(result: dict[str, Any]) -> None:
    """Warn when symmetry is active but native image Duffy pairing found none."""
    symmetry_plane = result.get("symmetry_plane")
    duffy = result.get("duffy_corrections")
    if (
        symmetry_plane is not None
        and isinstance(duffy, dict)
        and duffy.get("image_adjacent_pairs") == 0
    ):
        warnings.warn(
            "Native Duffy corrections reported zero image-adjacent pairs for "
            f"symmetry_plane={symmetry_plane!r}; this is expected only if no "
            "geometry touches the symmetry plane.",
            RuntimeWarning,
            stacklevel=3,
        )


def _complex_from_manifest(value: Any) -> complex | None:
    if value is None:
        return None
    if (
        isinstance(value, list)
        and len(value) == 2
        and all(isinstance(part, (int, float)) for part in value)
    ):
        return complex(float(value[0]), float(value[1]))
    raise ValueError(f"complex manifest value must be [real, imag], got {value!r}")


def _complex_map_from_manifest(value: Any) -> dict[int, complex] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("complex map manifest value must be an object")
    result: dict[int, complex] = {}
    for key, raw in value.items():
        if raw is None:
            raise ValueError(f"complex map manifest entry {key!r} must not be null")
        result[int(key)] = _complex_from_manifest(raw)
    return result
