"""Infrastructure resilience guards for AURA-BEV on Apple Silicon M1.

Provides:
- SSD free-space enforcement (>= 30.0 GiB Unified Memory Swap cushion)
- Atomic file replacement (*.tmp in target directory -> fsync -> os.replace)
- Deterministic random seed locking (seed: 42 across Python, NumPy, and PyTorch/MPS)
- SHA-256 artifact integrity hashing and stale-calibration verification
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from src.contracts import DEFAULT_SEED, MIN_FREE_DISK_GB
from src.exceptions import (
    InsufficientDiskSpaceError,
    SchemaValidationError,
    StaleCalibrationError,
)

_BYTES_PER_GIB: Final[float] = float(1024**3)
_HASH_CHUNK_BYTES: Final[int] = 65536
_SHA256_HEX_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-fA-F]{64}$")
_MAX_UINT32_SEED: Final[int] = 2**32 - 1


def resolve_existing_ancestor(target_path: Path | str) -> Path:
    """Resolve the nearest existing filesystem ancestor for disk-usage inspection."""
    candidate = Path(target_path).expanduser().resolve()
    while not candidate.exists():
        parent = candidate.parent
        if parent == candidate:
            break
        candidate = parent
    return candidate


def check_free_disk_space(
    target_path: Path | str = ".",
    *,
    min_free_gb: float = MIN_FREE_DISK_GB,
) -> float:
    """Verify at least ``min_free_gb`` GiB of SSD space is free (System Invariant #7).

    Returns the available free space in GiB if the check passes, otherwise raises
    :class:`InsufficientDiskSpaceError`.
    """
    if isinstance(min_free_gb, bool) or not isinstance(min_free_gb, (int, float)):
        raise SchemaValidationError("'min_free_gb' must be a positive number.")
    threshold_gb = float(min_free_gb)
    if not math.isfinite(threshold_gb) or threshold_gb <= 0.0:
        raise SchemaValidationError(f"'min_free_gb' must be finite and > 0, got {min_free_gb}.")

    anchor = resolve_existing_ancestor(target_path)
    usage = shutil.disk_usage(anchor)
    free_gb = usage.free / _BYTES_PER_GIB
    if free_gb < threshold_gb:
        raise InsufficientDiskSpaceError(
            f"Insufficient free SSD space at '{anchor}': {free_gb:.2f} GiB available, "
            f"minimum required is {threshold_gb:.2f} GiB for macOS Unified Memory Swap."
        )
    return free_gb


@contextmanager
def atomic_temp_path(
    target_path: Path | str,
    *,
    check_disk: bool = False,
    min_free_gb: float = MIN_FREE_DISK_GB,
) -> Iterator[Path]:
    """Yield a sibling ``*.tmp`` path and atomically replace ``target_path`` on clean exit.

    If any exception occurs inside the ``with`` block, the temporary file is unlinked
    and ``target_path`` remains untouched.
    """
    target = Path(target_path)
    if target.exists() and target.is_dir():
        raise IsADirectoryError(f"Cannot atomically replace directory '{target}'.")

    if check_disk:
        check_free_disk_space(target, min_free_gb=min_free_gb)

    target.parent.mkdir(parents=True, exist_ok=True)
    fd, raw_tmp = tempfile.mkstemp(
        dir=target.parent,
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    os.close(fd)
    tmp_path = Path(raw_tmp)

    try:
        yield tmp_path
        if not tmp_path.exists():
            raise FileNotFoundError(
                f"Temporary artifact '{tmp_path}' was removed before atomic replacement."
            )
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_bytes(
    target_path: Path | str,
    data: bytes,
    *,
    check_disk: bool = False,
    min_free_gb: float = MIN_FREE_DISK_GB,
) -> Path:
    """Atomically write raw bytes to ``target_path`` with ``fsync`` durability."""
    if not isinstance(data, bytes):
        raise SchemaValidationError(f"'data' must be bytes, got {type(data)}.")
    target = Path(target_path)
    with (
        atomic_temp_path(target, check_disk=check_disk, min_free_gb=min_free_gb) as tmp_path,
        tmp_path.open("wb") as handle,
    ):
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    return target


def atomic_write_text(
    target_path: Path | str,
    content: str,
    *,
    encoding: str = "utf-8",
    check_disk: bool = False,
    min_free_gb: float = MIN_FREE_DISK_GB,
) -> Path:
    """Atomically write UTF-8 text to ``target_path``."""
    if not isinstance(content, str):
        raise SchemaValidationError(f"'content' must be str, got {type(content)}.")
    return atomic_write_bytes(
        target_path,
        content.encode(encoding),
        check_disk=check_disk,
        min_free_gb=min_free_gb,
    )


def atomic_write_json(
    target_path: Path | str,
    payload: Mapping[str, Any],
    *,
    indent: int = 2,
    check_disk: bool = False,
    min_free_gb: float = MIN_FREE_DISK_GB,
) -> Path:
    """Atomically serialize a strict JSON mapping (rejecting NaN/Infinity) to ``target_path``."""
    if not isinstance(payload, Mapping):
        raise SchemaValidationError(f"'payload' must be a Mapping, got {type(payload)}.")
    try:
        serialized = json.dumps(dict(payload), indent=indent, sort_keys=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise SchemaValidationError(f"Invalid JSON payload for '{target_path}': {exc}") from exc
    return atomic_write_text(
        target_path,
        serialized + "\n",
        check_disk=check_disk,
        min_free_gb=min_free_gb,
    )


def atomic_write_npy(
    target_path: Path | str,
    array: npt.NDArray[Any],
    *,
    check_disk: bool = False,
    min_free_gb: float = MIN_FREE_DISK_GB,
) -> Path:
    """Atomically write a NumPy array to ``target_path`` without ``.tmp.npy`` suffix mangling."""
    if not isinstance(array, np.ndarray):
        raise SchemaValidationError(f"'array' must be a numpy.ndarray, got {type(array)}.")
    target = Path(target_path)
    with (
        atomic_temp_path(target, check_disk=check_disk, min_free_gb=min_free_gb) as tmp_path,
        tmp_path.open("wb") as handle,
    ):
        np.save(handle, array, allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())
    return target


def lock_random_seed(
    seed: int = DEFAULT_SEED,
    *,
    lock_torch: bool = True,
) -> np.random.Generator:
    """Lock deterministic PRNG state across Python, NumPy, and PyTorch (CPU + MPS)."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise SchemaValidationError(f"'seed' must be an integer, got {seed!r}.")
    if not (0 <= seed <= _MAX_UINT32_SEED):
        raise SchemaValidationError(
            f"'seed' must be in [0, {_MAX_UINT32_SEED}], got {seed}."
        )

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    if lock_torch:
        try:
            import torch
        except ImportError:
            pass
        else:
            torch.manual_seed(seed)
            if hasattr(torch, "mps") and torch.backends.mps.is_available():
                torch.mps.manual_seed(seed)

    return np.random.default_rng(seed)


def compute_file_sha256(file_path: Path | str) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file on disk."""
    path = Path(file_path)
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_artifact_sha256(
    file_path: Path | str,
    expected_sha256: str,
    *,
    artifact_label: str | None = None,
) -> str:
    """Verify on-disk artifact hash matches ``expected_sha256`` (System Invariant #6).

    Raises :class:`StaleCalibrationError` if the file is missing or its digest differs.
    """
    if not isinstance(expected_sha256, str) or not _SHA256_HEX_RE.match(expected_sha256):
        raise SchemaValidationError(
            f"'expected_sha256' must be a 64-character hex string, got {expected_sha256!r}."
        )

    path = Path(file_path)
    label = artifact_label or path.name
    if not path.is_file():
        raise StaleCalibrationError(
            f"Required calibration artifact '{label}' not found at '{path}'. "
            "Re-run calibration before inference."
        )

    actual = compute_file_sha256(path)
    if actual != expected_sha256.lower():
        raise StaleCalibrationError(
            f"SHA-256 mismatch for '{label}' at '{path}': "
            f"expected {expected_sha256.lower()}, got {actual}. "
            "System Invariant #6 requires re-running scripts/04_calibrate_cp.py."
        )
    return actual


def resolve_git_short_commit(cwd: Path | str | None = None) -> str:
    """Return ``git rev-parse --short HEAD`` or ``'unknown'`` outside a Git checkout."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    commit = completed.stdout.strip()
    if completed.returncode == 0 and commit:
        return commit
    return "unknown"


__all__ = [
    "atomic_temp_path",
    "atomic_write_bytes",
    "atomic_write_json",
    "atomic_write_npy",
    "atomic_write_text",
    "check_free_disk_space",
    "compute_file_sha256",
    "lock_random_seed",
    "resolve_existing_ancestor",
    "resolve_git_short_commit",
    "verify_artifact_sha256",
]
