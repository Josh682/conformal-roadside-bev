"""Selective anti-bloat TruckV2X extractor for RSU ``roadside/`` sensors only.

Enforces System Invariant #7:
- Extracts ONLY ``roadside/{frame_id}_camera0.jpg`` and ``roadside/{frame_id}.yaml``.
- Strictly skips ``*.pcd`` point clouds, non-camera0 views, and moving agents
  (``cav/``, ``tractor/``, ``trailer/``).
- Guards SSD free space (>= 30.0 GiB) before extraction and supports deleting
  temporary local ``.zip`` archives or streaming via HTTP byte-range requests.
"""

from __future__ import annotations

import io
import os
import posixpath
import re
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

from src.contracts import MIN_FREE_DISK_GB
from src.exceptions import SchemaValidationError
from src.infra import atomic_write_bytes, check_free_disk_space

FORBIDDEN_TRUCKV2X_AGENTS: Final[frozenset[str]] = frozenset({"cav", "tractor", "trailer"})
OFFICIAL_TRUCKV2X_SPLITS: Final[frozenset[str]] = frozenset({"train", "val", "test"})

_CAMERA0_JPG_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9]+_camera0\.jpg$")
_FRAME_YAML_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9]+\.yaml$")
_CONTENT_RANGE_TOTAL_RE: Final[re.Pattern[str]] = re.compile(r"bytes\s+\d+-\d+/(\d+|\*)")
_DEFAULT_RANGE_PREFETCH_BYTES: Final[int] = 65536


@dataclass(frozen=True, slots=True)
class TruckV2XMemberSpec:
    """Parsed metadata for an allowed ``roadside/`` member inside a TruckV2X archive."""

    archive_member: str
    split_name: str | None
    scenario_id: str
    filename: str
    rel_output_path: Path


@dataclass(frozen=True, slots=True)
class ExtractionSummary:
    """Audit summary returned after selective TruckV2X archive extraction."""

    extracted_files: int
    skipped_files: int
    total_bytes_written: int
    scenarios: tuple[str, ...]
    output_root: Path
    deleted_zip: bool


def is_allowed_roadside_filename(filename: str) -> bool:
    """Return True iff ``filename`` is a valid ``{frame_id}_camera0.jpg`` or ``{frame_id}.yaml``."""
    return bool(_CAMERA0_JPG_RE.match(filename) or _FRAME_YAML_RE.match(filename))


def parse_truckv2x_member_path(
    member_name: str,
    *,
    default_split: str | None = None,
    default_scenario_id: str | None = None,
    scenarios: Collection[str] | None = None,
    scenario_prefixes: Sequence[str] | None = None,
) -> TruckV2XMemberSpec | None:
    """Validate and filter a zip archive member path against TruckV2X roadside rules.

    Supports both full split/scenario archives (``[split/]<scenario_id>/roadside/<file>``)
    and per-scenario archives (``roadside/<file>`` when ``default_scenario_id`` is given).
    Returns ``None`` for directories, forbidden files (``.pcd``, ``cav/``,
    ``tractor/``, ``trailer/``, non-``camera0`` images), or out-of-filter scenarios.
    Raises :class:`SchemaValidationError` if a zip-slip path traversal or unsafe
    absolute path is encountered.
    """
    if default_split is not None and default_split not in OFFICIAL_TRUCKV2X_SPLITS:
        raise SchemaValidationError(
            f"'default_split' must be one of {sorted(OFFICIAL_TRUCKV2X_SPLITS)}, "
            f"got {default_split!r}."
        )
    if not isinstance(member_name, str) or not member_name.strip():
        return None
    if "\\" in member_name:
        raise SchemaValidationError(
            f"Unsafe backslash in archive member path: {member_name!r}."
        )
    if member_name.endswith("/"):
        return None
    if member_name.startswith("/"):
        raise SchemaValidationError(
            f"Unsafe absolute path in archive member: {member_name!r}."
        )

    cleaned = member_name
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]

    raw_parts = [part for part in cleaned.split("/") if part and part != "."]
    if not raw_parts:
        return None
    if any(part == ".." for part in raw_parts):
        raise SchemaValidationError(
            f"Unsafe path traversal ('..') in archive member: {member_name!r}."
        )

    normalized = posixpath.normpath("/".join(raw_parts))
    parts = normalized.split("/")
    lower_parts = [part.lower() for part in parts]

    # Hard anti-bloat exclusions (System Invariant #7)
    if any(agent in lower_parts for agent in FORBIDDEN_TRUCKV2X_AGENTS):
        return None
    if lower_parts[-1].endswith(".pcd"):
        return None

    # Expected tail: [..., <split>/]<scenario_id>/roadside/<filename>
    # or per-scenario archive: roadside/<filename> (with default_scenario_id)
    if len(parts) < 2 or parts[-2] != "roadside":
        return None

    filename = parts[-1]
    if not is_allowed_roadside_filename(filename):
        return None

    split_name: str | None = None
    if len(parts) == 2:
        if not default_scenario_id or not default_scenario_id.strip():
            return None
        scenario_id = default_scenario_id.strip()
        if default_split is not None:
            split_name = default_split
    else:
        scenario_id = parts[-3]
        if len(parts) >= 4 and parts[-4].lower() in OFFICIAL_TRUCKV2X_SPLITS:
            split_name = parts[-4].lower()
        elif default_split is not None:
            split_name = default_split

    if not scenario_id or scenario_id.lower() in (
        OFFICIAL_TRUCKV2X_SPLITS | FORBIDDEN_TRUCKV2X_AGENTS | {"roadside"}
    ):
        return None

    if scenarios is not None and scenario_id not in scenarios:
        return None
    if scenario_prefixes is not None and not any(
        scenario_id.startswith(prefix) for prefix in scenario_prefixes
    ):
        return None

    rel_out = (
        Path(split_name) / scenario_id / "roadside" / filename
        if split_name is not None
        else Path(scenario_id) / "roadside" / filename
    )
    return TruckV2XMemberSpec(
        archive_member=member_name,
        split_name=split_name,
        scenario_id=scenario_id,
        filename=filename,
        rel_output_path=rel_out,
    )


def find_forbidden_truckv2x_files(root_dir: Path | str) -> list[Path]:
    """Scan ``root_dir`` and return any files violating TruckV2X anti-bloat rules."""
    root = Path(root_dir)
    if not root.exists():
        return []
    violations: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = [part.lower() for part in path.relative_to(root).parts]
        name_lower = path.name.lower()
        if name_lower.endswith(".pcd") or any(
            agent in rel_parts for agent in FORBIDDEN_TRUCKV2X_AGENTS
        ):
            violations.append(path)
            continue
        if (
            len(rel_parts) >= 2
            and rel_parts[-2] == "roadside"
            and not is_allowed_roadside_filename(path.name)
        ):
            violations.append(path)
    return violations


def _resolve_safe_output_path(output_root: Path, rel_path: Path) -> Path:
    root_resolved = output_root.resolve()
    target = (output_root / rel_path).resolve()
    if not target.is_relative_to(root_resolved):
        raise SchemaValidationError(
            f"Resolved extraction path '{target}' escapes output root '{root_resolved}'."
        )
    return target


def extract_roadside_from_zip_file(
    archive: zipfile.ZipFile,
    output_root: Path | str,
    *,
    default_split: str | None = None,
    default_scenario_id: str | None = None,
    scenarios: Collection[str] | None = None,
    scenario_prefixes: Sequence[str] | None = None,
    overwrite: bool = True,
    check_disk: bool = True,
    min_free_gb: float = MIN_FREE_DISK_GB,
    max_extract_bytes: int | None = None,
) -> ExtractionSummary:
    """Extract only allowed ``roadside/`` files from an open ``zipfile.ZipFile``."""
    out_dir = Path(output_root)
    if check_disk:
        check_free_disk_space(out_dir, min_free_gb=min_free_gb)
    if max_extract_bytes is not None and max_extract_bytes <= 0:
        raise SchemaValidationError("'max_extract_bytes' must be > 0 when provided.")

    extracted = 0
    skipped = 0
    bytes_written = 0
    seen_scenarios: set[str] = set()

    for info in archive.infolist():
        if info.is_dir():
            continue
        spec = parse_truckv2x_member_path(
            info.filename,
            default_split=default_split,
            default_scenario_id=default_scenario_id,
            scenarios=scenarios,
            scenario_prefixes=scenario_prefixes,
        )
        if spec is None:
            skipped += 1
            continue

        if (
            max_extract_bytes is not None
            and bytes_written + int(info.file_size) > max_extract_bytes
        ):
            raise SchemaValidationError(
                f"Selective extraction would exceed max_extract_bytes={max_extract_bytes}."
            )

        target_path = _resolve_safe_output_path(out_dir, spec.rel_output_path)
        seen_scenarios.add(spec.scenario_id)

        if target_path.exists() and not overwrite:
            skipped += 1
            continue

        payload = archive.read(info)
        atomic_write_bytes(target_path, payload, check_disk=False)
        extracted += 1
        bytes_written += len(payload)

    return ExtractionSummary(
        extracted_files=extracted,
        skipped_files=skipped,
        total_bytes_written=bytes_written,
        scenarios=tuple(sorted(seen_scenarios)),
        output_root=out_dir,
        deleted_zip=False,
    )


def extract_roadside_from_zip(
    zip_path: Path | str,
    output_root: Path | str,
    *,
    default_split: str | None = None,
    default_scenario_id: str | None = None,
    scenarios: Collection[str] | None = None,
    scenario_prefixes: Sequence[str] | None = None,
    overwrite: bool = True,
    delete_zip_after: bool = False,
    check_disk: bool = True,
    min_free_gb: float = MIN_FREE_DISK_GB,
    max_extract_bytes: int | None = None,
) -> ExtractionSummary:
    """Selectively extract ``roadside/`` RGB + YAML from a local ``.zip`` archive.

    When ``delete_zip_after=True``, removes ``zip_path`` immediately after
    successful selective extraction to preserve the >= 30 GiB SSD swap cushion.
    """
    archive_path = Path(zip_path)
    if not archive_path.is_file():
        raise FileNotFoundError(f"TruckV2X archive not found at '{archive_path}'.")
    inferred_scenario = (
        default_scenario_id if default_scenario_id is not None else archive_path.stem
    )

    with zipfile.ZipFile(archive_path, mode="r") as zf:
        summary = extract_roadside_from_zip_file(
            zf,
            output_root,
            default_split=default_split,
            default_scenario_id=inferred_scenario,
            scenarios=scenarios,
            scenario_prefixes=scenario_prefixes,
            overwrite=overwrite,
            check_disk=check_disk,
            min_free_gb=min_free_gb,
            max_extract_bytes=max_extract_bytes,
        )

    deleted_zip = False
    if delete_zip_after:
        archive_path.unlink()
        deleted_zip = True

    return ExtractionSummary(
        extracted_files=summary.extracted_files,
        skipped_files=summary.skipped_files,
        total_bytes_written=summary.total_bytes_written,
        scenarios=summary.scenarios,
        output_root=summary.output_root,
        deleted_zip=deleted_zip,
    )


class HttpRangeFile(io.RawIOBase):
    """Minimal seekable read-only file-like object backed by HTTP byte-range requests.

    Allows ``zipfile.ZipFile`` to inspect the Central Directory and extract only
    selected ``roadside/`` files from a remote ``.zip`` URL without downloading
    the full ~108 GB dataset archives.
    """

    def __init__(
        self,
        url: str,
        *,
        timeout_s: float = 30.0,
        prefetch_bytes: int = _DEFAULT_RANGE_PREFETCH_BYTES,
    ) -> None:
        super().__init__()
        if not url.startswith(("http://", "https://")):
            raise SchemaValidationError(
                f"HttpRangeFile requires an http:// or https:// URL, got {url!r}."
            )
        if timeout_s <= 0.0:
            raise SchemaValidationError("'timeout_s' must be > 0.")
        if prefetch_bytes < 1024:
            raise SchemaValidationError("'prefetch_bytes' must be >= 1024.")

        self._url = url
        self._timeout_s = float(timeout_s)
        self._prefetch_bytes = int(prefetch_bytes)
        self._pos = 0
        self._cache_start = 0
        self._cache_data = b""
        self._size = self._probe_content_length()

    def _probe_content_length(self) -> int:
        head_req = urllib.request.Request(self._url, method="HEAD")
        try:
            with urllib.request.urlopen(head_req, timeout=self._timeout_s) as resp:
                length_hdr = resp.headers.get("Content-Length")
                accept_ranges = (resp.headers.get("Accept-Ranges") or "").lower()
                if length_hdr is not None and accept_ranges == "bytes":
                    size = int(length_hdr)
                    if size >= 0:
                        return size
        except urllib.error.HTTPError as exc:
            if exc.code not in {405, 501}:
                raise RuntimeError(
                    f"HEAD request failed for '{self._url}' with status {exc.code}."
                ) from exc

        # Fallback: probe bytes=0-0 and inspect Content-Range: bytes 0-0/<total>
        probe_req = urllib.request.Request(
            self._url,
            headers={"Range": "bytes=0-0"},
            method="GET",
        )
        with urllib.request.urlopen(probe_req, timeout=self._timeout_s) as resp:
            if resp.status != 206:
                raise RuntimeError(
                    f"Server at '{self._url}' does not support HTTP Range requests "
                    f"(expected HTTP 206, got {resp.status})."
                )
            content_range = resp.headers.get("Content-Range") or ""
            match = _CONTENT_RANGE_TOTAL_RE.search(content_range)
            if match is None or match.group(1) == "*":
                raise RuntimeError(
                    f"Unable to determine archive length from Content-Range '{content_range}'."
                )
            return int(match.group(1))

    @property
    def size(self) -> int:
        """Total remote archive size in bytes."""
        return self._size

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def writable(self) -> bool:
        return False

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        if self.closed:
            raise ValueError("I/O operation on closed HttpRangeFile.")
        if whence == os.SEEK_SET:
            new_pos = offset
        elif whence == os.SEEK_CUR:
            new_pos = self._pos + offset
        elif whence == os.SEEK_END:
            new_pos = self._size + offset
        else:
            raise ValueError(f"Unsupported seek whence={whence}.")
        if new_pos < 0:
            raise ValueError(f"Negative seek position {new_pos}.")
        self._pos = new_pos
        return self._pos

    def _fetch_range(self, start: int, end_inclusive: int) -> bytes:
        req = urllib.request.Request(
            self._url,
            headers={"Range": f"bytes={start}-{end_inclusive}"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
            if resp.status != 206:
                raise RuntimeError(
                    f"HTTP Range request bytes={start}-{end_inclusive} failed with "
                    f"status {resp.status}."
                )
            return cast(bytes, resp.read())

    def read(self, size: int = -1) -> bytes:
        if self.closed:
            raise ValueError("I/O operation on closed HttpRangeFile.")
        if self._pos >= self._size or size == 0:
            return b""

        remaining = self._size - self._pos
        to_read = remaining if size < 0 else min(size, remaining)
        req_start = self._pos
        req_end = req_start + to_read

        cache_end = self._cache_start + len(self._cache_data)
        if not (self._cache_start <= req_start and req_end <= cache_end):
            fetch_len = max(to_read, self._prefetch_bytes)
            fetch_end = min(self._size - 1, req_start + fetch_len - 1)
            self._cache_data = self._fetch_range(req_start, fetch_end)
            self._cache_start = req_start

        offset = req_start - self._cache_start
        chunk = self._cache_data[offset : offset + to_read]
        self._pos += len(chunk)
        return chunk

    def readinto(self, buffer: Any) -> int:
        """Read bytes directly into a writable buffer for BufferedReader compatibility."""
        view = memoryview(buffer)
        data = self.read(len(view))
        n_bytes = len(data)
        view[:n_bytes] = data
        return n_bytes


def extract_roadside_from_url(
    url: str,
    output_root: Path | str,
    *,
    default_split: str | None = None,
    default_scenario_id: str | None = None,
    scenarios: Collection[str] | None = None,
    scenario_prefixes: Sequence[str] | None = None,
    overwrite: bool = True,
    check_disk: bool = True,
    min_free_gb: float = MIN_FREE_DISK_GB,
    max_extract_bytes: int | None = None,
    timeout_s: float = 30.0,
) -> ExtractionSummary:
    """Stream-extract ``roadside/`` files from a remote ``.zip`` URL via HTTP Range requests."""
    if check_disk:
        check_free_disk_space(output_root, min_free_gb=min_free_gb)
    inferred_scenario = default_scenario_id
    if inferred_scenario is None:
        url_basename = posixpath.basename(urllib.parse.urlparse(url).path)
        if url_basename:
            inferred_scenario = Path(url_basename).stem or None

    with (
        HttpRangeFile(url, timeout_s=timeout_s) as remote_file,
        zipfile.ZipFile(remote_file, mode="r") as zf,
    ):
        return extract_roadside_from_zip_file(
            zf,
            output_root,
            default_split=default_split,
            default_scenario_id=inferred_scenario,
            scenarios=scenarios,
            scenario_prefixes=scenario_prefixes,
            overwrite=overwrite,
            check_disk=False,
            min_free_gb=min_free_gb,
            max_extract_bytes=max_extract_bytes,
        )


__all__ = [
    "FORBIDDEN_TRUCKV2X_AGENTS",
    "OFFICIAL_TRUCKV2X_SPLITS",
    "ExtractionSummary",
    "HttpRangeFile",
    "TruckV2XMemberSpec",
    "extract_roadside_from_url",
    "extract_roadside_from_zip",
    "extract_roadside_from_zip_file",
    "find_forbidden_truckv2x_files",
    "is_allowed_roadside_filename",
    "parse_truckv2x_member_path",
]
