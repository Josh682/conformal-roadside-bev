"""Full ablation orchestrator (M0-M4), Git-stamped CSV export, and publication plots.

Implements Stage 4 M4.2:
- Enforces SHA-256 locks between ``homography_H.npy``, ``cp_params.json``, and ``cal_scores.npz``.
- Calibrates ``M2`` (homoscedastic Split CP) strictly on frozen ``clean`` ``cal`` samples.
- Evaluates ``M0``..``M4`` strictly on ``split == "test"`` across ``clean/rain/fog/night``.
- Exports Git-stamped tables to ``outputs/tables/*.csv`` and headless Matplotlib
  depth-zone coverage & ACI ``alpha_t`` trajectory figures to ``outputs/figures/``.
"""

from __future__ import annotations

import csv
import io
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import matplotlib
import numpy as np
import numpy.typing as npt
import pyarrow as pa
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from src.config import CameraConfig, ExperimentsConfig
from src.contracts import (
    VALID_ABLATION_VARIANTS,
    AblationVariant,
    CPCalibrationParams,
    DetectorModelName,
    WeatherScenario,
)
from src.data_io.parquet_schema import parse_det_cache_filename
from src.evaluation.metrics import StratifiedZoneMetrics
from src.evaluation.pipeline import BaselineRunResult, run_ablation_variant
from src.exceptions import SchemaValidationError
from src.geometry.homography import validate_homography_matrix
from src.infra import atomic_temp_path, atomic_write_text, resolve_git_short_commit
from src.perception.detector_tracker import ParquetCacheReader
from src.uncertainty.calibration_pipeline import (
    calibrate_homoscedastic_m2_from_samples,
    collect_calibration_samples,
)
from src.uncertainty.online_aci import ACIFeedbackMode
from src.uncertainty.split_cp import (
    CalibrationScoreBank,
    SplitCPCalibrationOutput,
    load_cp_artifacts,
)

matplotlib.use("Agg")

CALIBRATED_VARIANTS: Final[frozenset[AblationVariant]] = frozenset({"M2", "M3", "M4"})
_WEATHER_COLORS: Final[dict[WeatherScenario, str]] = {
    "clean": "#2563EB",
    "rain": "#0EA5E9",
    "fog": "#64748B",
    "night": "#7C3AED",
}
_VARIANT_COLORS: Final[dict[AblationVariant, str]] = {
    "M2": "#F59E0B",
    "M3": "#10B981",
    "M4": "#2563EB",
}


@dataclass(frozen=True, slots=True)
class AblationExperimentEntry:
    """Single evaluated cell ``(model_name, weather, variant)`` in the ablation study."""

    model_name: DetectorModelName
    weather: WeatherScenario
    variant: AblationVariant
    result: BaselineRunResult


@dataclass(frozen=True, slots=True)
class AblationSuiteResult:
    """Complete output of an ablation suite run including exported artifacts."""

    git_commit: str
    cp_params: CPCalibrationParams | None
    entries: tuple[AblationExperimentEntry, ...]
    tables_written: tuple[Path, ...]
    figures_written: tuple[Path, ...]


def _format_optional_float(value: float | None, precision: int = 6) -> str:
    if value is None or not math.isfinite(value):
        return ""
    return f"{value:.{precision}f}"


def _aci_summary_stats(run: BaselineRunResult) -> tuple[float | None, float | None, int]:
    if not run.aci_trace:
        return (None, None, 0)
    alphas = np.array([step.alpha_t_after for step in run.aci_trace], dtype=np.float64)
    caps = sum(1 for step in run.aci_trace if step.hit_extreme_safety_cap)
    return (float(alphas[-1]), float(np.mean(alphas)), caps)


def format_ablation_summary_csv(
    entries: Sequence[AblationExperimentEntry],
    *,
    git_commit: str,
) -> str:
    """Serialize stratified ``test`` evaluation metrics with ``git_commit`` column."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(
        [
            "git_commit",
            "model_name",
            "weather",
            "variant",
            "stratum",
            "count",
            "mae_pos_m",
            "rmse_pos_m",
            "mae_vel_ms",
            "rmse_vel_ms",
            "cov_2d",
            "cov_x_1d",
            "cov_y_1d",
            "miw_x_m",
            "miw_y_m",
            "miw_x_marginal_m",
            "miw_y_marginal_m",
            "winkler_x",
            "winkler_y",
            "num_gt_events",
            "fnr",
            "far",
            "pair_level_far",
            "mean_lead_time_s",
            "median_latency_ms",
            "p95_latency_ms",
            "peak_rss_mb",
            "aci_final_alpha_t",
            "aci_mean_alpha_t",
            "aci_extreme_cap_steps",
        ]
    )

    for entry in entries:
        run = entry.result
        safe = run.safety_eval
        perf = run.performance_profile
        aci_final, aci_mean, aci_caps = _aci_summary_stats(run)
        strata: tuple[StratifiedZoneMetrics, ...] = (
            run.position_eval.aggregate,
            run.position_eval.near,
            run.position_eval.mid,
            run.position_eval.far,
        )
        for stratum in strata:
            is_agg = stratum.zone_name == "Aggregate"
            writer.writerow(
                [
                    git_commit,
                    entry.model_name,
                    entry.weather,
                    entry.variant,
                    stratum.zone_name,
                    stratum.count,
                    _format_optional_float(stratum.mae_pos_m),
                    _format_optional_float(stratum.rmse_pos_m),
                    _format_optional_float(stratum.mae_vel_ms),
                    _format_optional_float(stratum.rmse_vel_ms),
                    _format_optional_float(stratum.cov_2d),
                    _format_optional_float(stratum.cov_x_1d),
                    _format_optional_float(stratum.cov_y_1d),
                    _format_optional_float(stratum.miw_x_m),
                    _format_optional_float(stratum.miw_y_m),
                    _format_optional_float(stratum.miw_x_marginal_m),
                    _format_optional_float(stratum.miw_y_marginal_m),
                    _format_optional_float(stratum.winkler_x),
                    _format_optional_float(stratum.winkler_y),
                    safe.num_gt_events if is_agg else "",
                    _format_optional_float(safe.fnr) if is_agg else "",
                    _format_optional_float(safe.far) if is_agg else "",
                    _format_optional_float(safe.pair_level_far) if is_agg else "",
                    _format_optional_float(safe.mean_lead_time_s) if is_agg else "",
                    _format_optional_float(perf.median_latency_ms) if is_agg else "",
                    _format_optional_float(perf.p95_latency_ms) if is_agg else "",
                    _format_optional_float(perf.peak_rss_mb, precision=3) if is_agg else "",
                    _format_optional_float(aci_final, precision=6) if is_agg else "",
                    _format_optional_float(aci_mean, precision=6) if is_agg else "",
                    aci_caps if is_agg and run.aci_trace else "",
                ]
            )
    return buffer.getvalue()


def format_aci_trace_csv(
    entries: Sequence[AblationExperimentEntry],
    *,
    git_commit: str,
) -> str:
    """Serialize per-frame Online ACI ``alpha_t`` updates for ``M4`` entries."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(
        [
            "git_commit",
            "model_name",
            "weather",
            "sequence_id",
            "frame_id",
            "timestamp_s",
            "alpha_t_before",
            "alpha_t_after",
            "num_validated",
            "mean_err_t",
            "q_x_t",
            "q_y_t",
            "q_ellipse_t",
            "hit_extreme_safety_cap",
        ]
    )
    for entry in entries:
        if not entry.result.aci_trace:
            continue
        for step in entry.result.aci_trace:
            writer.writerow(
                [
                    git_commit,
                    entry.model_name,
                    entry.weather,
                    step.sequence_id,
                    step.frame_id,
                    f"{step.timestamp_s:.6f}",
                    f"{step.alpha_t_before:.6f}",
                    f"{step.alpha_t_after:.6f}",
                    step.num_validated,
                    _format_optional_float(step.mean_err_t),
                    f"{step.q_x_t:.6f}",
                    f"{step.q_y_t:.6f}",
                    f"{step.q_ellipse_t:.6f}",
                    int(step.hit_extreme_safety_cap),
                ]
            )
    return buffer.getvalue()


def _save_figure_atomically(fig: Figure, output_path: Path, *, check_disk: bool = False) -> Path:
    """Render Matplotlib ``Figure`` via headless ``Agg`` and atomically replace target."""
    FigureCanvasAgg(fig)
    with atomic_temp_path(output_path, check_disk=check_disk) as tmp_path:
        fig.savefig(str(tmp_path), format=output_path.suffix.lstrip(".") or "png", dpi=200)
    return output_path


def plot_coverage_by_zone(
    entries: Sequence[AblationExperimentEntry],
    *,
    model_name: DetectorModelName,
    alpha: float,
    output_path: Path,
    check_disk: bool = False,
) -> Path | None:
    """Render stratified depth-zone empirical 2D coverage comparison for M2 vs M3 vs M4."""
    model_entries = [
        e for e in entries if e.model_name == model_name and e.variant in CALIBRATED_VARIANTS
    ]
    if not model_entries:
        return None

    ordered_weathers: tuple[WeatherScenario, ...] = ("clean", "rain", "fog", "night")
    weathers_present = [w for w in ordered_weathers if any(e.weather == w for e in model_entries)]

    variants_present: list[AblationVariant] = [
        v for v in ("M2", "M3", "M4") if any(e.variant == v for e in model_entries)
    ]
    n_panels = len(weathers_present)
    fig = Figure(figsize=(5.2 * max(1, n_panels), 4.6), constrained_layout=True)
    axes_grid = fig.subplots(1, n_panels, squeeze=False)
    zones = ("Near", "Mid", "Far", "Aggregate")
    x_idx = np.arange(len(zones), dtype=np.float64)
    bar_width = 0.72 / max(1, len(variants_present))
    target_pct = 100.0 * (1.0 - float(alpha))

    entry_map = {(e.weather, e.variant): e for e in model_entries}

    for col_idx, weather in enumerate(weathers_present):
        ax: Axes = axes_grid[0, col_idx]
        for v_idx, variant in enumerate(variants_present):
            entry = entry_map.get((weather, variant))
            if entry is None:
                continue
            pos = entry.result.position_eval
            zone_objs = (pos.near, pos.mid, pos.far, pos.aggregate)
            vals = [
                100.0 * z.cov_2d if (z.count > 0 and math.isfinite(z.cov_2d)) else 0.0
                for z in zone_objs
            ]
            offset = (v_idx - 0.5 * (len(variants_present) - 1)) * bar_width
            ax.bar(
                x_idx + offset,
                vals,
                width=bar_width,
                label=variant,
                color=_VARIANT_COLORS.get(variant, "#4B5563"),
                alpha=0.92,
            )

        ax.axhline(
            target_pct,
            color="#DC2626",
            linestyle="--",
            linewidth=1.3,
            label=f"Target {target_pct:.0f}%",
        )
        ax.set_xticks(x_idx)
        ax.set_xticklabels(["Near\n(<=15m)", "Mid\n(15-30m)", "Far\n(30-45m)", "Aggregate"])
        ax.set_ylim(0.0, 108.0)
        ax.set_ylabel("2D Elliptical Coverage (%)" if col_idx == 0 else "")
        ax.set_title(f"{model_name} — {weather}")
        ax.grid(axis="y", linestyle=":", alpha=0.45)
        if col_idx == n_panels - 1:
            ax.legend(loc="lower right", fontsize=8, frameon=True)

    fig.suptitle(f"AURA-BEV Depth-Stratified 2D Coverage ({model_name})", fontsize=12)
    return _save_figure_atomically(fig, output_path, check_disk=check_disk)


def plot_aci_alpha_trajectory(
    entries: Sequence[AblationExperimentEntry],
    *,
    model_name: DetectorModelName,
    alpha_target: float,
    alpha_min: float,
    alpha_max: float,
    output_path: Path,
    check_disk: bool = False,
) -> Path | None:
    """Render Online ACI ``alpha_t`` adaptation curve across weather conditions for M4."""
    m4_entries = [
        e
        for e in entries
        if e.model_name == model_name and e.variant == "M4" and e.result.aci_trace
    ]
    if not m4_entries:
        return None

    fig = Figure(figsize=(8.6, 4.4), constrained_layout=True)
    ax: Axes = fig.subplots(1, 1)

    seq_boundaries_plotted = False
    for entry in sorted(
        m4_entries,
        key=lambda e: ("clean", "rain", "fog", "night").index(e.weather),
    ):
        trace = entry.result.aci_trace
        steps = np.arange(len(trace), dtype=np.int64)
        alphas = np.array([pt.alpha_t_after for pt in trace], dtype=np.float64)
        ax.plot(
            steps,
            alphas,
            linewidth=1.8,
            color=_WEATHER_COLORS.get(entry.weather, "#1D4ED8"),
            label=f"{entry.weather} (final={alphas[-1]:.3f})",
        )
        if not seq_boundaries_plotted:
            for idx in range(1, len(trace)):
                if trace[idx].sequence_id != trace[idx - 1].sequence_id:
                    ax.axvline(idx, color="#9CA3AF", linestyle=":", linewidth=1.0)
            seq_boundaries_plotted = True

    ax.axhline(
        alpha_target,
        color="#DC2626",
        linestyle="--",
        linewidth=1.2,
        label=f"Nominal target ({alpha_target:.2f})",
    )
    ax.axhline(
        alpha_min,
        color="#6B7280",
        linestyle="-.",
        linewidth=0.9,
        label=f"alpha_min ({alpha_min})",
    )
    ax.axhline(
        alpha_max,
        color="#6B7280",
        linestyle="-.",
        linewidth=0.9,
        label=f"alpha_max ({alpha_max})",
    )
    ax.set_xlabel("Chronological Test Frame Index")
    ax.set_ylabel("Adaptive Significance Level alpha_t")
    ax.set_ylim(0.0, min(1.0, alpha_max * 1.1))
    ax.set_title(f"AURA-BEV Online ACI alpha_t Adaptation ({model_name})")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=8, frameon=True)

    return _save_figure_atomically(fig, output_path, check_disk=check_disk)


def _index_det_caches(
    det_cache_paths: Sequence[Path],
) -> dict[tuple[DetectorModelName, WeatherScenario], Path]:
    indexed: dict[tuple[DetectorModelName, WeatherScenario], Path] = {}
    for raw_path in det_cache_paths:
        path = Path(raw_path)
        model_name, weather = parse_det_cache_filename(path)
        key = (model_name, weather)
        if key in indexed and indexed[key].resolve() != path.resolve():
            raise SchemaValidationError(
                f"Duplicate detection cache specified for ({model_name}, {weather}): "
                f"{indexed[key]} vs {path}."
            )
        indexed[key] = path
    return indexed


def _calibrate_m2_for_model(
    model_name: DetectorModelName,
    *,
    clean_cache_path: Path | None,
    gt_table: pa.Table,
    homography_matrix: npt.NDArray[np.float64],
    camera_config: CameraConfig,
    experiments_config: ExperimentsConfig,
    scenarios: set[str] | None,
    match_gate_m: float | None,
) -> SplitCPCalibrationOutput:
    if clean_cache_path is None or not clean_cache_path.is_file():
        raise SchemaValidationError(
            f"Ablation variant 'M2' for model '{model_name}' requires a 'clean' perception "
            "cache (det_cache_{model}_clean.parquet) to calibrate homoscedastic quantiles on "
            "the frozen 'cal' split."
        )
    reader = ParquetCacheReader(
        clean_cache_path,
        gt_table=gt_table,
        image_width=camera_config.image_width,
        image_height=camera_config.image_height,
    )
    samples = collect_calibration_samples(
        perception_source=reader,
        gt_table=gt_table,
        homography_matrix=homography_matrix,
        camera_config=camera_config,
        experiments_config=experiments_config,
        calibration_splits=("cal",),
        scenarios=scenarios,
        match_gate_m=match_gate_m,
        require_dev=False,
    )
    return calibrate_homoscedastic_m2_from_samples(
        samples,
        alpha=experiments_config.uncertainty.alpha,
    )


def run_ablation_suite(
    *,
    det_cache_paths: Sequence[Path],
    gt_table: pa.Table,
    homography_matrix: npt.ArrayLike,
    homography_path: Path | str,
    camera_config: CameraConfig,
    experiments_config: ExperimentsConfig,
    variants: Sequence[AblationVariant] = ("M0", "M1", "M2", "M3", "M4"),
    cp_params_path: Path | str = Path("artifacts/cp_params.json"),
    cal_scores_path: Path | str = Path("artifacts/cal_scores.npz"),
    clean_caches_by_model: Mapping[DetectorModelName, Path] | None = None,
    scenarios: set[str] | None = None,
    match_gate_m: float | None = None,
    aci_feedback_mode: ACIFeedbackMode = "supervised_gt",
    output_tables_dir: Path | str | None = Path("outputs/tables"),
    output_figures_dir: Path | str | None = Path("outputs/figures"),
    generate_figures: bool = True,
    check_disk: bool = True,
    git_commit: str | None = None,
) -> AblationSuiteResult:
    """Run full ``M0``..``M4`` ablation matrix on ``split == 'test'`` across caches."""
    if not det_cache_paths:
        raise SchemaValidationError("'det_cache_paths' must contain at least one Parquet cache.")
    if not variants:
        raise SchemaValidationError("'variants' must contain at least one ablation variant.")
    for variant in variants:
        if variant not in VALID_ABLATION_VARIANTS:
            raise SchemaValidationError(f"Unsupported ablation variant {variant!r}.")

    h_mat = validate_homography_matrix(homography_matrix)
    indexed_caches = _index_det_caches(det_cache_paths)

    needs_cp_artifacts = any(v in ("M2", "M3", "M4") for v in variants)
    needs_m4 = "M4" in variants
    cp_params: CPCalibrationParams | None = None
    score_bank: CalibrationScoreBank | None = None

    if needs_cp_artifacts:
        # Enforce Invariant #6 SHA-256 locks before running calibrated variants
        cp_params, score_bank = load_cp_artifacts(
            cp_params_path=cp_params_path,
            homography_path=homography_path,
            cal_scores_path=cal_scores_path if needs_m4 else None,
        )

    m2_cals_by_model: dict[DetectorModelName, SplitCPCalibrationOutput] = {}
    if "M2" in variants:
        models_needed = sorted({m for m, _ in indexed_caches})
        for model_name in models_needed:
            clean_path = (
                clean_caches_by_model.get(model_name) if clean_caches_by_model else None
            ) or indexed_caches.get((model_name, "clean"))
            if clean_path is None:
                # Look alongside the first cache for that model
                sample_path = next(p for (m, _), p in indexed_caches.items() if m == model_name)
                candidate = sample_path.parent / f"det_cache_{model_name}_clean.parquet"
                if candidate.is_file():
                    clean_path = candidate
            m2_cals_by_model[model_name] = _calibrate_m2_for_model(
                model_name,
                clean_cache_path=clean_path,
                gt_table=gt_table,
                homography_matrix=h_mat,
                camera_config=camera_config,
                experiments_config=experiments_config,
                scenarios=scenarios,
                match_gate_m=match_gate_m,
            )

    entries: list[AblationExperimentEntry] = []
    for (model_name, weather), cache_path in sorted(
        indexed_caches.items(),
        key=lambda item: (item[0][0], ("clean", "rain", "fog", "night").index(item[0][1])),
    ):
        reader = ParquetCacheReader(
            cache_path,
            gt_table=gt_table,
            image_width=camera_config.image_width,
            image_height=camera_config.image_height,
        )
        for variant in variants:
            res = run_ablation_variant(
                variant,
                perception_source=reader,
                gt_table=gt_table,
                homography_matrix=h_mat,
                camera_config=camera_config,
                experiments_config=experiments_config,
                scenarios=scenarios,
                match_gate_m=match_gate_m,
                cp_params=cp_params,
                score_bank=score_bank,
                m2_calibration=m2_cals_by_model.get(model_name),
                aci_feedback_mode=aci_feedback_mode,
            )
            entries.append(
                AblationExperimentEntry(
                    model_name=model_name,
                    weather=weather,
                    variant=variant,
                    result=res,
                )
            )

    commit = git_commit if git_commit is not None else resolve_git_short_commit()
    tables_written: list[Path] = []
    figures_written: list[Path] = []

    if output_tables_dir is not None:
        tables_dir = Path(output_tables_dir)
        summary_path = tables_dir / "ablation_summary.csv"
        atomic_write_text(
            summary_path,
            format_ablation_summary_csv(entries, git_commit=commit),
            check_disk=check_disk,
        )
        tables_written.append(summary_path)

        if any(e.result.aci_trace for e in entries):
            trace_path = tables_dir / "ablation_aci_trace.csv"
            atomic_write_text(
                trace_path,
                format_aci_trace_csv(entries, git_commit=commit),
                check_disk=check_disk,
            )
            tables_written.append(trace_path)

    if generate_figures and output_figures_dir is not None:
        figs_dir = Path(output_figures_dir)
        models_evaluated = sorted({e.model_name for e in entries})
        unc_cfg = experiments_config.uncertainty
        for model_name in models_evaluated:
            cov_fig = plot_coverage_by_zone(
                entries,
                model_name=model_name,
                alpha=unc_cfg.alpha,
                output_path=figs_dir / f"coverage_by_zone_{model_name}.png",
                check_disk=check_disk,
            )
            if cov_fig is not None:
                figures_written.append(cov_fig)

            aci_fig = plot_aci_alpha_trajectory(
                entries,
                model_name=model_name,
                alpha_target=unc_cfg.alpha,
                alpha_min=unc_cfg.alpha_min,
                alpha_max=unc_cfg.alpha_max,
                output_path=figs_dir / f"aci_alpha_trajectory_{model_name}.png",
                check_disk=check_disk,
            )
            if aci_fig is not None:
                figures_written.append(aci_fig)

    return AblationSuiteResult(
        git_commit=commit,
        cp_params=cp_params,
        entries=tuple(entries),
        tables_written=tuple(tables_written),
        figures_written=tuple(figures_written),
    )


__all__ = [
    "CALIBRATED_VARIANTS",
    "AblationExperimentEntry",
    "AblationSuiteResult",
    "format_ablation_summary_csv",
    "format_aci_trace_csv",
    "plot_aci_alpha_trajectory",
    "plot_coverage_by_zone",
    "run_ablation_suite",
]
