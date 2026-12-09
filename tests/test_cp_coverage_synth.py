"""Synthetic unit and integration tests for M2.3 Split CP, Adaptive CP, and Online ACI."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pytest

from src.config import load_experiments_config
from src.contracts import MIN_SIGMA_FLOOR_M, BEVObjectState
from src.exceptions import (
    DataLeakageError,
    InsufficientCalibrationSamplesError,
    SchemaValidationError,
    StaleCalibrationError,
)
from src.geometry.matching import MatchedPair
from src.infra import atomic_write_npy, lock_random_seed
from src.kinematics.bev_kalman import BEVKalmanTrack
from src.uncertainty.online_aci import (
    ACIFeedbackSample,
    OnlineACIEngine,
    build_innovation_feedback_from_kalman,
    build_supervised_feedback_from_matches,
    lookup_aci_quantile,
)
from src.uncertainty.split_cp import (
    CalibrationScoreBank,
    LocalScaleModel,
    apply_radii_to_bev_state,
    calibrate_split_cp,
    compute_conformal_quantile,
    compute_finite_sample_level,
    fit_local_scale_model,
    load_cp_artifacts,
    predict_uncertainty_radii,
    predict_uncertainty_radii_batch,
    save_cp_artifacts,
)


def _generate_heteroskedastic_split(
    rng: np.random.Generator,
    n_samples: int,
    *,
    noise_multiplier: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic heteroskedastic BEV errors: sigma_Y(Y) = 0.05 + 0.002 * Y^2."""
    x_gt = rng.uniform(-12.0, 12.0, size=n_samples)
    y_gt = rng.uniform(2.0, 45.0, size=n_samples)

    sigma_x_true = noise_multiplier * (0.05 + 0.0005 * (y_gt**2))
    sigma_y_true = noise_multiplier * (0.05 + 0.002 * (y_gt**2))

    err_x = rng.normal(0.0, sigma_x_true)
    err_y = rng.normal(0.0, sigma_y_true)
    x_pred = x_gt - err_x
    y_pred = np.clip(y_gt - err_y, 0.0, 45.0)
    return x_pred, y_pred, x_gt, y_gt, np.zeros(n_samples, dtype=bool)


# ---------------------------------------------------------------------------
# 1. Finite-Sample Quantile Correction & Minimum Sample Guards
# ---------------------------------------------------------------------------


def test_finite_sample_quantile_correction_and_min_cal_samples() -> None:
    # Exact formula: min(1.0, ceil((n + 1) * (1 - alpha)) / n)
    assert math.isclose(compute_finite_sample_level(0.10, 50), 46.0 / 50.0, abs_tol=1e-12)
    assert math.isclose(compute_finite_sample_level(0.10, 99), 90.0 / 99.0, abs_tol=1e-12)
    assert math.isclose(compute_finite_sample_level(0.10, 100), 91.0 / 100.0, abs_tol=1e-12)
    # Clamped to 1.0 when (n + 1)(1 - alpha) > n
    assert compute_finite_sample_level(0.01, 50) == 1.0

    # n_cal == 49 rejected, n_cal == 50 accepted
    with pytest.raises(InsufficientCalibrationSamplesError):
        compute_conformal_quantile(np.arange(1.0, 50.0), alpha=0.10)

    scores_50 = np.arange(1.0, 51.0, dtype=np.float64)
    q_50 = compute_conformal_quantile(scores_50, alpha=0.10)
    p_level = min(1.0, math.ceil(51 * 0.90) / 50.0)
    assert q_50 == float(np.quantile(scores_50, p_level, method="higher"))
    # Finite-sample higher quantile is >= naive (1 - alpha) quantile
    assert q_50 >= float(np.quantile(scores_50, 0.90, method="linear"))


# ---------------------------------------------------------------------------
# 2. Local Scale Floor, Truncation Asymmetry, & Non-Truncated Dev Fitting
# ---------------------------------------------------------------------------


def test_local_scale_floor_truncation_and_dev_filtering() -> None:
    with pytest.raises(SchemaValidationError, match="Invariant #4"):
        LocalScaleModel((0.0, 0.0, 0.1), (0.0, 0.0, 0.1), sigma_floor_m=0.049)

    model = LocalScaleModel(
        sigma_x_poly_coeffs=(0.0, 0.0, -1.5),  # Negative polynomial clamped to floor
        sigma_y_poly_coeffs=(0.002, 0.0, 0.02),
        sigma_floor_m=MIN_SIGMA_FLOOR_M,
        truncation_inflation=1.50,
    )
    sx_clean, sy_clean = model.evaluate_scalar(0.0, is_truncated=False)
    assert sx_clean == MIN_SIGMA_FLOOR_M
    assert sy_clean == MIN_SIGMA_FLOOR_M

    sx_trunc, sy_trunc = model.evaluate_scalar(10.0, is_truncated=True)
    # base_y(10) = 0.002*100 + 0.02 = 0.22 -> * 1.50 = 0.33
    assert math.isclose(sx_trunc, math.sqrt(1.50) * MIN_SIGMA_FLOOR_M, abs_tol=1e-12)
    assert math.isclose(sy_trunc, 1.50 * 0.22, abs_tol=1e-12)

    # Non-truncated filtering during dev fit ignores heavily corrupted truncated outliers
    rng = lock_random_seed(42, lock_torch=False)
    y_dev = rng.uniform(5.0, 40.0, size=200)
    err_x = np.full(200, 0.12)
    err_y = 0.05 + 0.002 * (y_dev**2)
    is_trunc = np.zeros(200, dtype=bool)
    is_trunc[:15] = True
    err_x[:15] = 20.0
    err_y[:15] = 25.0

    fitted = fit_local_scale_model(y_dev, err_x, err_y, is_truncated=is_trunc)
    sx_test, sy_test = fitted.evaluate_scalar(20.0, is_truncated=False)
    assert math.isclose(sx_test, 0.12, abs_tol=0.02)
    assert math.isclose(sy_test, 0.05 + 0.002 * 400.0, abs_tol=0.02)


# ---------------------------------------------------------------------------
# 3. Zero Data Leakage Guards (Invariant #2)
# ---------------------------------------------------------------------------


def test_zero_data_leakage_guards_block_invalid_splits() -> None:
    y = np.linspace(5.0, 35.0, 60)
    err = np.full(60, 0.2)

    for forbidden in ("cal", "test", "buffer"):
        splits = ["dev"] * 59 + [forbidden]
        with pytest.raises(DataLeakageError):
            fit_local_scale_model(y, err, err, splits=splits)

    for forbidden in ("dev", "test", "buffer"):
        splits = ["cal"] * 59 + [forbidden]
        with pytest.raises(DataLeakageError):
            calibrate_split_cp(
                np.zeros(60),
                y,
                np.full(60, 0.1),
                y + 0.2,
                splits=splits,
            )


# ---------------------------------------------------------------------------
# 4. Heteroskedastic Synthetic Benchmark: M2 Undercoverage vs M3 Stability
# ---------------------------------------------------------------------------


def test_heteroskedastic_m2_far_undercoverage_vs_m3_conditional_coverage() -> None:
    rng = lock_random_seed(42, lock_torch=False)
    xp_dev, yp_dev, xg_dev, yg_dev, trunc_dev = _generate_heteroskedastic_split(rng, 1000)
    xp_cal, yp_cal, xg_cal, yg_cal, trunc_cal = _generate_heteroskedastic_split(rng, 1000)
    xp_test, yp_test, xg_test, yg_test, trunc_test = _generate_heteroskedastic_split(rng, 3000)

    # M2: Homoscedastic Split CP (sigma_X = sigma_Y = 1.0)
    m2_cal = calibrate_split_cp(
        xp_cal,
        yp_cal,
        xg_cal,
        yg_cal,
        is_truncated=trunc_cal,
        scale_model=LocalScaleModel.homoscedastic(),
        alpha=0.10,
        splits=["cal"] * 1000,
    )
    rx_m2, ry_m2, _, _ = predict_uncertainty_radii_batch(yp_test, params=m2_cal)

    # M3: Distance-Adaptive CP fitted strictly on dev, calibrated strictly on cal
    m3_scale = fit_local_scale_model(
        yp_dev,
        np.abs(xg_dev - xp_dev),
        np.abs(yg_dev - yp_dev),
        is_truncated=trunc_dev,
        splits=["dev"] * 1000,
    )
    m3_cal = calibrate_split_cp(
        xp_cal,
        yp_cal,
        xg_cal,
        yg_cal,
        is_truncated=trunc_cal,
        scale_model=m3_scale,
        alpha=0.10,
        splits=["cal"] * 1000,
    )
    rx_m3, ry_m3, rx_m3_marg, ry_m3_marg = predict_uncertainty_radii_batch(
        yp_test, params=m3_cal, is_truncated=trunc_test
    )

    dx_t = xg_test - xp_test
    dy_t = yg_test - yp_test

    cov2d_m2 = ((dx_t / rx_m2) ** 2 + (dy_t / ry_m2) ** 2) <= 1.0
    cov2d_m3 = ((dx_t / rx_m3) ** 2 + (dy_t / ry_m3) ** 2) <= 1.0
    cov_x_marg = np.abs(dx_t) <= rx_m3_marg
    cov_y_marg = np.abs(dy_t) <= ry_m3_marg

    near = yg_test <= 15.0
    mid = (yg_test > 15.0) & (yg_test <= 30.0)
    far = (yg_test > 30.0) & (yg_test <= 45.0)

    # M2 exhibits severe Far-zone undercoverage & Near-zone overcoverage
    assert float(np.mean(cov2d_m2[near])) > 0.96
    assert float(np.mean(cov2d_m2[far])) < 0.80

    # M3 achieves >= 88% (target 90%) across ALL THREE distance zones & overall
    assert float(np.mean(cov2d_m3)) >= 0.88
    assert float(np.mean(cov2d_m3[near])) >= 0.88
    assert float(np.mean(cov2d_m3[mid])) >= 0.88
    assert float(np.mean(cov2d_m3[far])) >= 0.88

    # 1D marginal intervals also achieve >= 88% coverage per axis, while q_hat_ellipse > 1
    assert m3_cal.q_hat_ellipse > 1.0
    assert float(np.mean(cov_x_marg)) >= 0.88
    assert float(np.mean(cov_y_marg)) >= 0.88

    # Scalar prediction agrees exactly with batch prediction and BEVObjectState helper
    radii_0 = predict_uncertainty_radii(float(yp_test[0]), params=m3_cal)
    assert math.isclose(radii_0.r_x_m, float(rx_m3[0]), abs_tol=1e-12)
    assert math.isclose(radii_0.r_y_m, float(ry_m3[0]), abs_tol=1e-12)

    dummy_state = BEVObjectState(
        sequence_id="seq_01",
        frame_id=0,
        timestamp_s=0.0,
        track_id=1,
        class_name="car",
        u_px=960.0,
        v_px=700.0,
        x_m=float(xp_test[0]),
        y_m=float(yp_test[0]),
        vx_ms=0.0,
        vy_ms=0.0,
        r_x_m=0.0,
        r_y_m=0.0,
        is_truncated=False,
        is_out_of_range=False,
        missed_frames=0,
    )
    updated_state = apply_radii_to_bev_state(dummy_state, radii_0)
    assert math.isclose(updated_state.r_x_m, radii_0.r_x_m, abs_tol=1e-12)
    assert math.isclose(updated_state.r_y_m, radii_0.r_y_m, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# 5. SHA-256 Artifact Locking & StaleCalibrationError (Invariant #6)
# ---------------------------------------------------------------------------


def test_sha256_artifact_locking_detects_modified_homography_or_scores(tmp_path: Path) -> None:
    rng = lock_random_seed(42, lock_torch=False)
    xp_cal, yp_cal, xg_cal, yg_cal, _ = _generate_heteroskedastic_split(rng, 120)
    m3_cal = calibrate_split_cp(
        xp_cal,
        yp_cal,
        xg_cal,
        yg_cal,
        scale_model=LocalScaleModel((0.0, 0.0, 0.1), (0.002, 0.0, 0.05)),
        alpha=0.10,
    )

    h_path = tmp_path / "homography_H.npy"
    cp_path = tmp_path / "cp_params.json"
    scores_path = tmp_path / "cal_scores.npz"

    h_orig = np.eye(3, dtype=np.float64)
    atomic_write_npy(h_path, h_orig)
    saved_params = save_cp_artifacts(
        m3_cal,
        homography_path=h_path,
        cp_params_path=cp_path,
        cal_scores_path=scores_path,
        git_commit="abc1234",
    )

    # Clean load succeeds
    loaded_params, loaded_bank = load_cp_artifacts(
        cp_params_path=cp_path,
        homography_path=h_path,
        cal_scores_path=scores_path,
    )
    assert loaded_params == saved_params
    assert loaded_bank is not None and loaded_bank.n_cal == 120

    engine = OnlineACIEngine.from_artifacts(
        cp_params_path=cp_path,
        homography_path=h_path,
        cal_scores_path=scores_path,
    )
    assert engine.n_cal == 120

    # Modifying homography_H.npy MUST raise StaleCalibrationError
    h_modified = np.diag([1.0, 1.05, 1.0]).astype(np.float64)
    atomic_write_npy(h_path, h_modified)
    with pytest.raises(StaleCalibrationError, match=r"homography_H\.npy"):
        load_cp_artifacts(cp_params_path=cp_path, homography_path=h_path)
    with pytest.raises(StaleCalibrationError, match=r"homography_H\.npy"):
        OnlineACIEngine.from_artifacts(
            cp_params_path=cp_path,
            homography_path=h_path,
            cal_scores_path=scores_path,
        )

    # Restore homography, modify cal_scores.npz -> MUST raise StaleCalibrationError
    atomic_write_npy(h_path, h_orig)
    np.savez(
        scores_path,
        scores_x=m3_cal.score_bank.scores_x + 0.01,
        scores_y=m3_cal.score_bank.scores_y,
        scores_ellipse=m3_cal.score_bank.scores_ellipse,
    )
    with pytest.raises(StaleCalibrationError, match=r"cal_scores\.npz"):
        load_cp_artifacts(
            cp_params_path=cp_path,
            homography_path=h_path,
            cal_scores_path=scores_path,
        )


# ---------------------------------------------------------------------------
# 6. Online ACI (M4): O(1) Lookup, Bounds, Feedback Modes, & 3x Shift Recovery
# ---------------------------------------------------------------------------


def test_aci_o1_lookup_empty_frame_guard_and_alpha_clamping() -> None:
    scores = np.arange(1.0, 101.0, dtype=np.float64)  # n = 100
    # When alpha_t <= 1 / (n + 1) = 1 / 101 -> 1.10 * S_(n)
    assert math.isclose(lookup_aci_quantile(scores, 1.0 / 101.0), 110.0, abs_tol=1e-12)
    assert math.isclose(lookup_aci_quantile(scores, 0.005), 110.0, abs_tol=1e-12)
    # Normal O(1) lookup: alpha_t = 0.10 -> ceil(101 * 0.90) - 1 = 91 - 1 = 90 -> scores[90] = 91.0
    assert lookup_aci_quantile(scores, 0.10) == 91.0

    bank = CalibrationScoreBank(scores_x=scores, scores_y=scores, scores_ellipse=scores)
    exp_cfg = load_experiments_config()
    engine = OnlineACIEngine(
        scale_model=LocalScaleModel.homoscedastic(),
        score_bank=bank,
        alpha_target=exp_cfg.uncertainty.alpha,
        gamma=exp_cfg.uncertainty.aci_gamma,
        alpha_min=exp_cfg.uncertainty.alpha_min,
        alpha_max=exp_cfg.uncertainty.alpha_max,
    )

    # Empty frame guard: alpha_t must not change when |V_t| == 0
    res_empty = engine.update_frame([])
    assert not res_empty.updated
    assert res_empty.frame_error_rate is None
    assert engine.alpha_t == 0.10
    assert engine.step_count == 0

    # 100% miss stream clamps safely at alpha_min = 0.005 and activates extreme safety cap
    for _ in range(30):
        radii = engine.predict_radii(15.0)
        engine.update_frame(
            [ACIFeedbackSample(dx_m=1e6, dy_m=1e6, r_x_m=radii.r_x_m, r_y_m=radii.r_y_m)]
        )
    assert engine.alpha_t == 0.005
    assert engine.is_extreme_safety_active

    # 0% miss stream climbs and clamps safely at alpha_max = 0.50
    for _ in range(600):
        radii = engine.predict_radii(15.0)
        engine.update_frame(
            [ACIFeedbackSample(dx_m=0.0, dy_m=0.0, r_x_m=radii.r_x_m, r_y_m=radii.r_y_m)]
        )
    assert engine.alpha_t == 0.50


def test_aci_kalman_innovation_filtering_and_m21_m22_bridges() -> None:
    scores = np.linspace(0.1, 2.0, 80, dtype=np.float64)
    bank = CalibrationScoreBank(scores_x=scores, scores_y=scores, scores_ellipse=scores)
    scale = LocalScaleModel((0.0, 0.0, 0.2), (0.0, 0.0, 0.3))

    # kalman_innovation mode filters out track_age < 3 and missed_frames > 0
    engine_innov = OnlineACIEngine(
        scale_model=scale,
        score_bank=bank,
        feedback_mode="kalman_innovation",
        min_kalman_track_age=3,
    )
    track = BEVKalmanTrack(
        track_id=1, class_name="car", x_m=0.0, y_m=10.0, timestamp_s=0.0, u_px=960.0, v_px=700.0
    )
    step1 = track.step_observation(0.0, 11.0, 0.1, u_px=960.0, v_px=690.0)
    step2 = track.step_observation(0.0, 12.0, 0.2, u_px=960.0, v_px=680.0)
    radii = engine_innov.predict_radii(12.0)

    # Immature track (age=2) and coasting sample (missed=1) are skipped -> empty V_t
    immature_samples = build_innovation_feedback_from_kalman([(step1, 2, radii)])
    coasting_sample = ACIFeedbackSample(
        dx_m=5.0, dy_m=5.0, r_x_m=radii.r_x_m, r_y_m=radii.r_y_m, track_age=5, missed_frames=1
    )
    res_skip = engine_innov.update_frame([*immature_samples, coasting_sample])
    assert not res_skip.updated
    assert engine_innov.alpha_t == 0.10

    # Mature track (age=3, missed=0) updates alpha_t
    mature_samples = build_innovation_feedback_from_kalman([(step2, 3, radii)])
    res_mature = engine_innov.update_frame(mature_samples)
    assert res_mature.updated
    assert res_mature.num_validated_samples == 1

    # M2.1 MatchedPair supervised bridge
    engine_sup = OnlineACIEngine(
        scale_model=scale,
        score_bank=bank,
        feedback_mode="supervised_gt",
    )
    match = MatchedPair(
        pred_index=0,
        gt_index=0,
        pred_track_id=1,
        gt_track_id=1,
        pred_class_name="car",
        gt_class_name="car",
        distance_m=0.1,
        dx_m=0.05,
        dy_m=-0.08,
    )
    sup_samples = build_supervised_feedback_from_matches([match], {0: radii})
    res_sup = engine_sup.update_frame(sup_samples)
    assert res_sup.updated
    assert res_sup.frame_error_rate == 0.0


def test_aci_recovers_coverage_after_3x_noise_distribution_shift_and_speed() -> None:
    rng = lock_random_seed(42, lock_torch=False)
    xp_dev, yp_dev, xg_dev, yg_dev, trunc_dev = _generate_heteroskedastic_split(rng, 800)
    xp_cal, yp_cal, xg_cal, yg_cal, trunc_cal = _generate_heteroskedastic_split(rng, 600)

    scale_model = fit_local_scale_model(
        yp_dev,
        np.abs(xg_dev - xp_dev),
        np.abs(yg_dev - yp_dev),
        is_truncated=trunc_dev,
    )
    m3_cal = calibrate_split_cp(
        xp_cal,
        yp_cal,
        xg_cal,
        yg_cal,
        is_truncated=trunc_cal,
        scale_model=scale_model,
        alpha=0.10,
    )

    exp_cfg = load_experiments_config()
    aci = OnlineACIEngine(
        scale_model=scale_model,
        score_bank=m3_cal.score_bank,
        alpha_target=exp_cfg.uncertainty.alpha,
        gamma=exp_cfg.uncertainty.aci_gamma,
        alpha_min=exp_cfg.uncertainty.alpha_min,
        alpha_max=exp_cfg.uncertainty.alpha_max,
        feedback_mode="supervised_gt",
    )

    # Stream 50 clean frames (1x) followed by 250 shifted frames (3x noise!)
    cov_static_post: list[float] = []
    cov_aci_post: list[float] = []
    total_elapsed_s = 0.0

    for t in range(300):
        mult = 1.0 if t < 50 else 3.0
        xp_f, yp_f, xg_f, yg_f, trunc_f = _generate_heteroskedastic_split(
            rng, 5, noise_multiplier=mult
        )
        dx_f = xg_f - xp_f
        dy_f = yg_f - yp_f

        # Static M3 baseline
        rx_s, ry_s, _, _ = predict_uncertainty_radii_batch(
            yp_f, params=m3_cal, is_truncated=trunc_f
        )
        in_static = ((dx_f / rx_s) ** 2 + (dy_f / ry_s) ** 2) <= 1.0

        # Online ACI (M4)
        t0 = time.perf_counter()
        rx_a, ry_a, _, _ = aci.predict_radii_batch(yp_f, is_truncated=trunc_f)
        samples = [
            ACIFeedbackSample(
                dx_m=float(dx_f[i]),
                dy_m=float(dy_f[i]),
                r_x_m=float(rx_a[i]),
                r_y_m=float(ry_a[i]),
            )
            for i in range(5)
        ]
        aci.update_frame(samples)
        total_elapsed_s += time.perf_counter() - t0

        in_aci = ((dx_f / rx_a) ** 2 + (dy_f / ry_a) ** 2) <= 1.0
        if t >= 150:  # Post-adaptation steady regime
            cov_static_post.append(float(np.mean(in_static)))
            cov_aci_post.append(float(np.mean(in_aci)))

    # Static M3 collapses under 3x shift; ACI adapts alpha_t down and restores coverage
    assert float(np.mean(cov_static_post)) < 0.35
    assert float(np.mean(cov_aci_post)) >= 0.78
    assert aci.alpha_t < 0.05

    # Verify M4 latency is well below 1.0 ms/frame per Spec 03 header
    ms_per_frame = (total_elapsed_s / 300.0) * 1000.0
    assert ms_per_frame < 1.0
