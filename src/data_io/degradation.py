"""In-memory deterministic synthetic weather degradation via Albumentations.

Implements Stage 3 M3.2 synthetic weather shift generation purely in RAM:
- ``clean``: Original frame without pixel modification.
- ``rain``: ``RandomRain(drop_length=20, drop_width=1, brightness_coefficient=0.85, blur_value=3)``.
- ``fog``: ``RandomFog(fog_coef_range=(0.35, 0.50), alpha_coef=0.12)``.
- ``night``: ``RandomBrightnessContrast(brightness_limit=(-0.55, -0.45), ...)`` + ``ISONoise``.

Zero SSD overhead: degraded frames are never written to disk (System Invariant #7).
"""

from __future__ import annotations

from typing import Final, cast

import albumentations as A
import cv2
import numpy as np
import numpy.typing as npt

from src.contracts import DEFAULT_SEED, VALID_WEATHERS, WeatherScenario
from src.exceptions import SchemaValidationError

_MAX_UINT32_SEED: Final[int] = 2**32 - 1


def _validate_weather(weather: object) -> WeatherScenario:
    if not isinstance(weather, str) or weather not in VALID_WEATHERS:
        raise SchemaValidationError(
            f"Invalid weather scenario {weather!r}. Expected one of {sorted(VALID_WEATHERS)}."
        )
    return cast(WeatherScenario, weather)


def _validate_seed(seed: object) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise SchemaValidationError(f"'seed' must be an integer, got {seed!r}.")
    if not (0 <= seed <= _MAX_UINT32_SEED):
        raise SchemaValidationError(f"'seed' must be in [0, {_MAX_UINT32_SEED}], got {seed}.")
    return seed


def _validate_rgb_or_bgr_image(image: object, label: str) -> npt.NDArray[np.uint8]:
    if not isinstance(image, np.ndarray):
        raise SchemaValidationError(f"'{label}' must be a numpy.ndarray, got {type(image)}.")
    if image.ndim != 3 or image.shape[2] != 3 or image.shape[0] <= 0 or image.shape[1] <= 0:
        raise SchemaValidationError(
            f"'{label}' must have shape (H, W, 3) with H, W > 0, got {image.shape}."
        )
    if image.dtype != np.uint8:
        raise SchemaValidationError(
            f"'{label}' must have dtype uint8, got {image.dtype}."
        )
    return image


def build_weather_transform(
    weather: WeatherScenario,
    *,
    seed: int = DEFAULT_SEED,
    night_brightness_by_max: bool = False,
) -> A.Compose | None:
    """Build a deterministic in-memory Albumentations pipeline for ``weather``.

    Returns ``None`` for ``"clean"`` (no pixel modification).
    """
    valid_weather = _validate_weather(weather)
    valid_seed = _validate_seed(seed)

    if valid_weather == "clean":
        return None
    if valid_weather == "rain":
        return A.Compose(
            [
                A.RandomRain(
                    drop_length=20,
                    drop_width=1,
                    brightness_coefficient=0.85,
                    blur_value=3,
                    p=1.0,
                )
            ],
            seed=valid_seed,
        )
    if valid_weather == "fog":
        return A.Compose(
            [
                A.RandomFog(
                    fog_coef_range=(0.35, 0.50),
                    alpha_coef=0.12,
                    p=1.0,
                )
            ],
            seed=valid_seed,
        )
    return A.Compose(
        [
            A.RandomBrightnessContrast(
                brightness_limit=(-0.55, -0.45),
                contrast_limit=(-0.15, 0.05),
                brightness_by_max=night_brightness_by_max,
                p=1.0,
            ),
            A.ISONoise(
                color_shift=(0.01, 0.04),
                intensity=(0.2, 0.4),
                p=1.0,
            ),
        ],
        seed=valid_seed,
    )


class WeatherDegrader:
    """Stateful deterministic in-memory weather degrader for streaming video frames."""

    def __init__(
        self,
        weather: WeatherScenario,
        *,
        seed: int = DEFAULT_SEED,
        night_brightness_by_max: bool = False,
    ) -> None:
        self.weather: WeatherScenario = _validate_weather(weather)
        self.seed: int = _validate_seed(seed)
        self.night_brightness_by_max: bool = bool(night_brightness_by_max)
        self._pipeline: A.Compose | None = build_weather_transform(
            self.weather,
            seed=self.seed,
            night_brightness_by_max=self.night_brightness_by_max,
        )

    def reset(self, seed: int | None = None) -> None:
        """Reset internal Albumentations PRNG state for reproducible sequence replay."""
        if seed is not None:
            self.seed = _validate_seed(seed)
        self._pipeline = build_weather_transform(
            self.weather,
            seed=self.seed,
            night_brightness_by_max=self.night_brightness_by_max,
        )

    def apply_rgb(self, image_rgb: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
        """Apply synthetic weather degradation to an ``(H, W, 3) uint8`` RGB array in RAM."""
        valid = _validate_rgb_or_bgr_image(image_rgb, "image_rgb")
        if self._pipeline is None:
            return np.ascontiguousarray(valid.copy(), dtype=np.uint8)
        transformed = self._pipeline(image=valid)["image"]
        return np.ascontiguousarray(transformed, dtype=np.uint8)

    def apply_bgr(self, image_bgr: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
        """Apply synthetic weather degradation to an OpenCV BGR array without disk I/O."""
        valid = _validate_rgb_or_bgr_image(image_bgr, "image_bgr")
        if self._pipeline is None:
            return np.ascontiguousarray(valid.copy(), dtype=np.uint8)
        rgb = cv2.cvtColor(valid, cv2.COLOR_BGR2RGB)
        degraded_rgb = self.apply_rgb(np.ascontiguousarray(rgb, dtype=np.uint8))
        bgr_out = cv2.cvtColor(degraded_rgb, cv2.COLOR_RGB2BGR)
        return np.ascontiguousarray(bgr_out, dtype=np.uint8)


def degrade_rgb_frame(
    image_rgb: npt.NDArray[np.uint8],
    weather: WeatherScenario,
    *,
    seed: int = DEFAULT_SEED,
    night_brightness_by_max: bool = False,
) -> npt.NDArray[np.uint8]:
    """Deterministically degrade one RGB frame in RAM using ``weather`` and ``seed``."""
    return WeatherDegrader(
        weather,
        seed=seed,
        night_brightness_by_max=night_brightness_by_max,
    ).apply_rgb(image_rgb)


def degrade_bgr_frame(
    image_bgr: npt.NDArray[np.uint8],
    weather: WeatherScenario,
    *,
    seed: int = DEFAULT_SEED,
    night_brightness_by_max: bool = False,
) -> npt.NDArray[np.uint8]:
    """Deterministically degrade one OpenCV BGR frame in RAM using ``weather`` and ``seed``."""
    return WeatherDegrader(
        weather,
        seed=seed,
        night_brightness_by_max=night_brightness_by_max,
    ).apply_bgr(image_bgr)


__all__ = [
    "WeatherDegrader",
    "build_weather_transform",
    "degrade_bgr_frame",
    "degrade_rgb_frame",
]
