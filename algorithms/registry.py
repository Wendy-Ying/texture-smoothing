"""Algorithm registry.

Everything the UI needs to know about an algorithm (display name, reference,
tunable parameters, presets) lives here, so a new method can be added by
writing one function in ``algorithms/`` and one entry in ``ALGORITHMS`` -- the
Gradio UI and the batch scripts pick it up automatically.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from algorithms.region_covariance import region_covariance_filter
from algorithms.rolling_guidance import rolling_guidance_filter
from algorithms.rtv import relative_total_variation


@dataclass(frozen=True)
class Param:
    """One tunable knob (numeric slider or categorical choice)."""

    key: str
    label: str
    default: float | str
    minimum: float = 0.0
    maximum: float = 1.0
    step: float = 0.01
    integer: bool = False
    log: bool = False
    choices: tuple[str, ...] | None = None
    help: str = ""

    @property
    def is_choice(self) -> bool:
        return self.choices is not None


@dataclass(frozen=True)
class Algorithm:
    key: str
    name: str
    reference: str
    description: str
    fn: Callable[..., np.ndarray]
    params: tuple[Param, ...] = field(default_factory=tuple)
    presets: dict[str, dict] = field(default_factory=dict)

    def defaults(self) -> dict:
        return {p.key: p.default for p in self.params}

    def resolve(self, preset: str | None = None, **overrides) -> dict:
        """Preset values, then explicit overrides, then defaults."""
        values = self.defaults()
        if preset and preset in self.presets:
            values.update(self.presets[preset])
        values.update({k: v for k, v in overrides.items() if v is not None})
        return values

    def run(self, img: np.ndarray, **params) -> np.ndarray:
        valid = {p.key for p in self.params}
        return self.fn(img, **{k: v for k, v in params.items() if k in valid})


# --------------------------------------------------------------------------- #
# the three texture-smoothing algorithms of Assignment 1
# --------------------------------------------------------------------------- #
ALGORITHMS: dict[str, Algorithm] = {
    "rgf": Algorithm(
        key="rgf",
        name="Rolling Guidance Filter (RGF)",
        reference="Zhang et al., Rolling Guidance Filter, ECCV 2014 (W3 slides 122-159)",
        description=(
            "Gaussian pre-filtering kills small structures, then a joint bilateral "
            "filter is rolled with the previous output as guidance to recover the "
            "large structures that survived."
        ),
        fn=rolling_guidance_filter,
        params=(
            Param("sigma_s", "spatial sigma (sigma_s)", 3.0, 1.0, 10.0, 0.5,
                  help="scale of the structures that are removed; set it to the "
                       "texture scale, structures smaller than sigma_s disappear"),
            Param("sigma_r", "range sigma (sigma_r)", 0.1, 0.01, 0.4, 0.01,
                  help="range weight of the joint bilateral filter"),
            Param("n_iter", "rolling iterations", 4, 1, 8, 1, integer=True),
        ),
        # presets tuned by scripts/tune_params.py (iso-removal, see results/tuning)
        presets={
            "light": dict(sigma_s=3.0, sigma_r=0.05, n_iter=4),
            "medium": dict(sigma_s=3.0, sigma_r=0.10, n_iter=4),
            "strong": dict(sigma_s=4.0, sigma_r=0.20, n_iter=4),
        },
    ),
    "rtv": Algorithm(
        key="rtv",
        name="Relative Total Variation (RTV)",
        reference="Xu et al., Structure Extraction from Texture via RTV, SIGGRAPH Asia 2012 (W3 slides 10-79)",
        description=(
            "Global optimisation that separates window total variation from window "
            "inherent variation; texture has a high ratio, structure a low one."
        ),
        fn=relative_total_variation,
        params=(
            Param("lam", "smoothing strength (lambda)", 8e-4, 1e-4, 0.02, 1e-4,
                  help="image dependent: increase until the texture disappears, "
                       "then back off as soon as structures start to fade"),
            Param("sigma", "window sigma", 2.0, 1.0, 7.0, 0.5,
                  help="size of the region R(p) used for D and K"),
            Param("n_iter", "IRLS iterations", 4, 1, 8, 1, integer=True),
        ),
        presets={
            "light": dict(lam=3e-4, sigma=3.0, n_iter=4),
            "medium": dict(lam=8e-4, sigma=2.0, n_iter=4),
            "strong": dict(lam=2e-3, sigma=3.0, n_iter=4),
        },
    ),
    "rc": Algorithm(
        key="rc",
        name="Region Covariance (RC)",
        reference="Karacan et al., Structure-Preserving Image Smoothing via Region Covariances, SIGGRAPH Asia 2013 (W3 slides 80-121)",
        description=(
            "Every pixel is described by the covariance of a 7-D feature patch "
            "(intensity, 1st/2nd derivatives, coordinates); a non-local filter then "
            "averages pixels whose descriptors agree."
        ),
        fn=region_covariance_filter,
        params=(
            Param("model", "similarity model", "sigma_points",
                  choices=("sigma_points", "mahalanobis"),
                  help="sigma_points = Model 1, mahalanobis = Model 2"),
            Param("patch_size", "patch size k", 11, 3, 21, 2, integer=True),
            Param("search_radius", "search radius r", 8, 4, 24, 1, integer=True),
            Param("sigma", "similarity sigma", 0.05, 0.02, 0.6, 0.01,
                  help="standard deviation of the Gaussian on the descriptor "
                       "distance: larger = more neighbours contribute"),
            Param("stride", "neighbourhood stride", 2, 1, 4, 1, integer=True,
                  help="sub-sample N(p, r): 1 = exact but ~4x slower than 2"),
        ),
        presets={
            "light": dict(model="sigma_points", patch_size=9, search_radius=8, sigma=0.05, stride=2),
            "medium": dict(model="sigma_points", patch_size=11, search_radius=8, sigma=0.05, stride=2),
            "strong": dict(model="sigma_points", patch_size=7, search_radius=8, sigma=0.15, stride=2),
        },
    ),
}

#: Classical filters used as *reference points* in the report / figures.  They are
#: not part of the three algorithms that the assignment asks for.
PRESET_NAMES = ("light", "medium", "strong")


def get_algorithm(key: str) -> Algorithm:
    if key in ALGORITHMS:
        return ALGORITHMS[key]
    raise KeyError(f"unknown algorithm {key!r}; available: {list(ALGORITHMS)}")


def algorithm_choices() -> list[tuple[str, str]]:
    """``(label, key)`` pairs for a Gradio radio button."""
    return [(a.name, a.key) for a in ALGORITHMS.values()]