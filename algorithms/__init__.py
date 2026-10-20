"""Texture-smoothing algorithms (Assignment 1).

Three methods, all covered by lecture W3 "Texture smoothing":
    * Rolling Guidance Filter  (ECCV 2014)
    * Relative Total Variation (SIGGRAPH Asia 2012)
    * Region Covariance        (SIGGRAPH Asia 2013)
"""

from algorithms.registry import (  # noqa: F401
    ALGORITHMS,
    PRESET_NAMES,
    Algorithm,
    Param,
    algorithm_choices,
    get_algorithm,
)

__all__ = [
    "ALGORITHMS", "PRESET_NAMES", "Algorithm", "Param",
    "algorithm_choices", "get_algorithm",
]