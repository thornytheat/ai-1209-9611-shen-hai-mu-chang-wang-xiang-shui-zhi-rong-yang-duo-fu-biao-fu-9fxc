"""Deterministic cross-cage oxygen-flux feature folding and shard merge."""

from .contracts import (
    CageAccumulatorRecord,
    CageFluxFold,
    OxygenFoldError,
    OxygenFoldResult,
)
from .service import OxygenCageFoldService

__all__ = [
    "CageAccumulatorRecord",
    "CageFluxFold",
    "OxygenCageFoldService",
    "OxygenFoldError",
    "OxygenFoldResult",
]
