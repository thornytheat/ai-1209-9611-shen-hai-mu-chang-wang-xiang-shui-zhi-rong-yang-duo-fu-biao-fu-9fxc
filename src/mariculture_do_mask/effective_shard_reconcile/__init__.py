"""Effective-shard reconciliation: boundary versioning, idempotent backfill, and catch-up SLA.

Public entry points:

* :class:`EffectiveShardReconciler` -- atomic retract/backfill state machine,
  effective-caliber fold/warning replay, per-cage cache and catch-up probe.
* :class:`BoundaryDecision`, :class:`CageEffectiveView`,
  :class:`RegionEffectiveView`, :class:`ReconciliationReport`,
  :class:`CatchUpReport` -- frozen contracts.
* Scope and SLA constants.
"""

from .contracts import (
    CATCH_UP_ITEM_BUDGET,
    CATCH_UP_MEMORY_BUDGET_BYTES,
    CATCH_UP_TIME_BUDGET_SECONDS,
    EVENT_BACKFILL,
    EVENT_INGEST,
    EVENT_RECONCILE,
    EVENT_RETRACT,
    SCOPE_CAGE,
    SCOPE_REGION,
    BoundaryDecision,
    CageEffectiveView,
    CatchUpReport,
    BloomWarning,
    EffectiveReconcileError,
    ReconciliationReport,
    RegionEffectiveView,
)
from .service import EffectiveShardReconciler

__all__ = [
    "CATCH_UP_ITEM_BUDGET",
    "CATCH_UP_MEMORY_BUDGET_BYTES",
    "CATCH_UP_TIME_BUDGET_SECONDS",
    "EVENT_BACKFILL",
    "EVENT_INGEST",
    "EVENT_RECONCILE",
    "EVENT_RETRACT",
    "SCOPE_CAGE",
    "SCOPE_REGION",
    "BoundaryDecision",
    "CageEffectiveView",
    "CatchUpReport",
    "BloomWarning",
    "EffectiveReconcileError",
    "EffectiveShardReconciler",
    "ReconciliationReport",
    "RegionEffectiveView",
]
