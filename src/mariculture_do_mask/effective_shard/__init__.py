"""Compatibility alias for :mod:`mariculture_do_mask.effective_shard_reconcile`.

The canonical implementation lives in ``effective_shard_reconcile``; this
package re-exports its public surface so integrations written against the
"effective shard" naming resolve to the same code and state machine.
"""

from mariculture_do_mask.effective_shard_reconcile.contracts import (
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
from mariculture_do_mask.effective_shard_reconcile.service import EffectiveShardReconciler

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
