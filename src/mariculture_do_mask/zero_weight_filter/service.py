"""Zero-contribution masking and offset-safe scaling for mariculture buoy data."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Sequence

from mariculture_do_mask.aquaculture_wal.contracts import CalibrationRuleSet
from mariculture_do_mask.buoy_probe_intake.contracts import NormalizedBuoySample

from .contracts import (
    FilteredBatchSummary,
    FilteredBuoyVector,
    MetricMomentStats,
    ZeroWeightFilterError,
)


def _is_usable(sample: NormalizedBuoySample) -> bool:
    return (
        sample.slot_active
        and math.isfinite(sample.weight)
        and sample.weight > 0.0
        and math.isfinite(sample.dissolved_oxygen)
        and math.isfinite(sample.salinity)
        and math.isfinite(sample.current_speed)
    )


def _compute_weighted_moments(
    pairs: Sequence[tuple[float, float]],
    variance_eps: float,
) -> MetricMomentStats:
    """Compute weighted mean and variance stably via anchor-shifted Decimal sums."""
    if not pairs:
        return MetricMomentStats(
            active_count=0,
            total_weight=0.0,
            mean=0.0,
            variance=0.0,
            std_safe=math.sqrt(variance_eps),
            constant_channel=True,
        )

    with localcontext() as ctx:
        ctx.prec = 42
        anchor = Decimal(repr(pairs[0][0]))
        sum_w = Decimal("0")
        sum_wd = Decimal("0")
        sum_wd2 = Decimal("0")
        for val, w in pairs:
            dw = Decimal(repr(w))
            diff = Decimal(repr(val)) - anchor
            sum_w += dw
            sum_wd += dw * diff
            sum_wd2 += dw * diff * diff

        if sum_w <= Decimal("0"):
            return MetricMomentStats(
                active_count=0,
                total_weight=0.0,
                mean=0.0,
                variance=0.0,
                std_safe=math.sqrt(variance_eps),
                constant_channel=True,
            )

        mean_shift = sum_wd / sum_w
        mean_dec = anchor + mean_shift
        var_dec = (sum_wd2 / sum_w) - (mean_shift * mean_shift)
        if var_dec < Decimal("0"):
            var_dec = Decimal("0")

        mean_f = float(mean_dec)
        var_f = float(var_dec)
        total_w = float(sum_w)

    std_safe = math.sqrt(var_f + variance_eps)
    constant_channel = var_f <= 1e-18
    return MetricMomentStats(
        active_count=len(pairs),
        total_weight=total_w,
        mean=mean_f,
        variance=var_f,
        std_safe=std_safe,
        constant_channel=constant_channel,
    )


class ZeroWeightFilterService:
    """Masks unmoored/zero-weight/biofouled buoys and scales active DO readings."""

    def filter_and_scale(
        self,
        samples: Sequence[NormalizedBuoySample],
        rule: CalibrationRuleSet,
    ) -> FilteredBatchSummary:
        """Apply strict zero-masking and compute offset-safe scaled vectors."""
        if rule.variance_eps <= 0.0 or not math.isfinite(rule.variance_eps):
            raise ZeroWeightFilterError("rule.variance_eps must be finite and positive")

        ordered = sorted(samples, key=lambda s: s.canonical_key)
        active_samples: list[NormalizedBuoySample] = []
        masked_count = 0

        for item in ordered:
            if _is_usable(item):
                active_samples.append(item)
            else:
                masked_count += 1

        do_pairs = [(s.dissolved_oxygen, s.weight) for s in active_samples]
        sal_pairs = [(s.salinity, s.weight) for s in active_samples]
        cur_pairs = [(s.current_speed, s.weight) for s in active_samples]

        do_stats = _compute_weighted_moments(do_pairs, rule.variance_eps)
        sal_stats = _compute_weighted_moments(sal_pairs, rule.variance_eps)
        cur_stats = _compute_weighted_moments(cur_pairs, rule.variance_eps)

        empty_degraded = do_stats.active_count == 0 or do_stats.total_weight <= 0.0
        vectors: list[FilteredBuoyVector] = []

        for item in ordered:
            if not _is_usable(item):
                vectors.append(
                    FilteredBuoyVector(
                        cage_id=item.cage_id,
                        buoy_id=item.buoy_id,
                        observed_utc=item.observed_utc,
                        tidal_epoch=item.tidal_epoch,
                        seq_no=item.seq_no,
                        weight=0.0,
                        active_mask=0.0,
                        do_centered=0.0,
                        salinity_delta=0.0,
                        current_delta=0.0,
                        do_zscore=0.0,
                        raw_do=0.0,
                        raw_salinity=0.0,
                        raw_current=0.0,
                        exclusion_reason=item.exclusion_reason or "masked_inactive",
                    )
                )
                continue

            clamped_do = min(max(item.dissolved_oxygen, rule.do_floor_mg_l), rule.do_ceiling_mg_l)
            do_centered = item.dissolved_oxygen - do_stats.mean
            do_zscore = 0.0 if do_stats.constant_channel else (do_centered / do_stats.std_safe)
            sal_delta = item.salinity - rule.salinity_ref_psu
            cur_delta = item.current_speed - rule.current_ref_mps

            vectors.append(
                FilteredBuoyVector(
                    cage_id=item.cage_id,
                    buoy_id=item.buoy_id,
                    observed_utc=item.observed_utc,
                    tidal_epoch=item.tidal_epoch,
                    seq_no=item.seq_no,
                    weight=item.weight,
                    active_mask=1.0,
                    do_centered=clamped_do - rule.do_floor_mg_l,
                    salinity_delta=sal_delta,
                    current_delta=cur_delta,
                    do_zscore=do_zscore,
                    raw_do=item.dissolved_oxygen,
                    raw_salinity=item.salinity,
                    raw_current=item.current_speed,
                    exclusion_reason="",
                )
            )

        return FilteredBatchSummary(
            rule_version=rule.version,
            rule_digest=rule.rule_digest,
            fence_epoch=rule.fence_epoch,
            active_count=do_stats.active_count,
            masked_count=masked_count,
            total_weight=do_stats.total_weight,
            empty_degraded=empty_degraded,
            do_stats=do_stats,
            salinity_stats=sal_stats,
            current_stats=cur_stats,
            vectors=tuple(vectors),
        )

    def summarize_cages(
        self,
        summary: FilteredBatchSummary,
    ) -> dict[str, dict[str, float]]:
        """Group active vector statistics per cage with strict zero-mask exclusion."""
        grouped: dict[str, list[FilteredBuoyVector]] = {}
        for vec in summary.vectors:
            if vec.active_mask <= 0.0 or vec.weight <= 0.0:
                continue
            grouped.setdefault(vec.cage_id, []).append(vec)

        out: dict[str, dict[str, float]] = {}
        for cage_id in sorted(grouped):
            items = grouped[cage_id]
            w_sum = sum(v.weight for v in items)
            if w_sum <= 0.0:
                continue
            mean_do = sum(v.weight * v.raw_do for v in items) / w_sum
            mean_sal = sum(v.weight * v.salinity_delta for v in items) / w_sum
            mean_cur = sum(v.weight * v.current_delta for v in items) / w_sum
            out[cage_id] = {
                "active_buoys": float(len(items)),
                "total_weight": float(w_sum),
                "weighted_do": float(mean_do),
                "salinity_delta": float(mean_sal),
                "current_delta": float(mean_cur),
            }
        return out
