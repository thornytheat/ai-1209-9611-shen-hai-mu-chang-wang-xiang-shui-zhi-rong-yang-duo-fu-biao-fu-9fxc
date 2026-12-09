"""Deterministic cross-cage oxygen-flux folding using high-precision accumulators."""

from __future__ import annotations

from decimal import Decimal, localcontext
import hashlib
import json
import math
from typing import Iterable, Mapping, Sequence

from mariculture_do_mask.zero_weight_filter.contracts import (
    FilteredBatchSummary,
    FilteredBuoyVector,
)

from .contracts import (
    CageAccumulatorRecord,
    CageFluxFold,
    OxygenFoldError,
    OxygenFoldResult,
)

_FOLD_PREC = 48


def _dec(value: float | str) -> Decimal:
    return Decimal(value) if isinstance(value, str) else Decimal(repr(float(value)))


def _flux_component(vec: FilteredBuoyVector) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = _FOLD_PREC
        do_c = _dec(vec.do_centered)
        cur_d = _dec(vec.current_delta)
        sal_d = _dec(vec.salinity_delta)
        return do_c * (Decimal("1") + Decimal("0.1") * cur_d - Decimal("0.02") * sal_d)


def _summarize_accumulator(acc: CageAccumulatorRecord, variance_eps: float = 1e-12) -> CageFluxFold:
    with localcontext() as ctx:
        ctx.prec = _FOLD_PREC
        sum_w = _dec(acc.sum_weight_dec)
        if acc.active_count <= 0 or sum_w <= Decimal("0"):
            return CageFluxFold(
                cage_id=acc.cage_id,
                active_count=0,
                masked_count=acc.masked_count,
                total_weight=0.0,
                weighted_do_mean=0.0,
                weighted_do_variance=0.0,
                weighted_salinity_delta=0.0,
                weighted_current_delta=0.0,
                weighted_oxygen_flux=0.0,
            )
        mean_do = _dec(acc.sum_do_dec) / sum_w
        mean_do_sq = _dec(acc.sum_do_sq_dec) / sum_w
        var_do = mean_do_sq - (mean_do * mean_do)
        if var_do < Decimal("0"):
            var_do = Decimal("0")
        mean_sal = _dec(acc.sum_sal_delta_dec) / sum_w
        mean_cur = _dec(acc.sum_cur_delta_dec) / sum_w
        mean_flux = _dec(acc.sum_flux_dec) / sum_w
        return CageFluxFold(
            cage_id=acc.cage_id,
            active_count=acc.active_count,
            masked_count=acc.masked_count,
            total_weight=float(sum_w),
            weighted_do_mean=float(mean_do),
            weighted_do_variance=float(var_do + _dec(variance_eps) if var_do > 0 else Decimal("0")),
            weighted_salinity_delta=float(mean_sal),
            weighted_current_delta=float(mean_cur),
            weighted_oxygen_flux=float(mean_flux),
        )


def _compute_fold_digest(
    rule_version: int,
    rule_digest: str,
    fence_epoch: int,
    accumulators: Sequence[CageAccumulatorRecord],
) -> str:
    payload = {
        "rule_version": rule_version,
        "rule_digest": rule_digest,
        "fence_epoch": fence_epoch,
        "accumulators": [
            {
                "cage_id": a.cage_id,
                "active_count": a.active_count,
                "masked_count": a.masked_count,
                "sum_weight_dec": a.sum_weight_dec,
                "sum_do_dec": a.sum_do_dec,
                "sum_do_sq_dec": a.sum_do_sq_dec,
                "sum_sal_delta_dec": a.sum_sal_delta_dec,
                "sum_cur_delta_dec": a.sum_cur_delta_dec,
                "sum_flux_dec": a.sum_flux_dec,
            }
            for a in sorted(accumulators, key=lambda item: item.cage_id)
        ],
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:20]


class OxygenCageFoldService:
    """Folds filtered buoy vectors into deterministic cross-cage flux statistics."""

    def fold_vectors(
        self,
        vectors: Sequence[FilteredBuoyVector],
        rule_version: int,
        rule_digest: str,
        fence_epoch: int,
    ) -> OxygenFoldResult:
        """Fold a sequence of filtered vectors deterministically in canonical order."""
        ordered = sorted(vectors, key=lambda v: v.canonical_key)
        buckets: dict[str, dict[str, object]] = {}

        with localcontext() as ctx:
            ctx.prec = _FOLD_PREC
            for vec in ordered:
                entry = buckets.setdefault(
                    vec.cage_id,
                    {
                        "active": 0,
                        "masked": 0,
                        "w": Decimal("0"),
                        "do": Decimal("0"),
                        "do_sq": Decimal("0"),
                        "sal": Decimal("0"),
                        "cur": Decimal("0"),
                        "flux": Decimal("0"),
                    },
                )
                if vec.active_mask <= 0.0 or vec.weight <= 0.0 or not math.isfinite(vec.weight):
                    entry["masked"] = int(entry["masked"]) + 1
                    continue

                w = _dec(vec.weight)
                raw_do = _dec(vec.raw_do)
                sal_d = _dec(vec.salinity_delta)
                cur_d = _dec(vec.current_delta)
                flux = _flux_component(vec)

                entry["active"] = int(entry["active"]) + 1
                entry["w"] = entry["w"] + w  # type: ignore[operator]
                entry["do"] = entry["do"] + (w * raw_do)  # type: ignore[operator]
                entry["do_sq"] = entry["do_sq"] + (w * raw_do * raw_do)  # type: ignore[operator]
                entry["sal"] = entry["sal"] + (w * sal_d)  # type: ignore[operator]
                entry["cur"] = entry["cur"] + (w * cur_d)  # type: ignore[operator]
                entry["flux"] = entry["flux"] + (w * flux)  # type: ignore[operator]

        records = [
            CageAccumulatorRecord(
                cage_id=cage_id,
                active_count=int(data["active"]),
                masked_count=int(data["masked"]),
                sum_weight_dec=str(data["w"]),
                sum_do_dec=str(data["do"]),
                sum_do_sq_dec=str(data["do_sq"]),
                sum_sal_delta_dec=str(data["sal"]),
                sum_cur_delta_dec=str(data["cur"]),
                sum_flux_dec=str(data["flux"]),
            )
            for cage_id, data in sorted(buckets.items())
        ]
        return self._build_result(records, rule_version, rule_digest, fence_epoch)

    def fold_summary(self, summary: FilteredBatchSummary) -> OxygenFoldResult:
        """Convenience wrapper to fold directly from a FilteredBatchSummary."""
        return self.fold_vectors(
            summary.vectors,
            rule_version=summary.rule_version,
            rule_digest=summary.rule_digest,
            fence_epoch=summary.fence_epoch,
        )

    def merge_folds(
        self,
        folds: Iterable[OxygenFoldResult],
        expected_version: int | None = None,
        expected_digest: str | None = None,
        expected_epoch: int | None = None,
    ) -> OxygenFoldResult:
        """Associatively merge multiple micro-batch or shard folds into one result."""
        fold_list = list(folds)
        if not fold_list:
            if expected_version is None or expected_digest is None or expected_epoch is None:
                raise OxygenFoldError("cannot merge empty fold list without version metadata")
            return self._build_result([], expected_version, expected_digest, expected_epoch)

        ref_ver = expected_version if expected_version is not None else fold_list[0].rule_version
        ref_dig = expected_digest if expected_digest is not None else fold_list[0].rule_digest
        ref_ep = expected_epoch if expected_epoch is not None else fold_list[0].fence_epoch

        merged: dict[str, dict[str, object]] = {}
        with localcontext() as ctx:
            ctx.prec = _FOLD_PREC
            for fold in fold_list:
                if (
                    fold.rule_version != ref_ver
                    or fold.rule_digest != ref_dig
                    or fold.fence_epoch != ref_ep
                ):
                    raise OxygenFoldError(
                        f"cannot merge folds across calibration epochs: "
                        f"({fold.rule_version}, {fold.fence_epoch}) != ({ref_ver}, {ref_ep})"
                    )
                for acc in fold.accumulators:
                    slot = merged.setdefault(
                        acc.cage_id,
                        {
                            "active": 0,
                            "masked": 0,
                            "w": Decimal("0"),
                            "do": Decimal("0"),
                            "do_sq": Decimal("0"),
                            "sal": Decimal("0"),
                            "cur": Decimal("0"),
                            "flux": Decimal("0"),
                        },
                    )
                    slot["active"] = int(slot["active"]) + acc.active_count
                    slot["masked"] = int(slot["masked"]) + acc.masked_count
                    slot["w"] = slot["w"] + _dec(acc.sum_weight_dec)  # type: ignore[operator]
                    slot["do"] = slot["do"] + _dec(acc.sum_do_dec)  # type: ignore[operator]
                    slot["do_sq"] = slot["do_sq"] + _dec(acc.sum_do_sq_dec)  # type: ignore[operator]
                    slot["sal"] = slot["sal"] + _dec(acc.sum_sal_delta_dec)  # type: ignore[operator]
                    slot["cur"] = slot["cur"] + _dec(acc.sum_cur_delta_dec)  # type: ignore[operator]
                    slot["flux"] = slot["flux"] + _dec(acc.sum_flux_dec)  # type: ignore[operator]

        records = [
            CageAccumulatorRecord(
                cage_id=cage_id,
                active_count=int(data["active"]),
                masked_count=int(data["masked"]),
                sum_weight_dec=str(data["w"]),
                sum_do_dec=str(data["do"]),
                sum_do_sq_dec=str(data["do_sq"]),
                sum_sal_delta_dec=str(data["sal"]),
                sum_cur_delta_dec=str(data["cur"]),
                sum_flux_dec=str(data["flux"]),
            )
            for cage_id, data in sorted(merged.items())
        ]
        return self._build_result(records, ref_ver, ref_dig, ref_ep)

    def fold_from_payload(self, payload: Mapping[str, object]) -> OxygenFoldResult:
        """Reconstruct an OxygenFoldResult from a persisted WAL payload dict."""
        acc_list = []
        for item in payload.get("accumulators", []):  # type: ignore[union-attr]
            acc_list.append(
                CageAccumulatorRecord(
                    cage_id=str(item["cage_id"]),
                    active_count=int(item["active_count"]),
                    masked_count=int(item["masked_count"]),
                    sum_weight_dec=str(item["sum_weight_dec"]),
                    sum_do_dec=str(item["sum_do_dec"]),
                    sum_do_sq_dec=str(item["sum_do_sq_dec"]),
                    sum_sal_delta_dec=str(item["sum_sal_delta_dec"]),
                    sum_cur_delta_dec=str(item["sum_cur_delta_dec"]),
                    sum_flux_dec=str(item["sum_flux_dec"]),
                )
            )
        return self._build_result(
            acc_list,
            rule_version=int(payload["rule_version"]),  # type: ignore[arg-type]
            rule_digest=str(payload["rule_digest"]),
            fence_epoch=int(payload["fence_epoch"]),  # type: ignore[arg-type]
        )

    def fold_from_accumulators(
        self,
        accumulators: Sequence[CageAccumulatorRecord],
        rule_version: int,
        rule_digest: str,
        fence_epoch: int,
    ) -> OxygenFoldResult:
        """Build a fold result directly from cage accumulator records.

        Used by cage-scoped reconciliation to recompute one cage's effective
        caliber from the matching accumulator slices of all effective shards.
        """
        return self._build_result(accumulators, rule_version, rule_digest, fence_epoch)

    def _build_result(
        self,
        records: Sequence[CageAccumulatorRecord],
        rule_version: int,
        rule_digest: str,
        fence_epoch: int,
    ) -> OxygenFoldResult:
        sorted_records = tuple(sorted(records, key=lambda r: r.cage_id))
        cage_folds = tuple(_summarize_accumulator(rec) for rec in sorted_records)

        with localcontext() as ctx:
            ctx.prec = _FOLD_PREC
            tot_active = sum(r.active_count for r in sorted_records)
            tot_masked = sum(r.masked_count for r in sorted_records)
            tot_w = sum((_dec(r.sum_weight_dec) for r in sorted_records), Decimal("0"))
            tot_do = sum((_dec(r.sum_do_dec) for r in sorted_records), Decimal("0"))
            tot_do_sq = sum((_dec(r.sum_do_sq_dec) for r in sorted_records), Decimal("0"))
            tot_sal = sum((_dec(r.sum_sal_delta_dec) for r in sorted_records), Decimal("0"))
            tot_cur = sum((_dec(r.sum_cur_delta_dec) for r in sorted_records), Decimal("0"))
            tot_flux = sum((_dec(r.sum_flux_dec) for r in sorted_records), Decimal("0"))

            empty_degraded = tot_active <= 0 or tot_w <= Decimal("0")
            if empty_degraded:
                g_do = g_var = g_sal = g_cur = g_flux = 0.0
            else:
                mean_do = tot_do / tot_w
                var_do = (tot_do_sq / tot_w) - (mean_do * mean_do)
                if var_do < Decimal("0"):
                    var_do = Decimal("0")
                g_do = float(mean_do)
                g_var = float(var_do)
                g_sal = float(tot_sal / tot_w)
                g_cur = float(tot_cur / tot_w)
                g_flux = float(tot_flux / tot_w)

        digest = _compute_fold_digest(rule_version, rule_digest, fence_epoch, sorted_records)
        return OxygenFoldResult(
            rule_version=rule_version,
            rule_digest=rule_digest,
            fence_epoch=fence_epoch,
            active_count=tot_active,
            masked_count=tot_masked,
            total_weight=float(tot_w),
            global_do_mean=g_do,
            global_do_variance=g_var,
            global_salinity_delta=g_sal,
            global_current_delta=g_cur,
            global_oxygen_flux=g_flux,
            empty_degraded=empty_degraded,
            fold_digest=digest,
            cage_folds=cage_folds,
            accumulators=sorted_records,
        )
