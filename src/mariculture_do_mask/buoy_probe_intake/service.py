"""Implementation of UTC buoy probe intake, tidal slicing, and future cutoff."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Iterable, Mapping, Sequence

from .contracts import (
    BuoyReadingInput,
    IntakeBatchResult,
    IntakeValidationError,
    NormalizedBuoySample,
    TidalSliceConfig,
)


def parse_utc_timestamp(observed_at: str) -> tuple[int, bool]:
    """Parse an ISO-8601 timestamp into integer UTC seconds and offset flag."""
    if not isinstance(observed_at, str) or not observed_at.strip():
        raise IntakeValidationError("observed_at must be a non-empty ISO-8601 string")
    raw = observed_at.strip()
    has_explicit_tz = raw.endswith(("Z", "z")) or ("+" in raw[10:]) or ("-" in raw[10:])
    normalized = raw[:-1] + "+00:00" if raw.endswith(("Z", "z")) else raw
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise IntakeValidationError(f"invalid ISO-8601 timestamp: {observed_at!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return int(dt.timestamp()), has_explicit_tz


def _is_missing_metric(value: float | None, sentinels: tuple[float, ...]) -> bool:
    if value is None:
        return True
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return True
    if not math.isfinite(numeric):
        return True
    return any(math.isclose(numeric, sentinel, rel_tol=0.0, abs_tol=1e-9) for sentinel in sentinels)


class BuoyProbeIntakeService:
    """Validates, normalizes, and slices multi-buoy aquaculture telemetry."""

    def __init__(self, default_config: TidalSliceConfig | None = None) -> None:
        self._default_config = default_config or TidalSliceConfig()

    def build_reading(self, payload: Mapping[str, object]) -> BuoyReadingInput:
        """Convert a raw JSON-compatible mapping into a typed BuoyReadingInput."""
        try:
            cage_id = str(payload["cage_id"]).strip()
            buoy_id = str(payload.get("buoy_id", "")).strip()
            observed_at = str(payload["observed_at"])
            seq_no = int(payload.get("seq_no", 0))
        except (KeyError, TypeError, ValueError) as exc:
            raise IntakeValidationError(f"malformed reading payload: {exc}") from exc
        if not cage_id:
            raise IntakeValidationError("cage_id cannot be empty")
        return BuoyReadingInput(
            cage_id=cage_id,
            buoy_id=buoy_id,
            observed_at=observed_at,
            seq_no=seq_no,
            dissolved_oxygen=self._opt_float(payload.get("dissolved_oxygen")),
            salinity=self._opt_float(payload.get("salinity")),
            current_speed=self._opt_float(payload.get("current_speed")),
            weight=float(payload.get("weight", 1.0)),
            moored=bool(payload.get("moored", True)),
            biofouled=bool(payload.get("biofouled", False)),
            is_padding=bool(payload.get("is_padding", False)),
        )

    @staticmethod
    def _opt_float(raw: object) -> float | None:
        if raw is None:
            return None
        return float(raw)

    def normalize_reading(
        self,
        raw: BuoyReadingInput,
        config: TidalSliceConfig | None = None,
    ) -> tuple[NormalizedBuoySample, bool]:
        """Normalize one buoy reading into a canonical UTC sample with mask flags."""
        cfg = config or self._default_config
        if cfg.window_seconds <= 0:
            raise IntakeValidationError("window_seconds must be positive")
        if not raw.cage_id.strip():
            raise IntakeValidationError("cage_id cannot be empty")

        observed_utc, has_tz = parse_utc_timestamp(raw.observed_at)
        tidal_epoch = observed_utc // cfg.window_seconds

        exclusion_reason = ""
        slot_active = True

        if raw.is_padding or not raw.moored or not raw.buoy_id.strip():
            slot_active = False
            exclusion_reason = "unmoored_padding"
        elif observed_utc > cfg.window_end_utc:
            slot_active = False
            exclusion_reason = "future_window_cutoff"
        elif raw.biofouled:
            slot_active = False
            exclusion_reason = "biofouled_sensor"
        elif not math.isfinite(raw.weight) or raw.weight <= 0.0:
            slot_active = False
            exclusion_reason = "non_positive_weight"
        elif (
            _is_missing_metric(raw.dissolved_oxygen, cfg.missing_sentinels)
            or _is_missing_metric(raw.salinity, cfg.missing_sentinels)
            or _is_missing_metric(raw.current_speed, cfg.missing_sentinels)
        ):
            slot_active = False
            exclusion_reason = "missing_sentinel"

        safe_do = 0.0 if not slot_active else float(raw.dissolved_oxygen or 0.0)
        safe_sal = 0.0 if not slot_active else float(raw.salinity or 0.0)
        safe_cur = 0.0 if not slot_active else float(raw.current_speed or 0.0)
        safe_weight = 0.0 if not slot_active else float(raw.weight)

        sample = NormalizedBuoySample(
            cage_id=raw.cage_id.strip(),
            buoy_id=raw.buoy_id.strip() or "__UNMOORED_PAD__",
            observed_utc=observed_utc,
            tidal_epoch=tidal_epoch,
            seq_no=int(raw.seq_no),
            dissolved_oxygen=safe_do,
            salinity=safe_sal,
            current_speed=safe_cur,
            weight=safe_weight,
            slot_active=slot_active,
            exclusion_reason=exclusion_reason,
        )
        return sample, has_tz

    def ingest_batch(
        self,
        readings: Iterable[BuoyReadingInput],
        config: TidalSliceConfig | None = None,
        micro_batch_size: int = 4,
        pad_to_slots: int = 0,
    ) -> IntakeBatchResult:
        """Normalize a batch of readings, enforce future cutoff, and build micro-batches."""
        cfg = config or self._default_config
        if micro_batch_size <= 0:
            raise IntakeValidationError("micro_batch_size must be positive")
        if pad_to_slots < 0 or pad_to_slots > cfg.max_slots_per_cage:
            raise IntakeValidationError("pad_to_slots out of configured cage slot bounds")

        accepted: list[NormalizedBuoySample] = []
        excluded: list[NormalizedBuoySample] = []
        future_count = 0
        padding_count = 0
        tz_count = 0

        for item in readings:
            sample, has_tz = self.normalize_reading(item, cfg)
            if has_tz:
                tz_count += 1
            if sample.slot_active:
                accepted.append(sample)
            else:
                excluded.append(sample)
                if sample.exclusion_reason == "future_window_cutoff":
                    future_count += 1
                elif sample.exclusion_reason == "unmoored_padding":
                    padding_count += 1

        combined_for_slots = list(accepted) + [
            s for s in excluded if s.exclusion_reason != "future_window_cutoff"
        ]
        while len(combined_for_slots) < pad_to_slots:
            pad_idx = len(combined_for_slots)
            pad_sample = NormalizedBuoySample(
                cage_id=combined_for_slots[0].cage_id if combined_for_slots else "CAGE-PAD",
                buoy_id=f"__PAD_{pad_idx}__",
                observed_utc=cfg.window_end_utc,
                tidal_epoch=cfg.window_end_utc // cfg.window_seconds,
                seq_no=1_000_000 + pad_idx,
                dissolved_oxygen=0.0,
                salinity=0.0,
                current_speed=0.0,
                weight=0.0,
                slot_active=False,
                exclusion_reason="unmoored_padding",
            )
            combined_for_slots.append(pad_sample)
            excluded.append(pad_sample)
            padding_count += 1

        batches: list[tuple[NormalizedBuoySample, ...]] = []
        for idx in range(0, len(combined_for_slots), micro_batch_size):
            batches.append(tuple(combined_for_slots[idx : idx + micro_batch_size]))

        return IntakeBatchResult(
            window_end_utc=cfg.window_end_utc,
            accepted=tuple(accepted),
            excluded=tuple(excluded),
            micro_batches=tuple(batches),
            future_rejected_count=future_count,
            padding_slot_count=padding_count,
            timezone_variants_normalized=tz_count,
        )

    def partition_by_tidal_epoch(
        self,
        samples: Sequence[NormalizedBuoySample],
    ) -> dict[int, tuple[NormalizedBuoySample, ...]]:
        """Group active normalized samples deterministically by tidal epoch."""
        buckets: dict[int, list[NormalizedBuoySample]] = {}
        for sample in samples:
            if not sample.slot_active:
                continue
            buckets.setdefault(sample.tidal_epoch, []).append(sample)
        return {
            epoch: tuple(sorted(items, key=lambda item: item.canonical_key))
            for epoch, items in sorted(buckets.items())
        }
