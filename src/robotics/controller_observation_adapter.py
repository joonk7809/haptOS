"""Deterministic controller-facing observation adapter for semantic robotics."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Literal

from src.core.schemas import SensationParams


CONTACT_EPS = 0.05
SLIP_EVENT_SPEED = 0.35
SLIP_RISK_W_SPEED = 0.7
SLIP_RISK_W_GRIP = 0.3
LOAD_TREND_RATE_EPS = 0.20
MIN_DT_US = 1_000
SCHEMA_VERSION = "controller_observation.v1"
POLICY_LAYER_VERSION = "robotics_policy.v1"
AGGREGATION_POLICY = "independent_per_body_part"
CONTRADICTION_POLICY = "preserve_all_inputs"
OWNERSHIP_STATEMENT = (
    "HAPTOS aggregates contact evidence, provenance, and deterministic contact budgeting; "
    "the downstream controller owns multimodal fusion, policy state, and action selection."
)

ProvenanceSource = Literal["simulated", "sensed", "replay"]
NormalizationMode = Literal["measured", "aggregated", "interpolated", "held", "defaulted"]
ContactTransition = Literal["none", "enter", "stay", "exit"]
LoadTrend = Literal["decreasing", "stable", "increasing"]

_VALID_PROVENANCE_SOURCES = {"simulated", "sensed", "replay"}
_VALID_NORMALIZATION_MODES = {"measured", "aggregated", "interpolated", "held", "defaulted"}


@dataclass(frozen=True)
class ObservationMetadata:
    """Explicit adapter metadata allowed by the controller observation contract."""

    observation_timestamp_us: int
    provenance_source: ProvenanceSource
    ingress_confidence: float
    freshness_confidence: float
    calibration_version: str
    defaults_applied: tuple[str, ...] = ()
    normalization_mode: NormalizationMode = "measured"


@dataclass(frozen=True)
class ControllerObservationV1:
    """Controller-safe semantic observation defined by the robotics contract."""

    schema_version: str
    body_part_id: int
    sensation_timestamp_us: int
    observation_timestamp_us: int
    observation_latency_us: int
    impact_intensity: float
    impact_sharpness: float
    impact_trigger: bool
    resonance_intensity: float
    resonance_brightness: float
    resonance_sustain: float
    texture_roughness: float
    texture_density: float
    texture_depth: float
    slip_speed: float
    slip_direction_x: float
    slip_direction_y: float
    slip_grip: float
    pressure_magnitude: float
    pressure_spread: float
    contact_present: bool
    contact_transition: ContactTransition
    slip_risk: float
    slip_event: bool
    load_rate_per_s: float
    load_trend: LoadTrend
    semantic_confidence: float
    ingress_confidence: float
    freshness_confidence: float
    provenance_source: ProvenanceSource
    normalization_mode: NormalizationMode
    defaults_applied: tuple[str, ...]
    calibration_version: str

    def policy_summary(self) -> dict[str, object]:
        return build_policy_summary(
            contact_present=self.contact_present,
            contact_transition=self.contact_transition,
            provenance_source=self.provenance_source,
            confidence_basis="semantic_confidence",
            confidence_value=self.semantic_confidence,
            confidence_sources={
                "ingress_confidence": self.ingress_confidence,
                "freshness_confidence": self.freshness_confidence,
            },
            normalization_mode=self.normalization_mode,
            defaults_applied=self.defaults_applied,
            calibration_version=self.calibration_version,
        )

    def to_dict(self) -> dict[str, object]:
        payload = {field.name: getattr(self, field.name) for field in fields(self)}
        payload["policy"] = self.policy_summary()
        return payload


def build_policy_summary(
    *,
    contact_present: bool,
    contact_transition: ContactTransition,
    provenance_source: ProvenanceSource,
    confidence_basis: str,
    confidence_value: float,
    confidence_sources: dict[str, float],
    normalization_mode: NormalizationMode,
    defaults_applied: tuple[str, ...],
    calibration_version: str,
) -> dict[str, object]:
    contact_state = "active" if contact_present else ("lost" if contact_transition == "exit" else "absent")
    return {
        "policy_version": POLICY_LAYER_VERSION,
        "contact_present": contact_present,
        "contact_state": contact_state,
        "contact_transition": contact_transition,
        "provenance_source": provenance_source,
        "confidence_basis": confidence_basis,
        "confidence_value": round(confidence_value, 6),
        "confidence_sources": {key: round(value, 6) for key, value in confidence_sources.items()},
        "normalization_mode": normalization_mode,
        "defaults_applied": list(defaults_applied),
        "calibration_version": calibration_version,
        "aggregation_policy": AGGREGATION_POLICY,
        "contradiction_policy": CONTRADICTION_POLICY,
        "ownership": OWNERSHIP_STATEMENT,
    }


class SemanticObservationAdapter:
    """Adapt canonical sensations plus explicit metadata into controller observations."""

    def __init__(self) -> None:
        self._previous_by_body_part: dict[int, ControllerObservationV1] = {}

    def reset(self) -> None:
        self._previous_by_body_part.clear()

    def adapt(
        self,
        sensation: SensationParams,
        metadata: ObservationMetadata,
    ) -> ControllerObservationV1:
        self._validate_metadata(metadata)

        previous = self._previous_by_body_part.get(sensation.body_part_id)
        contact_present = self._contact_present(sensation)
        contact_transition = self._contact_transition(previous, contact_present)
        load_rate_per_s = self._load_rate_per_s(previous, sensation)
        observation = ControllerObservationV1(
            schema_version=SCHEMA_VERSION,
            body_part_id=sensation.body_part_id,
            sensation_timestamp_us=sensation.timestamp_us,
            observation_timestamp_us=metadata.observation_timestamp_us,
            observation_latency_us=max(0, metadata.observation_timestamp_us - sensation.timestamp_us),
            impact_intensity=sensation.impact_intensity,
            impact_sharpness=sensation.impact_sharpness,
            impact_trigger=bool(sensation.impact_trigger),
            resonance_intensity=sensation.resonance_intensity,
            resonance_brightness=sensation.resonance_brightness,
            resonance_sustain=sensation.resonance_sustain,
            texture_roughness=sensation.texture_roughness,
            texture_density=sensation.texture_density,
            texture_depth=sensation.texture_depth,
            slip_speed=sensation.slip_speed,
            slip_direction_x=sensation.slip_direction[0],
            slip_direction_y=sensation.slip_direction[1],
            slip_grip=sensation.slip_grip,
            pressure_magnitude=sensation.pressure_magnitude,
            pressure_spread=sensation.pressure_spread,
            contact_present=contact_present,
            contact_transition=contact_transition,
            slip_risk=self._slip_risk(sensation, contact_present),
            slip_event=contact_present and sensation.slip_speed >= SLIP_EVENT_SPEED,
            load_rate_per_s=load_rate_per_s,
            load_trend=self._load_trend(load_rate_per_s),
            semantic_confidence=min(metadata.ingress_confidence, metadata.freshness_confidence),
            ingress_confidence=metadata.ingress_confidence,
            freshness_confidence=metadata.freshness_confidence,
            provenance_source=metadata.provenance_source,
            normalization_mode=metadata.normalization_mode,
            defaults_applied=metadata.defaults_applied,
            calibration_version=metadata.calibration_version,
        )
        self._previous_by_body_part[sensation.body_part_id] = observation
        return observation

    @staticmethod
    def _validate_metadata(metadata: ObservationMetadata) -> None:
        if metadata.observation_timestamp_us < 0:
            raise ValueError("observation_timestamp_us must be non-negative")
        if metadata.provenance_source not in _VALID_PROVENANCE_SOURCES:
            raise ValueError(f"Unsupported provenance_source: {metadata.provenance_source}")
        if metadata.normalization_mode not in _VALID_NORMALIZATION_MODES:
            raise ValueError(f"Unsupported normalization_mode: {metadata.normalization_mode}")
        if not 0.0 <= metadata.ingress_confidence <= 1.0:
            raise ValueError("ingress_confidence must be within [0, 1]")
        if not 0.0 <= metadata.freshness_confidence <= 1.0:
            raise ValueError("freshness_confidence must be within [0, 1]")

    @staticmethod
    def _contact_present(sensation: SensationParams) -> bool:
        return bool(
            sensation.impact_trigger
            or sensation.pressure_magnitude >= CONTACT_EPS
            or sensation.slip_speed >= CONTACT_EPS
            or sensation.texture_depth >= CONTACT_EPS
        )

    @staticmethod
    def _contact_transition(
        previous: ControllerObservationV1 | None,
        contact_present: bool,
    ) -> ContactTransition:
        if previous is None:
            return "enter" if contact_present else "none"
        if not previous.contact_present and contact_present:
            return "enter"
        if previous.contact_present and not contact_present:
            return "exit"
        if previous.contact_present and contact_present:
            return "stay"
        return "none"

    @staticmethod
    def _slip_risk(sensation: SensationParams, contact_present: bool) -> float:
        if not contact_present:
            return 0.0
        return max(
            0.0,
            min(
                1.0,
                (SLIP_RISK_W_SPEED * sensation.slip_speed) + (SLIP_RISK_W_GRIP * sensation.slip_grip),
            ),
        )

    @staticmethod
    def _load_rate_per_s(
        previous: ControllerObservationV1 | None,
        sensation: SensationParams,
    ) -> float:
        if previous is None:
            return 0.0
        dt_us = max(sensation.timestamp_us - previous.sensation_timestamp_us, MIN_DT_US)
        dt_s = dt_us / 1_000_000.0
        return (sensation.pressure_magnitude - previous.pressure_magnitude) / dt_s

    @staticmethod
    def _load_trend(load_rate_per_s: float) -> LoadTrend:
        if load_rate_per_s > LOAD_TREND_RATE_EPS:
            return "increasing"
        if load_rate_per_s < -LOAD_TREND_RATE_EPS:
            return "decreasing"
        return "stable"


__all__ = [
    "AGGREGATION_POLICY",
    "CONTRADICTION_POLICY",
    "CONTACT_EPS",
    "ControllerObservationV1",
    "OWNERSHIP_STATEMENT",
    "POLICY_LAYER_VERSION",
    "LOAD_TREND_RATE_EPS",
    "MIN_DT_US",
    "ObservationMetadata",
    "SCHEMA_VERSION",
    "SLIP_EVENT_SPEED",
    "SLIP_RISK_W_GRIP",
    "SLIP_RISK_W_SPEED",
    "build_policy_summary",
    "SemanticObservationAdapter",
]
