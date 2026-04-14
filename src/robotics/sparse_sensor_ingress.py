"""Sparse tactile/proprio ingress adapter for canonical contact emission."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from typing import Protocol, cast

from src.core.schemas import ContactPatch, FilteredContact
from src.routing.somatotopic_router import SomatotopicRouter


VALID_NORMALIZATION_MODES = {"measured", "aggregated", "interpolated", "held", "defaulted"}
MAX_HELD_STALENESS_US = 20_000


@dataclass(frozen=True)
class TaxelConfig:
    taxel_id: str
    surface_id: str
    footprint_area_m2: float | None
    bias: float = 0.0
    gain: float = 1.0
    deadzone: float = 0.0


@dataclass(frozen=True)
class SurfaceConfig:
    surface_id: str
    body_part_id: int | None
    fallback_body_part_id: int
    robot_link_name: str
    source_frame_id: str
    taxel_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class EmbodimentConfig:
    calibration_version: str
    surfaces: Mapping[str, SurfaceConfig]
    taxels: Mapping[str, TaxelConfig]
    material_registry: Mapping[str, int] = field(default_factory=lambda: cast(dict[str, int], {}))


@dataclass(frozen=True)
class SparseTaxelReading:
    taxel_id: str
    raw_value: float
    tangential_force_n: tuple[float, float] | None = None


@dataclass(frozen=True)
class ProprioFrame:
    surface_velocities_m_s: Mapping[str, tuple[float, float, float]] = field(
        default_factory=lambda: cast(dict[str, tuple[float, float, float]], {})
    )


@dataclass(frozen=True)
class SparseSensorFrame:
    sequence_id: int
    source_timestamp_us: int
    ingress_timestamp_us: int
    tactile: tuple[SparseTaxelReading, ...]
    proprio: ProprioFrame = field(default_factory=ProprioFrame)
    normalization_mode: str = "measured"
    object_id: str | None = None
    missing_taxel_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class IngressSidecarResult:
    force_shear: tuple[float, float] | None = None
    velocity: tuple[float, float, float] | None = None
    assisted_fields: tuple[str, ...] = ()


class SparseSensorIngressSidecar(Protocol):
    @property
    def strategy_id(self) -> str: ...

    @property
    def strategy_version(self) -> str: ...

    def enrich(
        self,
        *,
        surface: SurfaceConfig,
        frame: SparseSensorFrame,
        samples: tuple[tuple[SparseTaxelReading, TaxelConfig, float], ...],
        force_normal: float,
        force_shear: tuple[float, float],
        shear_provenance: str,
        velocity: tuple[float, float, float],
        velocity_provenance: str,
    ) -> IngressSidecarResult: ...


@dataclass(frozen=True)
class HeuristicSparseSensorIngressSidecar:
    """Optional deterministic sidecar for weak sparse-ingress fields."""

    strategy_id: str = "heuristic_sparse_field_sidecar"
    strategy_version: str = "v1"
    max_velocity_m_s: float = 0.035
    shear_from_velocity_gain: float = 7.5
    velocity_from_shear_gain: float = 0.045
    max_shear_ratio: float = 0.35

    def enrich(
        self,
        *,
        surface: SurfaceConfig,
        frame: SparseSensorFrame,
        samples: tuple[tuple[SparseTaxelReading, TaxelConfig, float], ...],
        force_normal: float,
        force_shear: tuple[float, float],
        shear_provenance: str,
        velocity: tuple[float, float, float],
        velocity_provenance: str,
    ) -> IngressSidecarResult:
        del surface, frame, samples

        if force_normal <= 0.0:
            return IngressSidecarResult()

        assisted_fields: list[str] = []
        estimated_force_shear: tuple[float, float] | None = None
        estimated_velocity: tuple[float, float, float] | None = None

        if shear_provenance == "defaulted":
            estimated_force_shear = self._shear_from_velocity(force_normal=force_normal, velocity=velocity)
            if estimated_force_shear is not None:
                assisted_fields.append("force_shear")

        if velocity_provenance == "defaulted":
            source_shear = estimated_force_shear if estimated_force_shear is not None else force_shear
            estimated_velocity = self._velocity_from_shear(force_normal=force_normal, force_shear=source_shear)
            if estimated_velocity is not None:
                assisted_fields.append("velocity")

        return IngressSidecarResult(
            force_shear=estimated_force_shear,
            velocity=estimated_velocity,
            assisted_fields=tuple(assisted_fields),
        )

    def _shear_from_velocity(
        self,
        *,
        force_normal: float,
        velocity: tuple[float, float, float],
    ) -> tuple[float, float] | None:
        tangent_x, tangent_y, _ = velocity
        speed = math.hypot(tangent_x, tangent_y)
        if speed <= 0.0:
            return None

        direction_x = tangent_x / speed
        direction_y = tangent_y / speed
        shear_magnitude = min(force_normal * self.max_shear_ratio, speed * force_normal * self.shear_from_velocity_gain)
        if shear_magnitude <= 0.0:
            return None

        return (
            round(shear_magnitude * direction_x, 6),
            round(shear_magnitude * direction_y, 6),
        )

    def _velocity_from_shear(
        self,
        *,
        force_normal: float,
        force_shear: tuple[float, float],
    ) -> tuple[float, float, float] | None:
        shear_x, shear_y = force_shear
        shear_magnitude = math.hypot(shear_x, shear_y)
        if shear_magnitude <= 0.0 or force_normal <= 0.0:
            return None

        direction_x = shear_x / shear_magnitude
        direction_y = shear_y / shear_magnitude
        speed = min(self.max_velocity_m_s, (shear_magnitude / force_normal) * self.velocity_from_shear_gain)
        if speed <= 0.0:
            return None

        return (
            round(speed * direction_x, 6),
            round(speed * direction_y, 6),
            0.0,
        )


@dataclass(frozen=True)
class IngressSidecarMetadata:
    used: bool = False
    strategy_id: str | None = None
    strategy_version: str | None = None
    assisted_fields: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "used": self.used,
            "strategy_id": self.strategy_id,
            "strategy_version": self.strategy_version,
            "assisted_fields": list(self.assisted_fields),
        }


@dataclass(frozen=True)
class IngressMetadata:
    source_frame_id: str
    robot_link_name: str
    contributing_taxel_ids: tuple[str, ...]
    missing_taxel_ids: tuple[str, ...]
    calibration_version: str
    source_timestamp_us: int
    ingress_timestamp_us: int
    staleness_us: int
    normalization_mode: str
    overall_confidence: float
    field_provenance: Mapping[str, str]
    defaults_applied: tuple[str, ...] = ()
    body_part_mapping: str = "measured"
    sidecar: IngressSidecarMetadata = field(default_factory=IngressSidecarMetadata)

    def to_dict(self) -> dict[str, object]:
        return {
            "source_frame_id": self.source_frame_id,
            "robot_link_name": self.robot_link_name,
            "contributing_taxel_ids": list(self.contributing_taxel_ids),
            "missing_taxel_ids": list(self.missing_taxel_ids),
            "calibration_version": self.calibration_version,
            "source_timestamp_us": self.source_timestamp_us,
            "ingress_timestamp_us": self.ingress_timestamp_us,
            "staleness_us": self.staleness_us,
            "normalization_mode": self.normalization_mode,
            "overall_confidence": round(self.overall_confidence, 6),
            "field_provenance": dict(self.field_provenance),
            "defaults_applied": list(self.defaults_applied),
            "body_part_mapping": self.body_part_mapping,
            "sidecar": self.sidecar.to_dict(),
        }


@dataclass(frozen=True)
class IngressFrame:
    sequence_id: int
    patch: ContactPatch
    metadata: IngressMetadata
    filtered_contact: FilteredContact | None = None

    def to_record(self) -> dict[str, object]:
        return {
            "sequence_id": self.sequence_id,
            "stage": "normalized_contact",
            "timestamp_us": self.patch.timestamp_us,
            "data": {
                "patch": {
                    "body_part_id": self.patch.body_part_id,
                    "force_normal": self.patch.force_normal,
                    "force_shear": list(self.patch.force_shear),
                    "velocity": list(self.patch.velocity),
                    "contact_area": self.patch.contact_area,
                    "material_hint": self.patch.material_hint,
                    "timestamp_us": self.patch.timestamp_us,
                },
                "metadata": self.metadata.to_dict(),
            },
        }


class SparseSensorIngressAdapter:
    """Convert sparse tactile + proprio input into canonical ingress frames."""

    embodiment: EmbodimentConfig
    router: SomatotopicRouter
    sidecar: SparseSensorIngressSidecar | None

    def __init__(
        self,
        embodiment: EmbodimentConfig,
        *,
        router: SomatotopicRouter | None = None,
        sidecar: SparseSensorIngressSidecar | None = None,
    ):
        self.embodiment = embodiment
        self.router = router or SomatotopicRouter()
        self.sidecar = sidecar

    def adapt(
        self,
        frame: SparseSensorFrame,
        *,
        include_filtered_contact: bool = False,
    ) -> list[IngressFrame]:
        normalization_mode = self._normalization_mode(frame.normalization_mode)
        grouped: dict[str, list[tuple[SparseTaxelReading, TaxelConfig, float]]] = defaultdict(list)

        for reading in frame.tactile:
            config = self.embodiment.taxels.get(reading.taxel_id)
            if config is None:
                continue
            normal_force = self._normal_force(reading.raw_value, config)
            if normal_force is None:
                continue
            if normal_force <= config.deadzone:
                continue
            grouped[config.surface_id].append((reading, config, normal_force))

        outputs: list[IngressFrame] = []
        for surface_id, samples in sorted(grouped.items()):
            surface = self.embodiment.surfaces[surface_id]
            patch = self._build_patch(surface, samples, frame, normalization_mode)
            if patch is None:
                continue

            filtered_contact = None
            if include_filtered_contact:
                routed = self.router.route([patch.patch])
                filtered_contact = routed[0] if routed else None

            outputs.append(
                IngressFrame(
                    sequence_id=frame.sequence_id,
                    patch=patch.patch,
                    metadata=patch.metadata,
                    filtered_contact=filtered_contact,
                )
            )

        return outputs

    def to_trace(
        self,
        trace_id: str,
        frames: list[SparseSensorFrame],
        *,
        metadata: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        records: list[dict[str, object]] = []
        for frame in frames:
            for ingress_frame in self.adapt(frame):
                records.append(ingress_frame.to_record())

        return {
            "trace_id": trace_id,
            "version": "replay_contract.v1",
            "metadata": dict(metadata or {}),
            "records": records,
        }

    def _build_patch(
        self,
        surface: SurfaceConfig,
        samples: list[tuple[SparseTaxelReading, TaxelConfig, float]],
        frame: SparseSensorFrame,
        normalization_mode: str,
    ) -> IngressFrame | None:
        total_force = sum(force for _, _, force in samples)
        if total_force <= 0.0:
            return None

        contributing_ids = tuple(sorted(reading.taxel_id for reading, _, _ in samples))
        expected_ids = set(surface.taxel_ids or tuple(config.taxel_id for config in self.embodiment.taxels.values() if config.surface_id == surface.surface_id))
        missing_ids = tuple(sorted(expected_ids.intersection(frame.missing_taxel_ids)))

        sidecar_metadata = IngressSidecarMetadata()
        all_shear = [reading.tangential_force_n for reading, _, _ in samples]
        if all(
            value is not None
            and self._is_finite(value[0])
            and self._is_finite(value[1])
            for value in all_shear
        ):
            sx = sum(value[0] for value in all_shear if value is not None)
            sy = sum(value[1] for value in all_shear if value is not None)
            force_shear = (sx, sy)
            shear_provenance = "measured"
        else:
            force_shear = (0.0, 0.0)
            shear_provenance = "defaulted"

        velocity = frame.proprio.surface_velocities_m_s.get(surface.surface_id)
        if velocity is None or not all(self._is_finite(component) for component in velocity):
            velocity = (0.0, 0.0, 0.0)
            velocity_provenance = "defaulted"
        else:
            velocity_provenance = "measured"

        if self.sidecar is not None:
            sidecar_result = self.sidecar.enrich(
                surface=surface,
                frame=frame,
                samples=tuple(samples),
                force_normal=total_force,
                force_shear=force_shear,
                shear_provenance=shear_provenance,
                velocity=velocity,
                velocity_provenance=velocity_provenance,
            )
            assisted_fields = set(sidecar_result.assisted_fields)
            if sidecar_result.force_shear is not None and "force_shear" in assisted_fields:
                force_shear = sidecar_result.force_shear
                shear_provenance = "inferred"
            if sidecar_result.velocity is not None and "velocity" in assisted_fields:
                velocity = sidecar_result.velocity
                velocity_provenance = "inferred"
            if assisted_fields:
                sidecar_metadata = IngressSidecarMetadata(
                    used=True,
                    strategy_id=self.sidecar.strategy_id,
                    strategy_version=self.sidecar.strategy_version,
                    assisted_fields=tuple(sorted(assisted_fields)),
                )

        known_areas = [
            config.footprint_area_m2
            for _, config, _ in samples
            if config.footprint_area_m2 is not None and self._is_finite(config.footprint_area_m2)
        ]
        if not known_areas:
            contact_area = 0.0
            area_provenance = "defaulted"
        else:
            contact_area = sum(known_areas)
            area_provenance = "measured" if len(known_areas) == len(samples) else "inferred"

        material_key = frame.object_id or surface.surface_id
        material_hint = int(self.embodiment.material_registry.get(material_key, 0))
        material_provenance = "registry" if material_hint else "unknown"

        body_part_id = surface.body_part_id
        body_part_mapping = "measured"
        if body_part_id is None:
            body_part_id = surface.fallback_body_part_id
            body_part_mapping = "inferred"

        defaults_applied = tuple(
            field_name
            for field_name, provenance in (
                ("force_shear", shear_provenance),
                ("velocity", velocity_provenance),
                ("contact_area", area_provenance),
                ("material_hint", material_provenance),
            )
            if provenance in {"defaulted", "unknown"}
        )

        staleness_us = max(0, frame.ingress_timestamp_us - frame.source_timestamp_us)
        confidence = self._confidence(
            contributing_count=len(contributing_ids),
            missing_count=len(missing_ids),
            normalization_mode=normalization_mode,
            staleness_us=staleness_us,
            defaults_applied=defaults_applied,
            sidecar_assisted_fields=sidecar_metadata.assisted_fields,
        )
        field_provenance = {
            "force_normal": "measured",
            "force_shear": shear_provenance,
            "velocity": velocity_provenance,
            "contact_area": area_provenance,
            "material_hint": material_provenance,
        }

        patch = ContactPatch(
            body_part_id=body_part_id,
            force_normal=total_force,
            force_shear=force_shear,
            velocity=velocity,
            contact_area=contact_area,
            material_hint=material_hint,
            timestamp_us=frame.ingress_timestamp_us,
        )
        metadata = IngressMetadata(
            source_frame_id=surface.source_frame_id,
            robot_link_name=surface.robot_link_name,
            contributing_taxel_ids=contributing_ids,
            missing_taxel_ids=missing_ids,
            calibration_version=self.embodiment.calibration_version,
            source_timestamp_us=frame.source_timestamp_us,
            ingress_timestamp_us=frame.ingress_timestamp_us,
            staleness_us=staleness_us,
            normalization_mode=normalization_mode,
            overall_confidence=confidence,
            field_provenance=field_provenance,
            defaults_applied=defaults_applied,
            body_part_mapping=body_part_mapping,
            sidecar=sidecar_metadata,
        )
        return IngressFrame(sequence_id=frame.sequence_id, patch=patch, metadata=metadata)

    @staticmethod
    def _is_finite(value: float) -> bool:
        return math.isfinite(value)

    def _normal_force(self, raw_value: float, config: TaxelConfig) -> float | None:
        if not self._is_finite(raw_value) or not self._is_finite(config.bias) or not self._is_finite(config.gain):
            return None
        normal_force = (raw_value - config.bias) * config.gain
        if not self._is_finite(normal_force):
            return None
        return max(0.0, normal_force)

    @staticmethod
    def _normalization_mode(value: str) -> str:
        if value in VALID_NORMALIZATION_MODES:
            return value
        return "defaulted"

    @staticmethod
    def _confidence(
        *,
        contributing_count: int,
        missing_count: int,
        normalization_mode: str,
        staleness_us: int,
        defaults_applied: tuple[str, ...],
        sidecar_assisted_fields: tuple[str, ...] = (),
    ) -> float:
        confidence = 1.0
        if missing_count:
            confidence *= contributing_count / max(1, contributing_count + missing_count)
        confidence *= {
            "measured": 1.0,
            "aggregated": 0.97,
            "interpolated": 0.94,
            "held": max(0.0, 1.0 - (min(staleness_us, MAX_HELD_STALENESS_US) / MAX_HELD_STALENESS_US) * 0.5),
            "defaulted": 0.9,
        }[normalization_mode]

        penalties = {
            "force_shear": 0.92,
            "velocity": 0.88,
            "contact_area": 0.86,
            "material_hint": 0.96,
        }
        for field_name in defaults_applied:
            confidence *= penalties.get(field_name, 0.95)

        sidecar_penalties = {
            "force_shear": 0.97,
            "velocity": 0.95,
        }
        for field_name in sidecar_assisted_fields:
            confidence *= sidecar_penalties.get(field_name, 0.96)

        return round(max(0.0, min(1.0, confidence)), 6)


__all__ = [
    "EmbodimentConfig",
    "HeuristicSparseSensorIngressSidecar",
    "IngressFrame",
    "IngressMetadata",
    "IngressSidecarMetadata",
    "IngressSidecarResult",
    "ProprioFrame",
    "SparseSensorFrame",
    "SparseSensorIngressAdapter",
    "SparseSensorIngressSidecar",
    "SparseTaxelReading",
    "SurfaceConfig",
    "TaxelConfig",
]
