"""Deterministic trace replay for the canonical semantic runtime."""

# pyright: reportArgumentType=false, reportReturnType=false, reportUnknownMemberType=false, reportUnknownVariableType=false

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import torch

from src.core.schemas import ContactPatch, SensationParams, SynthesisCommand
from src.hardware.translators import create_translator
from src.inference.neural_renderer_v2 import NeuralRendererService_v2
from src.rendering.somatotopic_shaper import shape
from src.routing.somatotopic_router import Homunculus, SomatotopicRouter


def load_case_map(path: str | Path) -> dict[str, dict[str, object]]:
    """Load a JSON fixture file keyed by ``case_id``."""
    payload = cast(dict[str, object], json.loads(Path(path).read_text()))
    cases = cast(list[dict[str, object]], payload.get("cases", []))
    return {case["case_id"]: case for case in cases}


class TraceReplayHarness:
    """Replay normalized-contact traces through the canonical semantic stack."""

    SUPPORTED_STAGE: str = "normalized_contact"

    def __init__(self, *, model_seed: int = 7, onset_debounce_ms: float = 30.0):
        self.homunculus: Homunculus = Homunculus()
        self.router: SomatotopicRouter = SomatotopicRouter(homunculus=self.homunculus)
        self.renderer: NeuralRendererService_v2 = NeuralRendererService_v2(
            model_path=None,
            onset_debounce_ms=onset_debounce_ms,
        )
        self._initialize_deterministic_model(model_seed)

    def reset(self) -> None:
        self.router.reset_stats()
        self.renderer.reset()

    def replay_trace(self, trace: Mapping[str, object]) -> dict[str, object]:
        """Replay one trace and return deterministic semantic outputs."""
        if trace.get("version") != "replay_contract.v1":
            raise ValueError("Trace version must be replay_contract.v1")

        self.reset()
        outputs: list[dict[str, object]] = []
        previous_sequence_id: int | None = None
        previous_timestamp_us: int | None = None

        records = cast(list[dict[str, object]], trace.get("records", []))
        for record in records:
            sequence_id = int(record["sequence_id"])
            timestamp_us = int(record["timestamp_us"])
            patch_timestamp_us = self._record_patch_timestamp(record)

            if record.get("stage") != self.SUPPORTED_STAGE:
                raise ValueError(f"Unsupported replay stage: {record.get('stage')}")
            if previous_sequence_id is not None and sequence_id <= previous_sequence_id:
                raise ValueError("Trace sequence_id values must be strictly increasing")
            if previous_timestamp_us is not None and timestamp_us <= previous_timestamp_us:
                raise ValueError("Trace timestamps must be strictly increasing")
            if patch_timestamp_us != timestamp_us:
                raise ValueError("Patch timestamp must match record timestamp")

            outputs.append(self._replay_record(record))
            previous_sequence_id = sequence_id
            previous_timestamp_us = timestamp_us

        return {
            "trace_id": trace["trace_id"],
            "version": trace["version"],
            "metadata": trace.get("metadata", {}),
            "outputs": outputs,
        }

    def _initialize_deterministic_model(self, model_seed: int) -> None:
        _ = torch.manual_seed(model_seed)
        with torch.no_grad():
            for index, parameter in enumerate(self.renderer.model.parameters()):
                values = torch.arange(parameter.numel(), dtype=torch.float32, device=parameter.device)
                values = (((values + 1 + index) % 29) - 14) / 120.0
                _ = parameter.copy_(values.reshape(parameter.shape).to(parameter.dtype))

    def _replay_record(self, record: Mapping[str, object]) -> dict[str, object]:
        data = cast(dict[str, object], record["data"])
        patch_data = cast(dict[str, object], data["patch"])
        patch = ContactPatch(
            body_part_id=int(patch_data["body_part_id"]),
            force_normal=float(patch_data["force_normal"]),
            force_shear=self._pair(patch_data["force_shear"]),
            velocity=self._triple(patch_data["velocity"]),
            contact_area=float(patch_data["contact_area"]),
            material_hint=int(patch_data["material_hint"]),
            timestamp_us=int(patch_data["timestamp_us"]),
        )

        filtered_contacts = self.router.route([patch])
        body = self.homunculus.lookup(patch.body_part_id)
        threshold_n = 0.01 / body.sensitivity

        base_output: dict[str, object] = {
            "sequence_id": int(record["sequence_id"]),
            "timestamp_us": int(record["timestamp_us"]),
            "body_part_id": patch.body_part_id,
            "routed": bool(filtered_contacts),
            "routing_threshold_n": round(threshold_n, 6),
        }

        if not filtered_contacts:
            return {
                **base_output,
                "rendering_tier": None,
                "cue_mask": None,
                "semantic_packet_hex": None,
                "shaped_sensation": None,
                "synthesis_command": None,
            }

        filtered = filtered_contacts[0]
        sensation = self.renderer.render([filtered])[patch.body_part_id]
        shaped = self._quantize_sensation(shape(sensation, body))
        translator = create_translator(filtered.rendering_tier)
        command = translator.translate(shaped, body)

        return {
            **base_output,
            "rendering_tier": filtered.rendering_tier,
            "cue_mask": filtered.cue_mask,
            "semantic_packet_hex": shaped.to_bytes().hex(),
            "shaped_sensation": self._serialize_sensation(shaped),
            "synthesis_command": self._serialize_command(command),
        }

    @staticmethod
    def _quantize_sensation(sensation: SensationParams) -> SensationParams:
        return SensationParams.from_bytes(sensation.to_bytes())

    @staticmethod
    def _record_patch_timestamp(record: Mapping[str, object]) -> int:
        data = cast(dict[str, object], record["data"])
        patch_data = cast(dict[str, object], data["patch"])
        return int(patch_data["timestamp_us"])

    @staticmethod
    def _pair(value: object) -> tuple[float, float]:
        parsed = cast(list[object], value)
        return float(parsed[0]), float(parsed[1])

    @staticmethod
    def _triple(value: object) -> tuple[float, float, float]:
        parsed = cast(list[object], value)
        return float(parsed[0]), float(parsed[1]), float(parsed[2])

    @staticmethod
    def _round(value: float) -> float:
        return round(float(value), 6)

    def _serialize_sensation(self, sensation: SensationParams) -> dict[str, object]:
        return {
            "impact_intensity": self._round(sensation.impact_intensity),
            "impact_sharpness": self._round(sensation.impact_sharpness),
            "impact_trigger": bool(sensation.impact_trigger),
            "resonance_intensity": self._round(sensation.resonance_intensity),
            "resonance_brightness": self._round(sensation.resonance_brightness),
            "resonance_sustain": self._round(sensation.resonance_sustain),
            "texture_roughness": self._round(sensation.texture_roughness),
            "texture_density": self._round(sensation.texture_density),
            "texture_depth": self._round(sensation.texture_depth),
            "slip_speed": self._round(sensation.slip_speed),
            "slip_direction": [
                self._round(sensation.slip_direction[0]),
                self._round(sensation.slip_direction[1]),
            ],
            "slip_grip": self._round(sensation.slip_grip),
            "pressure_magnitude": self._round(sensation.pressure_magnitude),
            "pressure_spread": self._round(sensation.pressure_spread),
        }

    def _serialize_command(self, command: SynthesisCommand) -> dict[str, object]:
        return {
            "impact_amplitude": self._round(command.impact_amplitude),
            "impact_frequency_hz": self._round(command.impact_frequency_hz),
            "impact_decay_ms": self._round(command.impact_decay_ms),
            "impact_fire": bool(command.impact_fire),
            "resonance_amplitude": self._round(command.resonance_amplitude),
            "resonance_frequency_hz": self._round(command.resonance_frequency_hz),
            "resonance_decay_ms": self._round(command.resonance_decay_ms),
            "texture_amplitude": self._round(command.texture_amplitude),
            "texture_center_hz": self._round(command.texture_center_hz),
            "texture_bandwidth_hz": self._round(command.texture_bandwidth_hz),
            "slip_amplitude": self._round(command.slip_amplitude),
            "slip_direction": [
                self._round(command.slip_direction[0]),
                self._round(command.slip_direction[1]),
            ],
            "slip_modulation_hz": self._round(command.slip_modulation_hz),
            "pressure_amplitude": self._round(command.pressure_amplitude),
            "pressure_frequency_hz": self._round(command.pressure_frequency_hz),
            "erm_duty_cycle": self._round(command.erm_duty_cycle),
        }
