"""Deterministic robotics streaming runtime and replay path."""

# pyright: reportArgumentType=false, reportReturnType=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportImplicitOverride=false

from __future__ import annotations

from dataclasses import dataclass, field
from typing import cast

from src.core.schemas import ContactPatch, SensationParams
from src.hardware.translators import create_translator
from src.inference.sensation_lookup import SensationLookupTable
from src.robotics.controller_observation_adapter import build_policy_summary
from src.robotics.evaluation_harness import TraceReplayHarness
from src.rendering.somatotopic_shaper import shape
from src.routing.contact_prioritizer import ContactPrioritizer, PrioritizedContact, PrioritizerConfig


@dataclass
class StreamRuntimeConfig:
    """Deterministic runtime policy for robotics stream processing."""

    hold_timeout_us: int = 20_000
    max_processing_contacts: int = 8
    prioritizer: PrioritizerConfig = field(default_factory=PrioritizerConfig)


@dataclass
class _ActiveIngressState:
    patch: ContactPatch
    metadata: dict[str, object]
    last_update_timestamp_us: int
    last_update_sequence_id: int


class DeterministicStreamingRuntime(TraceReplayHarness):
    """Replay normalized ingress records through the canonical semantic stack."""

    config: StreamRuntimeConfig
    prioritizer: ContactPrioritizer
    lookup_table: SensationLookupTable

    def __init__(
        self,
        *,
        config: StreamRuntimeConfig | None = None,
        model_seed: int = 7,
        onset_debounce_ms: float = 30.0,
    ):
        super().__init__(model_seed=model_seed, onset_debounce_ms=onset_debounce_ms)
        self.config = config or StreamRuntimeConfig()
        self.prioritizer = ContactPrioritizer(self.homunculus, self.config.prioritizer)
        self.lookup_table = SensationLookupTable()
        self._active_states: dict[int, _ActiveIngressState] = {}
        self._runtime_log: list[dict[str, object]] = []
        self._previous_sequence_id: int | None = None
        self._previous_timestamp_us: int | None = None

    def reset(self) -> None:
        super().reset()
        self.prioritizer.reset()
        self._active_states.clear()
        self._runtime_log = []
        self._previous_sequence_id = None
        self._previous_timestamp_us = None

    def replay_stream(self, trace: dict[str, object]) -> dict[str, object]:
        """Replay a normalized ingress stream with deterministic policy decisions."""
        if trace.get("version") != "replay_contract.v1":
            raise ValueError("Trace version must be replay_contract.v1")

        self.reset()
        outputs: list[dict[str, object]] = []

        for record in cast(list[dict[str, object]], trace.get("records", [])):
            outputs.append(self._process_record(record))

        return {
            "trace_id": trace["trace_id"],
            "version": trace["version"],
            "metadata": trace.get("metadata", {}),
            "outputs": outputs,
            "runtime_log": list(self._runtime_log),
        }

    def _process_record(self, record: dict[str, object]) -> dict[str, object]:
        sequence_id = int(record["sequence_id"])
        timestamp_us = int(record["timestamp_us"])
        degradations: list[dict[str, object]] = []

        if record.get("stage") != self.SUPPORTED_STAGE:
            raise ValueError(f"Unsupported replay stage: {record.get('stage')}")

        accepted = self._accept_ordered_record(sequence_id, timestamp_us, degradations)
        if not accepted:
            output = {
                "sequence_id": sequence_id,
                "timestamp_us": timestamp_us,
                "accepted": False,
                "active_body_part_ids": sorted(self._active_states),
                "rendered_contacts": [],
                "contact_events": [],
                "aggregation_summary": self._aggregation_summary([], [], []),
                "degradations": degradations,
            }
            self._runtime_log.extend(degradations)
            return output

        data = cast(dict[str, object], record["data"])
        metadata = cast(dict[str, object], data.get("metadata", {}))
        patch = self._patch_from_record(data)

        if metadata.get("normalization_mode") == "held":
            self._log_degradation(
                degradations,
                kind="stale_input",
                sequence_id=sequence_id,
                timestamp_us=timestamp_us,
                body_part_id=patch.body_part_id,
                details={"normalization_mode": "held"},
            )

        self._active_states[patch.body_part_id] = _ActiveIngressState(
            patch=patch,
            metadata=metadata,
            last_update_timestamp_us=timestamp_us,
            last_update_sequence_id=sequence_id,
        )

        contact_events = self._expire_stale_states(timestamp_us, degradations)
        rendered_contacts, aggregation_summary = self._render_active_contacts(
            timestamp_us,
            sequence_id,
            degradations,
        )
        self._runtime_log.extend(degradations)

        return {
            "sequence_id": sequence_id,
            "timestamp_us": timestamp_us,
            "accepted": True,
            "active_body_part_ids": sorted(self._active_states),
            "rendered_contacts": rendered_contacts,
            "contact_events": contact_events,
            "aggregation_summary": aggregation_summary,
            "degradations": degradations,
        }

    def _accept_ordered_record(
        self,
        sequence_id: int,
        timestamp_us: int,
        degradations: list[dict[str, object]],
    ) -> bool:
        if self._previous_sequence_id is not None and sequence_id <= self._previous_sequence_id:
            self._log_degradation(
                degradations,
                kind="reordered_event",
                sequence_id=sequence_id,
                timestamp_us=timestamp_us,
                details={
                    "reason": "sequence_id_not_strictly_increasing",
                    "previous_sequence_id": self._previous_sequence_id,
                },
            )
            return False

        if self._previous_timestamp_us is not None and timestamp_us <= self._previous_timestamp_us:
            self._log_degradation(
                degradations,
                kind="reordered_event",
                sequence_id=sequence_id,
                timestamp_us=timestamp_us,
                details={
                    "reason": "timestamp_not_strictly_increasing",
                    "previous_timestamp_us": self._previous_timestamp_us,
                },
            )
            return False

        self._previous_sequence_id = sequence_id
        self._previous_timestamp_us = timestamp_us
        return True

    def _expire_stale_states(
        self,
        timestamp_us: int,
        degradations: list[dict[str, object]],
    ) -> list[dict[str, object]]:
        stale_ids = sorted([
            body_part_id
            for body_part_id, state in self._active_states.items()
            if timestamp_us - state.last_update_timestamp_us > self.config.hold_timeout_us
        ])

        contact_events: list[dict[str, object]] = []

        for body_part_id in stale_ids:
            state = self._active_states.pop(body_part_id)
            contact_events.append(self._contact_event(
                event="contact_lost",
                state=state,
                timestamp_us=timestamp_us,
            ))
            self._log_degradation(
                degradations,
                kind="contact_loss",
                sequence_id=state.last_update_sequence_id,
                timestamp_us=timestamp_us,
                body_part_id=body_part_id,
                details={
                    "reason": "stale_timeout_exceeded",
                    "staleness_us": timestamp_us - state.last_update_timestamp_us,
                    "hold_timeout_us": self.config.hold_timeout_us,
                },
            )

        return contact_events

    def _render_active_contacts(
        self,
        timestamp_us: int,
        sequence_id: int,
        degradations: list[dict[str, object]],
    ) -> tuple[list[dict[str, object]], dict[str, object]]:
        filtered_contacts = self.router.route(
            [state.patch for _, state in sorted(self._active_states.items())]
        )
        prioritized = self.prioritizer.prioritize(filtered_contacts, timestamp_us / 1_000_000.0)
        prioritized = self._deterministic_priority_order(prioritized)
        selected = prioritized[: self.config.max_processing_contacts]
        dropped = prioritized[self.config.max_processing_contacts :]

        for prioritized_contact in dropped:
            self._log_degradation(
                degradations,
                kind="load_shed",
                sequence_id=sequence_id,
                timestamp_us=timestamp_us,
                body_part_id=prioritized_contact.contact.patch.body_part_id,
                details={
                    "priority_score": round(prioritized_contact.priority_score, 6),
                    "processing_tier": prioritized_contact.processing_tier,
                },
            )

        selected_contacts = {pc.contact.patch.body_part_id: pc for pc in selected}
        neural_contacts = [pc.contact for pc in selected if pc.processing_tier in (1, 2)]
        neural_sensations = self.renderer.render(neural_contacts) if neural_contacts else {}

        outputs: list[dict[str, object]] = []
        routed_ids = {contact.patch.body_part_id for contact in filtered_contacts}
        active_items = sorted(self._active_states.items())

        for body_part_id, state in active_items:
            age_us = timestamp_us - state.last_update_timestamp_us
            output = self._base_contact_output(
                sequence_id=sequence_id,
                timestamp_us=timestamp_us,
                state=state,
                staleness_us=age_us,
                held=age_us > 0,
                routed=body_part_id in routed_ids,
            )

            prioritized_contact = selected_contacts.get(body_part_id)
            if prioritized_contact is None:
                if body_part_id in routed_ids:
                    output["policy_decision"] = "dropped"
                outputs.append(output)
                continue

            output["priority_score"] = round(prioritized_contact.priority_score, 6)
            output["processing_tier"] = prioritized_contact.processing_tier
            output["policy_decision"] = "lookup" if prioritized_contact.processing_tier == 3 else "neural"

            sensation = self._sensation_for_contact(prioritized_contact, neural_sensations)
            body = self.homunculus.lookup(body_part_id)
            shaped = self._quantize_sensation(shape(sensation, body))
            translator = create_translator(prioritized_contact.contact.rendering_tier)
            command = translator.translate(shaped, body)

            output.update(
                {
                    "rendering_tier": prioritized_contact.contact.rendering_tier,
                    "cue_mask": prioritized_contact.contact.cue_mask,
                    "semantic_packet_hex": shaped.to_bytes().hex(),
                    "shaped_sensation": self._serialize_sensation(shaped),
                    "synthesis_command": self._serialize_command(command),
                    "field_provenance": self._field_provenance(state.metadata),
                    "overall_confidence": round(float(state.metadata.get("overall_confidence", 1.0)), 6),
                    "defaults_applied": list(cast(tuple[str, ...], state.metadata.get("defaults_applied", ()))),
                    "calibration_version": str(state.metadata.get("calibration_version", "")),
                    "normalization_mode": str(state.metadata.get("normalization_mode", "measured")),
                    "policy": self._contact_policy(state, contact_present=True),
                }
            )
            outputs.append(output)

        return outputs, self._aggregation_summary(selected, dropped, prioritized)

    def _base_contact_output(
        self,
        *,
        sequence_id: int,
        timestamp_us: int,
        state: _ActiveIngressState,
        staleness_us: int,
        held: bool,
        routed: bool,
    ) -> dict[str, object]:
        body = self.homunculus.lookup(state.patch.body_part_id)
        return {
            "sequence_id": sequence_id,
            "timestamp_us": timestamp_us,
            "body_part_id": state.patch.body_part_id,
            "source_sequence_id": state.last_update_sequence_id,
            "source_timestamp_us": state.patch.timestamp_us,
            "routed": routed,
            "rendering_tier": None,
            "cue_mask": None,
            "routing_threshold_n": round(0.01 / body.sensitivity, 6),
            "processing_tier": None,
            "priority_score": None,
            "policy_decision": "held" if held else "fresh",
            "field_provenance": self._field_provenance(state.metadata),
            "overall_confidence": round(float(state.metadata.get("overall_confidence", 1.0)), 6),
            "defaults_applied": list(cast(tuple[str, ...], state.metadata.get("defaults_applied", ()))),
            "calibration_version": str(state.metadata.get("calibration_version", "")),
            "normalization_mode": str(state.metadata.get("normalization_mode", "measured")),
            "input_policy": {
                "normalization_mode": state.metadata.get("normalization_mode", "measured"),
                "staleness_us": staleness_us,
                "held": held,
            },
            "policy": self._contact_policy(state, contact_present=True),
            "semantic_packet_hex": None,
            "shaped_sensation": None,
            "synthesis_command": None,
        }

    @staticmethod
    def _field_provenance(metadata: dict[str, object]) -> dict[str, str]:
        return cast(dict[str, str], metadata.get("field_provenance", {}))

    def _contact_policy(self, state: _ActiveIngressState, *, contact_present: bool) -> dict[str, object]:
        overall_confidence = float(state.metadata.get("overall_confidence", 1.0))
        return build_policy_summary(
            contact_present=contact_present,
            contact_transition="stay" if contact_present else "none",
            provenance_source="replay",
            confidence_basis="overall_confidence",
            confidence_value=overall_confidence,
            confidence_sources={"overall_confidence": overall_confidence},
            normalization_mode=str(state.metadata.get("normalization_mode", "measured")),
            defaults_applied=cast(tuple[str, ...], state.metadata.get("defaults_applied", ())),
            calibration_version=str(state.metadata.get("calibration_version", "")),
        )

    @staticmethod
    def _contact_event(
        *,
        event: str,
        state: _ActiveIngressState,
        timestamp_us: int,
    ) -> dict[str, object]:
        return {
            "event": event,
            "body_part_id": state.patch.body_part_id,
            "source_sequence_id": state.last_update_sequence_id,
            "source_timestamp_us": state.patch.timestamp_us,
            "timestamp_us": timestamp_us,
            "contact_present": False,
            "contact_state": "lost",
            "contact_transition": "exit",
            "field_provenance": cast(dict[str, str], state.metadata.get("field_provenance", {})),
            "overall_confidence": round(float(state.metadata.get("overall_confidence", 1.0)), 6),
            "defaults_applied": list(cast(tuple[str, ...], state.metadata.get("defaults_applied", ()))),
            "calibration_version": str(state.metadata.get("calibration_version", "")),
            "normalization_mode": str(state.metadata.get("normalization_mode", "measured")),
        }

    @staticmethod
    def _deterministic_priority_order(
        prioritized: list[PrioritizedContact],
    ) -> list[PrioritizedContact]:
        return sorted(
            prioritized,
            key=lambda item: (
                -item.priority_score,
                item.contact.patch.body_part_id,
                item.contact.patch.timestamp_us,
            ),
        )

    def _aggregation_summary(
        self,
        selected: list[PrioritizedContact],
        dropped: list[PrioritizedContact],
        prioritized: list[PrioritizedContact],
    ) -> dict[str, object]:
        return {
            "active_contact_count": len(self._active_states),
            "selected_contact_count": len(selected),
            "dropped_contact_count": len(dropped),
            "selected_body_part_ids": [contact.contact.patch.body_part_id for contact in selected],
            "dropped_body_part_ids": [contact.contact.patch.body_part_id for contact in dropped],
            "priority_order_body_part_ids": [contact.contact.patch.body_part_id for contact in prioritized],
            "policy": {
                "multi_finger_policy": "independent_per_body_part",
                "contradiction_policy": "preserve_all_inputs",
                "budget_policy": "drop_lowest_priority",
                "tie_break_order": [
                    "priority_score_desc",
                    "body_part_id_asc",
                    "timestamp_us_asc",
                ],
                "ownership": (
                    "HAPTOS aggregates contacts, provenance, and budgeted selection; the downstream controller "
                    "owns multimodal fusion, policy state, and actions."
                ),
            },
        }

    def _sensation_for_contact(
        self,
        prioritized_contact: PrioritizedContact,
        neural_sensations: dict[int, SensationParams],
    ) -> SensationParams:
        body_part_id = prioritized_contact.contact.patch.body_part_id
        if prioritized_contact.processing_tier == 3:
            return self.lookup_table.lookup(prioritized_contact.contact)
        return neural_sensations[body_part_id]

    def _patch_from_record(self, data: dict[str, object]) -> ContactPatch:
        patch_data = cast(dict[str, object], data["patch"])
        return ContactPatch(
            body_part_id=int(patch_data["body_part_id"]),
            force_normal=float(patch_data["force_normal"]),
            force_shear=self._pair(patch_data["force_shear"]),
            velocity=self._triple(patch_data["velocity"]),
            contact_area=float(patch_data["contact_area"]),
            material_hint=int(patch_data["material_hint"]),
            timestamp_us=int(patch_data["timestamp_us"]),
        )

    @staticmethod
    def _log_degradation(
        degradations: list[dict[str, object]],
        *,
        kind: str,
        sequence_id: int,
        timestamp_us: int,
        body_part_id: int | None = None,
        details: dict[str, object] | None = None,
    ) -> None:
        degradation = {
            "kind": kind,
            "sequence_id": sequence_id,
            "timestamp_us": timestamp_us,
            "body_part_id": body_part_id,
            "details": details or {},
        }
        degradations.append(degradation)
