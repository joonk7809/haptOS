"""External-facing minimal controller stub for comparative grasp stabilization."""

from __future__ import annotations

from dataclasses import dataclass


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


@dataclass(frozen=True)
class ControllerFeedback:
    """Condition-normalized feedback surface consumed by the controller."""

    condition: str
    observation_latency_us: int
    contact_present: bool
    grip_load: float
    slip_indicator: float
    deformation_risk: float
    confidence: float


@dataclass(frozen=True)
class ControllerAction:
    """Minimal grip-only action emitted by the benchmark controller."""

    grip_command: float
    saturated: bool


class MinimalGraspStabilizationController:
    """Small deterministic grip controller kept outside core semantic modules."""

    def __init__(self) -> None:
        self._nominal_grip: float = 0.5
        self._current_grip: float = 0.5

    def reset(self, *, nominal_grip: float) -> None:
        self._nominal_grip = _clamp(nominal_grip, 0.05, 1.0)
        self._current_grip = self._nominal_grip

    def step(self, feedback: ControllerFeedback) -> ControllerAction:
        target = self._nominal_grip

        if feedback.condition == "no-feedback":
            target = self._nominal_grip
        elif not feedback.contact_present:
            target = max(self._nominal_grip, self._current_grip + 0.08)
        else:
            confidence = max(feedback.confidence, 0.25)
            target += 0.48 * feedback.slip_indicator * confidence
            target += 0.18 * max(0.0, 0.35 - feedback.grip_load)
            target -= 0.22 * feedback.deformation_risk
            if feedback.observation_latency_us > 10_000:
                target += 0.02

        grip_command = _clamp(target, 0.05, 1.0)
        self._current_grip = grip_command
        return ControllerAction(
            grip_command=grip_command,
            saturated=grip_command in {0.05, 1.0},
        )


__all__ = [
    "ControllerAction",
    "ControllerFeedback",
    "MinimalGraspStabilizationController",
]
