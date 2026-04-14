"""haptos.Renderer - public semantic rendering wrapper."""

from typing import List, Dict, Optional
from pathlib import Path
import time

from core.schemas import FilteredContact, SensationParams
from inference.neural_renderer_v2 import NeuralRendererService_v2


class Renderer:
    """
    Neural renderer for public semantic haptic generation.

    Example:
        >>> renderer = Renderer()
        >>> sensations = renderer.render(filtered_contacts)
        >>> print(f"Generated {len(sensations)} sensation parameter sets")

    Args:
        model_path: Path to v2 model checkpoint (default: auto-detect)
        device: Device for inference ('cpu' or 'cuda', default: 'cpu')
        onset_debounce_ms: Minimum onset debounce window
        allow_untrained_fallback: If True, use an untrained v2 model when no checkpoint exists
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = 'cpu',
        onset_debounce_ms: float = 30.0,
        allow_untrained_fallback: bool = True,
    ):
        """Initialize renderer with the canonical v2 model."""
        resolved_model_path = self._resolve_model_path(model_path, allow_untrained_fallback)
        self._renderer = NeuralRendererService_v2(
            model_path=resolved_model_path,
            device=device,
            onset_debounce_ms=onset_debounce_ms,
        )

        self.device = device
        self.onset_debounce_ms = onset_debounce_ms
        self.model_path = resolved_model_path
        self.using_trained_model = resolved_model_path is not None
        self.total_render_calls = 0
        self.total_contacts = 0
        self.total_channels_rendered = 0
        self.total_inference_time_ms = 0.0

        print(f"✓ Renderer initialized")
        print(f"  Pipeline: v2 semantic renderer")
        print(f"  Model: {Path(resolved_model_path).name if resolved_model_path else 'untrained fallback'}")
        print(f"  Device: {device}")

    def render(
        self,
        filtered_contacts: List[FilteredContact],
    ) -> Dict[int, SensationParams]:
        """
        Render sensation parameters from filtered contacts.

        Args:
            filtered_contacts: List of FilteredContact from router

        Returns:
            Dict mapping body_part_id → SensationParams
        """
        start = time.perf_counter()
        sensations = self._renderer.render(filtered_contacts)
        duration_ms = (time.perf_counter() - start) * 1000.0

        self.total_render_calls += 1
        self.total_contacts += len(filtered_contacts)
        self.total_channels_rendered += len(sensations)
        self.total_inference_time_ms += duration_ms

        return sensations

    def reset(self):
        """
        Reset renderer state.

        Clears all feature extractor and onset detector state.
        Useful when starting a new simulation run.
        """
        self._renderer.reset()
        self.total_render_calls = 0
        self.total_contacts = 0
        self.total_channels_rendered = 0
        self.total_inference_time_ms = 0.0

    def get_stats(self) -> dict:
        """
        Get rendering statistics.

        Returns:
            Dict with:
            - total_inferences: Number of render calls
            - avg_inference_time_ms: Average inference time
            - contacts_rendered: Total contacts processed
            - channels_rendered: Total body-part sensations returned
            - using_trained_model: Whether a checkpoint-backed model is loaded
        """
        avg_inference_time_ms = (
            self.total_inference_time_ms / self.total_render_calls
            if self.total_render_calls > 0 else 0.0
        )
        return {
            "total_inferences": self.total_render_calls,
            "total_renders": self.total_render_calls,
            "contacts_rendered": self.total_contacts,
            "channels_rendered": self.total_channels_rendered,
            "active_contacts": self.total_contacts,
            "avg_inference_time_ms": avg_inference_time_ms,
            "using_trained_model": self.using_trained_model,
            "model_info": self._renderer.get_model_info(),
        }

    def load_model(self, model_path: str):
        """
        Load a different v2 model checkpoint.

        Args:
            model_path: Path to .pt checkpoint file
        """
        model_file = Path(model_path)
        if not model_file.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")

        self._renderer = NeuralRendererService_v2(
            model_path=str(model_file),
            device=self.device,
            onset_debounce_ms=self.onset_debounce_ms,
        )
        self.model_path = str(model_file)
        self.using_trained_model = True
        print(f"✓ Loaded v2 model: {model_file.name}")

    def _resolve_model_path(self, model_path: Optional[str], allow_untrained_fallback: bool) -> Optional[str]:
        if model_path is not None:
            model_file = Path(model_path)
            if not model_file.exists():
                raise FileNotFoundError(f"Model not found: {model_path}")
            return str(model_file)

        default_candidates = [
            Path("models/checkpoints/nn_v2_best.pt"),
            Path("models/nn_v2_best.pt"),
        ]
        for candidate in default_candidates:
            if candidate.exists():
                return str(candidate)

        if allow_untrained_fallback:
            return None

        raise FileNotFoundError("No v2 model checkpoint found and untrained fallback disabled")

    def __repr__(self) -> str:
        """String representation."""
        stats = self.get_stats()
        return (
            f"Renderer(device={self.device}, "
            f"inferences={stats.get('total_inferences', 0)})"
        )
