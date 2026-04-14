"""
HAPTOS public package.

Ground truth:
    HAPTOS centers the semantic v2 architecture around `SensationParams`.

Canonical architecture:
    ContactPatch -> FilteredContact -> SensationParams -> shaping -> translator -> hardware/runtime

Current state:
    The public `haptos.Renderer` and `haptos.Driver` wrappers now use the
    semantic runtime by default. Legacy `CueParams` remain exported only for
    compatibility with older tests and migration paths.

What to trust today:
    - Semantic schemas: `ContactPatch`, `FilteredContact`, `SensationParams`, `SynthesisCommand`
    - Canonical internals: `inference.neural_renderer_v2`, `rendering.somatotopic_shaper`,
      `hardware.translators`
    - Repo truth docs: `AGENTS.md`, `ARCHITECTURE.md`, `docs/MISSION.md`
"""

__version__ = "0.3.0"
__author__ = "HAPTOS Team"
__license__ = "MIT"

# Public API imports
from .simulation import Simulation
from .renderer import Renderer
from .driver import Driver
from .homunculus import Homunculus

# Core data structures
from core.schemas import ContactPatch, FilteredContact, SensationParams, SynthesisCommand, CueParams

# Convenience functions
from .quickstart import demo, calibrate_user

__all__ = [
    # Main API classes
    "Simulation",
    "Renderer",
    "Driver",
    "Homunculus",

    # Canonical schemas
    "ContactPatch",
    "FilteredContact",
    "SensationParams",
    "SynthesisCommand",

    # Legacy compatibility
    "CueParams",

    # Convenience
    "demo",
    "calibrate_user",

    # Metadata
    "__version__",
]
