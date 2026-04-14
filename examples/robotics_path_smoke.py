"""
HAPTOS Robotics Path Smoke Test

This example demonstrates the full canonical robotics path:
1. Sparse Sensor Ingress (Taxels -> ContactPatch)
2. HAPTOS Semantic Runtime (ContactPatch -> SensationParams)
3. Controller Observation (SensationParams -> ControllerObservation)
"""

import sys
from pathlib import Path
from typing import cast

# Ensure we can import from src
repo_root = Path(__file__).parent.parent
sys.path.append(str(repo_root))
sys.path.append(str(repo_root / "src"))

from src.haptos import Renderer
from src.robotics import (
    SparseSensorIngressAdapter,
    EmbodimentConfig,
    SurfaceConfig,
    TaxelConfig,
    SparseSensorFrame,
    SparseTaxelReading,
    ProprioFrame,
    SemanticObservationAdapter,
    ObservationMetadata
)
from src.robotics.controller_observation_adapter import NormalizationMode

def run_smoke_test():
    # 1. Setup Embodiment (Robot Hand Config)
    # In a real scenario, this would be loaded from a config file.
    embodiment = EmbodimentConfig(
        calibration_version="v1.0-smoke",
        surfaces={
            "index_tip": SurfaceConfig(
                surface_id="index_tip",
                body_part_id=10,
                fallback_body_part_id=10,
                robot_link_name="index_distal",
                source_frame_id="index_tip_frame",
                taxel_ids=("taxel_0",)
            )
        },
        taxels={
            "taxel_0": TaxelConfig(
                taxel_id="taxel_0",
                surface_id="index_tip",
                footprint_area_m2=0.0001
            )
        }
    )

    ingress = SparseSensorIngressAdapter(embodiment)
    
    # Use the public Renderer wrapper (v2 semantic runtime)
    renderer = Renderer(allow_untrained_fallback=True)
    
    observation_adapter = SemanticObservationAdapter()

    # 2. Simulate Robot Sensor Input (e.g., from a 1kHz control loop)
    sensor_frame = SparseSensorFrame(
        sequence_id=1,
        source_timestamp_us=1000000,
        ingress_timestamp_us=1001000,
        tactile=(
            SparseTaxelReading(taxel_id="taxel_0", raw_value=2.5),
        ),
        proprio=ProprioFrame(
            surface_velocities_m_s={"index_tip": (0.1, 0.0, 0.0)}
        )
    )

    print("\n--- HAPTOS Robotics Path Smoke Test ---")

    # Step A: Ingress (Taxels -> ContactPatch)
    # This handles calibration, aggregation, and SI-unit conversion.
    ingress_frames = ingress.adapt(sensor_frame, include_filtered_contact=True)
    print(f"Step A: Ingress produced {len(ingress_frames)} contact patches")

    for frame in ingress_frames:
        if frame.filtered_contact is None:
            continue

        # Step B: Semantic Runtime (ContactPatch -> SensationParams)
        # The renderer handles feature extraction and neural inference.
        sensations = renderer.render([frame.filtered_contact])
        sensation = sensations[frame.patch.body_part_id]
        print(f"Step B: Semantic Runtime generated sensation for body {sensation.body_part_id}")
        
        # Step C: Controller Observation (SensationParams -> ControllerObservation)
        # This derives controller-safe fields like slip_risk and load_trend.
        obs_metadata = ObservationMetadata(
            observation_timestamp_us=1002000,
            provenance_source="simulated",
            ingress_confidence=frame.metadata.overall_confidence,
            freshness_confidence=1.0,
            calibration_version=frame.metadata.calibration_version,
            normalization_mode=cast(NormalizationMode, frame.metadata.normalization_mode)
        )
        
        observation = observation_adapter.adapt(sensation, obs_metadata)
        
        print(f"Step C: Controller Observation derived:")
        print(f"      - Slip Risk: {observation.slip_risk:.4f}")
        print(f"      - Contact Present: {observation.contact_present}")
        print(f"      - Contact Transition: {observation.contact_transition}")
        print(f"      - Load Trend: {observation.load_trend}")
        print(f"      - Observation Latency: {observation.observation_latency_us} us")

    print("\n--- Smoke Test Complete ---")

if __name__ == "__main__":
    run_smoke_test()
