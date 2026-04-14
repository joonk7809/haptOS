import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_public_semantic_renderer_and_driver_smoke():
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")

    script = """
import haptos

renderer = haptos.Renderer()
driver = haptos.Driver(driver_type='mock')
driver.register(body_part_id=10, port='MOCK_INDEX', config={'simulate_latency': False})

patch = haptos.ContactPatch(
    body_part_id=10,
    force_normal=2.0,
    force_shear=(0.2, 0.0),
    velocity=(0.0, 0.0, 0.0),
    contact_area=0.0002,
    material_hint=1,
    timestamp_us=1000000,
)
filtered = haptos.FilteredContact(
    patch=patch,
    rendering_tier=1,
    cue_mask=haptos.FilteredContact.CUE_ALL,
)

sensations = renderer.render([filtered])
assert 10 in sensations
assert isinstance(sensations[10], haptos.SensationParams)

results = driver.send(sensations)
assert results[10] is True

tx_buffer = driver._manager.drivers[10].get_tx_buffer()
assert len(tx_buffer) == 1
packet_record = tx_buffer[0]
assert len(packet_record['packet']) == 38
assert 'sensation_params' in packet_record
assert 'synthesis_command' in packet_record

decoded = haptos.SensationParams.from_bytes(packet_record['packet'])
assert decoded.body_part_id == 10
assert decoded.timestamp_us == packet_record['sensation_params'].timestamp_us

stats = renderer.get_stats()
assert stats['total_inferences'] == 1
assert stats['channels_rendered'] == 1
"""

    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT / "src",
        env=env,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr or result.stdout
