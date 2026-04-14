from pathlib import Path
import subprocess

from src.core.schemas import SensationParams


ROOT = Path(__file__).resolve().parents[2]


def build_verifier(tmp_path: Path) -> Path:
    binary = tmp_path / "verify_sensation_synth"
    source = ROOT / "tests" / "verify_sensation_synth.cpp"
    result = subprocess.run(
        ["c++", "-std=c++17", str(source), "-o", str(binary)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    return binary


def test_firmware_sensation_synth_mapping(tmp_path):
    binary = build_verifier(tmp_path)

    packet = SensationParams(
        impact_intensity=0.7,
        impact_sharpness=0.5,
        impact_trigger=True,
        resonance_intensity=0.25,
        resonance_brightness=0.25,
        resonance_sustain=0.5,
        texture_roughness=0.5,
        texture_density=0.25,
        texture_depth=0.8,
        slip_speed=0.5,
        slip_direction=(1.0, 0.0),
        slip_grip=0.5,
        pressure_magnitude=0.8,
        pressure_spread=0.4,
        body_part_id=8,
        timestamp_us=99,
    ).to_bytes()

    packet_file = tmp_path / "packet.bin"
    packet_file.write_bytes(packet)

    result = subprocess.run(
        [str(binary), str(packet_file)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    output = result.stdout

    assert "IMPACT_FREQ=260.000000" in output
    assert "RESONANCE_FREQ=140.000000" in output
    assert "TEXTURE_FREQ=140.000000" in output
    assert "PRESSURE_GAIN=0.679814" in output or "PRESSURE_GAIN=0.680" in output
    assert "IMPACT_TRIGGER=1" in output
