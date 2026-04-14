from pathlib import Path
import subprocess
import sys

from src.core.schemas import SensationParams


ROOT = Path(__file__).resolve().parents[2]


def build_verifier(tmp_path: Path) -> Path:
    binary = tmp_path / "verify_sensation_protocol"
    source = ROOT / "tests" / "verify_sensation_protocol.cpp"
    result = subprocess.run(
        ["c++", "-std=c++17", str(source), "-o", str(binary)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    return binary


def test_firmware_sensation_protocol_round_trip(tmp_path):
    binary = build_verifier(tmp_path)

    packet = SensationParams(
        impact_intensity=0.5,
        impact_sharpness=0.75,
        impact_trigger=True,
        resonance_intensity=0.4,
        resonance_brightness=0.25,
        resonance_sustain=0.6,
        texture_roughness=0.3,
        texture_density=0.2,
        texture_depth=0.7,
        slip_speed=0.8,
        slip_direction=(0.5, -0.5),
        slip_grip=0.1,
        pressure_magnitude=0.9,
        pressure_spread=0.45,
        body_part_id=17,
        timestamp_us=12345678,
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
    assert "BODY_PART=17" in output
    assert "TIMESTAMP=12345678" in output
    assert "IMPACT_TRIGGER=1" in output


def test_firmware_sensation_protocol_rejects_bad_checksum(tmp_path):
    binary = build_verifier(tmp_path)

    packet = bytearray(
        SensationParams(
            impact_intensity=0.2,
            impact_sharpness=0.3,
            impact_trigger=False,
            resonance_intensity=0.1,
            resonance_brightness=0.2,
            resonance_sustain=0.3,
            texture_roughness=0.4,
            texture_density=0.5,
            texture_depth=0.6,
            slip_speed=0.7,
            slip_direction=(1.0, 0.0),
            slip_grip=0.2,
            pressure_magnitude=0.3,
            pressure_spread=0.4,
            body_part_id=4,
            timestamp_us=42,
        ).to_bytes()
    )
    packet[-1] ^= 0xFF

    packet_file = tmp_path / "bad_packet.bin"
    packet_file.write_bytes(packet)

    result = subprocess.run(
        [str(binary), str(packet_file)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "parse failed" in result.stderr
