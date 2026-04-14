import time
import types

from src.core.schemas import SensationParams
from src.hardware import multi_driver_manager as mdm
from src.hardware.body_segments import BodySegment, get_segment_count


class FakeSerialPort:
    def __init__(self, port, baudrate, timeout, write_timeout):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.write_timeout = write_timeout
        self.is_open = True
        self.writes = []

    def write(self, packet):
        self.writes.append(packet)

    def close(self):
        self.is_open = False


def make_sensation(body_part_id: int, timestamp_us: int) -> SensationParams:
    return SensationParams(
        impact_intensity=0.4,
        impact_sharpness=0.6,
        impact_trigger=True,
        resonance_intensity=0.2,
        resonance_brightness=0.4,
        resonance_sustain=0.5,
        texture_roughness=0.3,
        texture_density=0.4,
        texture_depth=0.5,
        slip_speed=0.2,
        slip_direction=(1.0, 0.0),
        slip_grip=0.3,
        pressure_magnitude=0.6,
        pressure_spread=0.4,
        body_part_id=body_part_id,
        timestamp_us=timestamp_us,
    )


def test_body_segment_coverage_matches_spec():
    counts = get_segment_count()
    assert sum(counts.values()) == 118
    assert counts[BodySegment.LEFT_ARM] == 30
    assert counts[BodySegment.RIGHT_ARM] == 30
    assert counts[BodySegment.TORSO] == 12


def install_fake_serial(monkeypatch):
    fake_module = types.SimpleNamespace(Serial=FakeSerialPort, SerialException=Exception)
    monkeypatch.setattr(mdm, "serial", fake_module)


def test_multi_driver_connects_all(monkeypatch):
    install_fake_serial(monkeypatch)

    manager = mdm.MultiDriverManager(
        [
            mdm.DriverConfig(BodySegment.LEFT_ARM, "COM1"),
            mdm.DriverConfig(BodySegment.TORSO, "COM2", baud_rate=115200),
        ]
    )

    results = manager.connect_all()

    assert results[BodySegment.LEFT_ARM] is True
    assert results[BodySegment.TORSO] is True

    status = manager.get_status()
    assert status[BodySegment.LEFT_ARM]["connected"] is True
    assert status[BodySegment.TORSO]["connected"] is True

    manager.disconnect_all()


def test_multi_driver_routes_packets_to_correct_segments(monkeypatch):
    install_fake_serial(monkeypatch)

    manager = mdm.MultiDriverManager(
        [
            mdm.DriverConfig(BodySegment.LEFT_ARM, "COM3"),
            mdm.DriverConfig(BodySegment.TORSO, "COM4", baud_rate=115200),
        ]
    )
    manager.connect_all()

    sensations = {
        "left_index_tip": make_sensation(body_part_id=16, timestamp_us=1000),
        "torso_chest_upper": make_sensation(body_part_id=0, timestamp_us=2000),
    }

    manager.send(sensations)
    time.sleep(0.05)

    left_driver = manager.drivers[BodySegment.LEFT_ARM]
    torso_driver = manager.drivers[BodySegment.TORSO]

    assert left_driver.packets_sent == 1
    assert torso_driver.packets_sent == 1
    assert len(left_driver.serial.writes) == 1
    assert len(torso_driver.serial.writes) == 1

    left_packet = left_driver.serial.writes[0]
    torso_packet = torso_driver.serial.writes[0]

    assert left_packet[3] == manager._body_part_to_id["left_index_tip"]
    assert torso_packet[3] == manager._body_part_to_id["torso_chest_upper"]

    manager.disconnect_all()


def test_multi_driver_ignores_unconfigured_segments(monkeypatch):
    install_fake_serial(monkeypatch)

    manager = mdm.MultiDriverManager([mdm.DriverConfig(BodySegment.LEFT_ARM, "COM5")])
    manager.connect_all()

    sensations = {
        "left_index_tip": make_sensation(body_part_id=16, timestamp_us=1000),
        "right_index_tip": make_sensation(body_part_id=16, timestamp_us=2000),
    }

    manager.send(sensations)
    time.sleep(0.05)

    left_driver = manager.drivers[BodySegment.LEFT_ARM]
    assert left_driver.packets_sent == 1
    assert len(left_driver.serial.writes) == 1

    manager.disconnect_all()


def test_multi_driver_reset_statistics(monkeypatch):
    install_fake_serial(monkeypatch)

    manager = mdm.MultiDriverManager([mdm.DriverConfig(BodySegment.LEFT_ARM, "COM6")])
    manager.connect_all()
    manager.send({"left_index_tip": make_sensation(body_part_id=16, timestamp_us=3000)})
    time.sleep(0.05)

    manager.reset_statistics()
    status = manager.get_status()

    assert status[BodySegment.LEFT_ARM]["packets_sent"] == 0
    assert status[BodySegment.LEFT_ARM]["packets_dropped"] == 0

    manager.disconnect_all()
