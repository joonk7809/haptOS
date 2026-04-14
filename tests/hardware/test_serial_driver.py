import sys
import types

import pytest

from src.core.schemas import CueParams, SensationParams
from src.hardware.serial_driver import SerialHardwareDriver
from src.hardware.driver_manager import DriverManager


class FakeSerialException(Exception):
    pass


class FakeSerialPort:
    def __init__(self, port, baudrate, timeout, write_timeout):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.write_timeout = write_timeout
        self.is_open = True
        self.writes = []
        self.read_queue = []

    def write(self, packet):
        self.writes.append(packet)

    def flush(self):
        return None

    def read(self, size=1):
        if self.read_queue:
            return self.read_queue.pop(0)
        return b""

    def close(self):
        self.is_open = False


@pytest.fixture
def fake_serial_module(monkeypatch):
    module = types.SimpleNamespace(Serial=FakeSerialPort, SerialException=FakeSerialException)
    monkeypatch.setitem(sys.modules, "serial", module)
    return module


def make_cue() -> CueParams:
    return CueParams(
        texture_grain_hz=100.0,
        texture_amplitude=0.5,
        shear_direction=(1.0, 0.0),
        shear_magnitude=0.2,
        weight_offset=0.5,
        impact_amplitude=0.1,
        impact_decay_ms=10.0,
        impact_frequency_hz=150.0,
        ring_amplitude=0.2,
        ring_decay_ms=40.0,
        trigger_impulse=False,
        timestamp_us=123456,
    )


def make_sensation() -> SensationParams:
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
        body_part_id=10,
        timestamp_us=654321,
    )


def test_serial_driver_sends_legacy_packet(fake_serial_module):
    driver = SerialHardwareDriver(port="COM3", baudrate=230400)
    assert driver.connect() is True

    success = driver.send_cue_params(make_cue())

    assert success is True
    tx = driver.get_tx_buffer()
    assert len(tx) == 1
    assert len(tx[0]["packet"]) == 52
    assert tx[0]["cue_params"].timestamp_us == 123456


def test_serial_driver_sends_sensation_packet(fake_serial_module):
    driver = SerialHardwareDriver(port="COM4", baudrate=115200)
    driver.connect()

    success = driver.send_sensation_params(make_sensation())

    assert success is True
    tx = driver.get_tx_buffer()
    assert len(tx) == 1
    assert len(tx[0]["packet"]) == 38
    decoded = SensationParams.from_bytes(tx[0]["packet"])
    assert decoded.body_part_id == 10


def test_serial_driver_ack_support(fake_serial_module):
    driver = SerialHardwareDriver(port="COM5", expect_ack=True)
    driver.connect()
    driver.serial.read_queue.append(b"\x06")

    success = driver.send_cue_params(make_cue())

    assert success is True
    assert driver.read_ack() is True


def test_driver_manager_registers_serial_driver(fake_serial_module):
    manager = DriverManager(driver_type="serial")
    manager.register_driver(10, port="COM7", config={"baudrate": 230400})

    assert 10 in manager.drivers
    assert isinstance(manager.drivers[10], SerialHardwareDriver)


def test_driver_manager_sends_semantic_serial_packets(fake_serial_module):
    manager = DriverManager(driver_type="serial")
    manager.register_driver(10, port="COM8")

    results = manager.send_all({10: make_sensation()})

    assert results[10] is True
    tx = manager.drivers[10].get_tx_buffer()
    assert len(tx) == 1
    assert len(tx[0]["packet"]) == 38


def test_serial_driver_requires_pyserial(monkeypatch):
    monkeypatch.delitem(sys.modules, "serial", raising=False)

    original_import = __import__

    def fake_import(name, *args, **kwargs):
        if name == "serial":
            raise ModuleNotFoundError("No module named 'serial'")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", fake_import)

    driver = SerialHardwareDriver(port="COM9")
    with pytest.raises(ModuleNotFoundError, match="pyserial is required"):
        driver.connect()
