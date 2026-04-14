"""Serial hardware driver for Teensy/runtime transport."""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Optional
import importlib
import time

try:
    from src.core.schemas import CueParams, SensationParams, SynthesisCommand
except ModuleNotFoundError:  # pragma: no cover - installed-package fallback
    from core.schemas import CueParams, SensationParams, SynthesisCommand


class SerialHardwareDriver:
    """Real serial transport driver backed by pyserial."""

    def __init__(
        self,
        port: str,
        baudrate: int = 115200,
        timeout: float = 1.0,
        write_timeout: float = 1.0,
        expect_ack: bool = False,
    ):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.write_timeout = write_timeout
        self.expect_ack = expect_ack

        self.serial = None
        self.is_connected = False

        self.tx_buffer: deque = deque()
        self.rx_buffer: deque = deque()

        self.packets_sent = 0
        self.packets_received = 0
        self.packets_dropped = 0
        self.total_latency_ms = 0.0

        print("✓ Serial Hardware Driver initialized")
        print(f"  Port: {port}")
        print(f"  Baud: {baudrate}")
        print(f"  Expect ACK: {'ON' if expect_ack else 'OFF'}")

    def connect(self) -> bool:
        serial_module = self._load_serial_module()
        try:
            self.serial = serial_module.Serial(
                port=self.port,
                baudrate=self.baudrate,
                timeout=self.timeout,
                write_timeout=self.write_timeout,
            )
            self.is_connected = True
            print(f"✓ Connected to {self.port}")
            return True
        except serial_module.SerialException:
            self.is_connected = False
            raise

    def disconnect(self):
        self.is_connected = False
        if self.serial is not None and getattr(self.serial, "is_open", False):
            self.serial.close()
        self.tx_buffer.clear()
        self.rx_buffer.clear()
        print(f"✓ Disconnected from {self.port}")

    def send_cue_params(self, cue_params: CueParams) -> bool:
        return self._send_packet(cue_params.to_bytes(), {"cue_params": cue_params})

    def send_sensation_params(
        self,
        sensation: SensationParams,
        synthesis_command: Optional[SynthesisCommand] = None,
    ) -> bool:
        metadata: Dict[str, Any] = {"sensation_params": sensation}
        if synthesis_command is not None:
            metadata["synthesis_command"] = synthesis_command
        return self._send_packet(sensation.to_bytes(), metadata)

    def _send_packet(self, packet: bytes, metadata: Dict[str, Any]) -> bool:
        if not self.is_connected or self.serial is None:
            raise RuntimeError("Driver not connected")

        start = time.perf_counter()
        self.serial.write(packet)
        if hasattr(self.serial, "flush"):
            self.serial.flush()
        self.total_latency_ms += (time.perf_counter() - start) * 1000.0

        ack = None
        if self.expect_ack:
            raw = self.serial.read(1)
            if raw:
                ack = raw[0] == 0x06
                self.rx_buffer.append(raw[0])
                self.packets_received += 1
            else:
                ack = False

        self.tx_buffer.append({"packet": packet, "timestamp": time.time(), **metadata})
        self.packets_sent += 1
        return True if ack is None else ack

    def read_ack(self) -> Optional[bool]:
        if not self.rx_buffer:
            return None
        return self.rx_buffer.popleft() == 0x06

    def get_tx_buffer(self) -> List[dict]:
        return list(self.tx_buffer)

    def clear_buffers(self):
        self.tx_buffer.clear()
        self.rx_buffer.clear()

    def get_stats(self) -> dict:
        total_attempts = self.packets_sent + self.packets_dropped
        success_rate = self.packets_sent / total_attempts if total_attempts > 0 else 0.0
        avg_latency = self.total_latency_ms / self.packets_sent if self.packets_sent > 0 else 0.0
        return {
            "packets_sent": self.packets_sent,
            "packets_dropped": self.packets_dropped,
            "packets_received": self.packets_received,
            "avg_latency_ms": avg_latency,
            "success_rate": success_rate,
        }

    def reset_stats(self):
        self.packets_sent = 0
        self.packets_received = 0
        self.packets_dropped = 0
        self.total_latency_ms = 0.0

    def __repr__(self) -> str:
        status = "connected" if self.is_connected else "disconnected"
        return f"SerialHardwareDriver(port={self.port}, status={status}, sent={self.packets_sent})"

    @staticmethod
    def _load_serial_module():
        try:
            return importlib.import_module("serial")
        except ModuleNotFoundError as exc:  # pragma: no cover - environment dependent
            raise ModuleNotFoundError(
                "pyserial is required for driver_type='serial'. Install with `pip install haptos[hardware]` or `pip install pyserial`."
            ) from exc
