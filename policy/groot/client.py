from __future__ import annotations

import functools
from typing import Any

import msgpack
import msgpack_numpy as mnp
import numpy as np
import zmq


def _safe_encode(value: Any, chain=None) -> Any:
    if isinstance(value, np.ndarray) and value.dtype.kind == "O":
        raise TypeError("refusing to serialize object-dtype ndarray")
    return mnp.encode(value, chain=chain)


def _safe_decode(value: Any, chain=None) -> Any:
    if isinstance(value, dict):
        nd = value.get(b"nd", value.get("nd"))
        kind = value.get(b"kind", value.get("kind"))
        if nd and kind in (b"O", "O"):
            raise ValueError("refusing to deserialize object-dtype ndarray")
    return mnp.decode(value, chain=chain)


def _pack(value: Any) -> bytes:
    return msgpack.packb(value, default=functools.partial(_safe_encode, chain=lambda obj: obj))


def _unpack(value: bytes) -> Any:
    return msgpack.unpackb(
        value,
        object_hook=functools.partial(_safe_decode, chain=lambda obj: obj),
        raw=False,
    )


class GrootPolicyClient:
    def __init__(self, host: str, port: int, timeout_ms: int = 120000) -> None:
        self.host = host
        self.port = int(port)
        self.timeout_ms = int(timeout_ms)
        self.context = zmq.Context()
        self.socket = None
        self._closed = False
        self._init_socket()

    def _init_socket(self) -> None:
        if self.socket is not None:
            self.socket.close(linger=0)
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        self.socket.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
        self.socket.connect(f"tcp://{self.host}:{self.port}")

    def call_endpoint(
        self, endpoint: str, data: dict | None = None, *, requires_input: bool = True
    ) -> Any:
        request: dict[str, Any] = {"endpoint": endpoint}
        if requires_input:
            request["data"] = data
        try:
            self.socket.send(_pack(request))
            response = _unpack(self.socket.recv())
        except zmq.error.Again:
            self._init_socket()
            raise
        if isinstance(response, dict) and "error" in response:
            raise RuntimeError(f"GR00T policy server error: {response['error']}")
        return response

    def ping(self) -> bool:
        try:
            response = self.call_endpoint("ping", requires_input=False)
        except zmq.error.ZMQError:
            return False
        return isinstance(response, dict) and response.get("status") == "ok"

    def get_action(self, observation: dict) -> tuple[dict, dict]:
        response = self.call_endpoint(
            "get_action", {"observation": observation, "options": None}
        )
        return tuple(response)

    def reset(self) -> Any:
        return self.call_endpoint("reset", {"options": None})

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.socket is not None:
            self.socket.close(linger=0)
        self.context.term()

