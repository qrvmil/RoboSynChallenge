from __future__ import annotations

import threading

import msgpack
import msgpack_numpy as mnp
import numpy as np
import pytest
import zmq


def _pack(value) -> bytes:
    return msgpack.packb(value, default=mnp.encode)


def _unpack(value: bytes):
    return msgpack.unpackb(value, object_hook=mnp.decode, raw=False)


def test_client_round_trips_gr00t_get_action_protocol() -> None:
    from policy.groot.client import GrootPolicyClient

    context = zmq.Context()
    server = context.socket(zmq.REP)
    port = server.bind_to_random_port("tcp://127.0.0.1")
    observation = {"state.left_arm": np.arange(6, dtype=np.float32)[None]}
    expected_actions = {
        "left_arm": np.arange(6, dtype=np.float32).reshape(1, 1, 6),
        "left_gripper": np.zeros((1, 1, 1), dtype=np.float32),
        "right_arm": np.ones((1, 1, 6), dtype=np.float32),
        "right_gripper": np.ones((1, 1, 1), dtype=np.float32),
    }
    received = {}

    def serve_once() -> None:
        request = _unpack(server.recv())
        received.update(request)
        server.send(_pack((expected_actions, {"source": "test"})))

    thread = threading.Thread(target=serve_once)
    thread.start()
    client = GrootPolicyClient("127.0.0.1", port, timeout_ms=1000)
    try:
        response = client.get_action(observation)
    finally:
        client.close()
        thread.join(timeout=2)
        server.close(linger=0)
        context.term()

    assert received["endpoint"] == "get_action"
    assert received["data"]["options"] is None
    np.testing.assert_array_equal(received["data"]["observation"]["state.left_arm"], observation["state.left_arm"])
    assert isinstance(response, tuple)
    np.testing.assert_array_equal(response[0]["left_arm"], expected_actions["left_arm"])
    assert response[1] == {"source": "test"}


def test_client_recovers_after_timeout_on_same_port() -> None:
    from policy.groot.client import GrootPolicyClient

    probe_context = zmq.Context()
    probe = probe_context.socket(zmq.REP)
    port = probe.bind_to_random_port("tcp://127.0.0.1")
    probe.close(linger=0)
    probe_context.term()

    client = GrootPolicyClient("127.0.0.1", port, timeout_ms=50)
    with pytest.raises(zmq.error.Again):
        client.call_endpoint("ping", requires_input=False)

    context = zmq.Context()
    server = context.socket(zmq.REP)
    server.bind(f"tcp://127.0.0.1:{port}")

    def serve_once() -> None:
        request = _unpack(server.recv())
        assert request == {"endpoint": "ping"}
        server.send(_pack({"status": "ok", "message": "Server is running"}))

    thread = threading.Thread(target=serve_once)
    thread.start()
    try:
        client.timeout_ms = 1000
        client._init_socket()
        assert client.ping() is True
    finally:
        client.close()
        thread.join(timeout=2)
        server.close(linger=0)
        context.term()
