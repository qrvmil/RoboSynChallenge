from __future__ import annotations

import numpy as np
import pytest
import torch


def _observation() -> dict:
    return {
        "robot": {"qpos": np.arange(14, dtype=np.float32)},
        "sensor": {
            "cam_high": {"color": np.full((2, 3, 4), 11, dtype=np.uint8)},
            "cam_left_wrist": {"color": np.full((2, 3, 4), 22, dtype=np.uint8)},
            "cam_right_wrist": {"color": np.full((2, 3, 4), 33, dtype=np.uint8)},
        },
    }


def test_encode_observation_maps_exact_cobotmagic_modalities() -> None:
    from policy.groot.deploy_policy import encode_observation

    encoded = encode_observation(_observation(), "Click the bell")

    assert set(encoded) == {"video", "state", "language"}
    assert set(encoded["state"]) == {"left_arm", "left_gripper", "right_arm", "right_gripper"}
    assert set(encoded["video"]) == {"front", "left_wrist", "right_wrist"}
    assert set(encoded["language"]) == {"annotation.human.task_description"}
    np.testing.assert_array_equal(encoded["state"]["left_arm"], [[[0, 1, 2, 3, 4, 5]]])
    np.testing.assert_array_equal(encoded["state"]["left_gripper"], [[[6]]])
    np.testing.assert_array_equal(encoded["state"]["right_arm"], [[[7, 8, 9, 10, 11, 12]]])
    np.testing.assert_array_equal(encoded["state"]["right_gripper"], [[[13]]])
    np.testing.assert_array_equal(encoded["video"]["front"], _observation()["sensor"]["cam_high"]["color"][None, None, ..., :3])
    np.testing.assert_array_equal(encoded["video"]["left_wrist"], _observation()["sensor"]["cam_left_wrist"]["color"][None, None, ..., :3])
    np.testing.assert_array_equal(encoded["video"]["right_wrist"], _observation()["sensor"]["cam_right_wrist"]["color"][None, None, ..., :3])
    assert encoded["language"]["annotation.human.task_description"] == [["Click the bell"]]


def test_encode_observation_adds_only_time_axis_to_batched_rgba_cameras() -> None:
    from policy.groot.deploy_policy import encode_observation

    observation = _observation()
    for camera in observation["sensor"].values():
        camera["color"] = camera["color"][None]

    encoded = encode_observation(observation, "Click the bell")

    assert encoded["video"]["front"].shape == (1, 1, 2, 3, 3)
    assert encoded["video"]["front"].dtype == np.uint8
    np.testing.assert_array_equal(
        encoded["video"]["front"], observation["sensor"]["cam_high"]["color"][:, None, ..., :3]
    )


def _action_response() -> tuple[dict[str, np.ndarray], dict]:
    return (
        {
            "left_arm": np.arange(78, dtype=np.float32).reshape(1, 13, 6),
            "left_gripper": np.full((1, 13, 1), 6.0, dtype=np.float32),
            "right_arm": np.full((1, 13, 6), 7.0, dtype=np.float32),
            "right_gripper": np.full((1, 13, 1), 13.0, dtype=np.float32),
        },
        {},
    )


def test_decode_action_chunk_concatenates_exact_simulator_order() -> None:
    from policy.groot.deploy_policy import decode_action_chunk

    actions = decode_action_chunk(_action_response())

    assert actions.shape == (13, 14)
    np.testing.assert_array_equal(actions[0], [0, 1, 2, 3, 4, 5, 6, 7, 7, 7, 7, 7, 7, 13])
    np.testing.assert_array_equal(actions[12, :6], [72, 73, 74, 75, 76, 77])


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda actions: actions.pop("right_gripper"), "missing action keys"),
        (lambda actions: actions.__setitem__("right_arm", np.ones((1, 12, 6))), "horizon"),
        (lambda actions: actions["left_arm"].__setitem__((0, 0, 0), np.nan), "non-finite"),
        (lambda actions: actions.__setitem__("left_arm", np.ones((1, 13, 5))), "14"),
    ],
)
def test_decode_action_chunk_rejects_malformed_response(mutate, message: str) -> None:
    from policy.groot.deploy_policy import decode_action_chunk

    response = _action_response()
    mutate(response[0])

    with pytest.raises(ValueError, match=message):
        decode_action_chunk(response)


class _Model:
    def __init__(self) -> None:
        self.calls = 0

    def get_action(self, observation: dict):
        self.calls += 1
        assert observation["language"]["annotation.human.task_description"] == [["Click the bell"]]
        return _action_response()


class _Env:
    def __init__(self, truncate_at: int | None = None) -> None:
        self.unwrapped = self
        self.device = torch.device("cpu")
        self._current_instruction = "Click the bell"
        self.actions: list[torch.Tensor] = []
        self.truncate_at = truncate_at

    def step(self, action: torch.Tensor):
        self.actions.append(action)
        truncated = self.truncate_at is not None and len(self.actions) >= self.truncate_at
        info = {"elapsed_steps": torch.tensor(len(self.actions))}
        return _observation(), torch.tensor([0.0]), torch.tensor([False]), torch.tensor([truncated]), info


@pytest.mark.parametrize(("truncate_at", "expected_steps"), [(None, 13), (3, 3)])
def test_eval_executes_chunk_and_stops_on_truncation(truncate_at, expected_steps: int) -> None:
    from policy.groot.deploy_policy import eval as evaluate

    env = _Env(truncate_at=truncate_at)
    model = _Model()

    observation, info, truncated = evaluate(env, model, _observation())

    assert model.calls == 1
    assert len(env.actions) == expected_steps
    assert all(tuple(action.shape) == (1, 14) for action in env.actions)
    assert int(info["elapsed_steps"].item()) == expected_steps
    assert bool(truncated.any()) is (truncate_at is not None)
    assert observation["robot"]["qpos"].shape == (14,)


def test_get_model_rejects_unreachable_server(monkeypatch) -> None:
    import policy.groot.client as client_module
    from policy.groot.deploy_policy import get_model

    class UnreachableClient:
        def __init__(self, host, port, timeout_ms):
            self.args = (host, port, timeout_ms)

        def ping(self):
            return False

        def close(self):
            pass

    monkeypatch.setattr(client_module, "GrootPolicyClient", UnreachableClient)
    with pytest.raises(RuntimeError, match="unreachable at 127.0.0.1:5555"):
        get_model({"server_host": "127.0.0.1", "server_port": 5555, "server_timeout_ms": 25})


def test_reset_model_calls_remote_reset() -> None:
    from policy.groot.deploy_policy import reset_model

    class Model:
        reset_calls = 0

        def reset(self):
            self.reset_calls += 1

    model = Model()
    reset_model(model)
    assert model.reset_calls == 1
