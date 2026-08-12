from __future__ import annotations

from typing import Any

import numpy as np


ACTION_KEYS = ("left_arm", "left_gripper", "right_arm", "right_gripper")
ACTION_DIMS = (6, 1, 6, 1)


def _lookup(value: Any, path: str) -> Any:
    for key in path.split("/"):
        value = value[key]
    return value


def _numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _video_batch_time(value: Any, *, name: str) -> np.ndarray:
    array = _numpy(value)
    if array.ndim == 3:
        array = array[None, None]
    elif array.ndim == 4:
        array = array[:, None]
    elif array.ndim != 5:
        raise ValueError(
            f"{name} must have HWC, BHWC, or BTHWC shape, got {array.shape}"
        )
    if array.shape[-1] < 3:
        raise ValueError(f"{name} must contain at least RGB channels, got {array.shape}")
    return np.ascontiguousarray(array[..., :3], dtype=np.uint8)


def encode_observation(observation: dict, instruction: str) -> dict[str, Any]:
    qpos = _numpy(_lookup(observation, "robot/qpos"))
    if qpos.ndim == 2 and qpos.shape[0] == 1:
        qpos = qpos[0]
    if qpos.shape != (14,):
        raise ValueError(f"robot/qpos must have shape (14,) or (1, 14), got {qpos.shape}")

    return {
        "state": {
            "left_arm": qpos[0:6][None, None],
            "left_gripper": qpos[6:7][None, None],
            "right_arm": qpos[7:13][None, None],
            "right_gripper": qpos[13:14][None, None],
        },
        "video": {
            "front": _video_batch_time(
                _lookup(observation, "sensor/cam_high/color"), name="cam_high"
            ),
            "left_wrist": _video_batch_time(
                _lookup(observation, "sensor/cam_left_wrist/color"), name="cam_left_wrist"
            ),
            "right_wrist": _video_batch_time(
                _lookup(observation, "sensor/cam_right_wrist/color"), name="cam_right_wrist"
            ),
        },
        "language": {"annotation.human.task_description": [[str(instruction)]]},
    }


def decode_action_chunk(response: Any) -> np.ndarray:
    if not isinstance(response, (tuple, list)) or not response:
        raise ValueError(f"policy response must be a non-empty tuple/list, got {type(response).__name__}")
    actions = response[0]
    if not isinstance(actions, dict):
        raise ValueError(f"policy actions must be a dict, got {type(actions).__name__}")

    missing = [key for key in ACTION_KEYS if key not in actions]
    if missing:
        raise ValueError(f"missing action keys: {missing}")

    chunks = []
    horizons = []
    for key, width in zip(ACTION_KEYS, ACTION_DIMS, strict=True):
        chunk = _numpy(actions[key])
        if chunk.ndim == 3 and chunk.shape[0] == 1:
            chunk = chunk[0]
        if chunk.ndim != 2:
            raise ValueError(f"action {key} must have shape (1, H, D) or (H, D), got {chunk.shape}")
        if chunk.shape[1] != width:
            raise ValueError(
                f"action {key} contributes {chunk.shape[1]} dimensions; expected {width} for 14 total"
            )
        horizons.append(chunk.shape[0])
        chunks.append(chunk)

    if len(set(horizons)) != 1:
        raise ValueError(f"action horizon mismatch across modalities: {dict(zip(ACTION_KEYS, horizons))}")

    result = np.concatenate(chunks, axis=-1).astype(np.float32, copy=False)
    if result.shape[1] != 14:
        raise ValueError(f"decoded action must have 14 dimensions, got {result.shape}")
    if not np.isfinite(result).all():
        raise ValueError("decoded action contains non-finite values")
    return result


def _is_true(value: Any) -> bool:
    if hasattr(value, "any"):
        value = value.any()
    if hasattr(value, "item"):
        value = value.item()
    return bool(value)


def eval(env: Any, model: Any, obs: dict) -> tuple[Any, Any, Any]:
    import torch

    instruction = getattr(env, "_current_instruction", None)
    if not instruction:
        raise ValueError("RoboSyn environment did not provide _current_instruction")
    response = model.get_action(encode_observation(obs, instruction))
    actions = decode_action_chunk(response)
    execution_horizon = int(getattr(model, "execution_horizon", 13))
    if execution_horizon <= 0:
        raise ValueError(f"execution_horizon must be positive, got {execution_horizon}")

    final_obs = obs
    info = None
    truncated = False
    for action in actions[:execution_horizon]:
        action_tensor = torch.as_tensor(
            action[None], dtype=torch.float32, device=env.unwrapped.device
        )
        final_obs, _reward, _terminated, truncated, info = env.step(action_tensor)
        if _is_true(truncated):
            break
    return final_obs, info, truncated


def get_model(usr_args: dict) -> Any:
    from .client import GrootPolicyClient

    host = str(usr_args.get("server_host", "127.0.0.1"))
    port = int(usr_args.get("server_port", 5555))
    timeout_ms = int(usr_args.get("server_timeout_ms", 120000))
    client = GrootPolicyClient(host, port, timeout_ms)
    client.execution_horizon = int(usr_args.get("execution_horizon", 13))
    if not client.ping():
        client.close()
        raise RuntimeError(f"GR00T policy server is unreachable at {host}:{port}")
    return client


def reset_model(model: Any) -> None:
    model.reset()
