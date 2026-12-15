
from dataclasses import dataclass
from collections import deque

import numpy as np


@dataclass
class QualityConfig:
    control_hz: int = 10
    window_seconds: float = 5.0
    min_displacement: float = 0.15
    min_rotation: float = 0.30
    min_command_speed: float = 0.10
    min_command_rotation: float = 0.15
    max_recovery_attempts: int = 3


class StagnationDetector:
    def __init__(self, config=None):
        self.cfg = config or QualityConfig()
        self.window = max(
            2,
            int(self.cfg.control_hz *
                self.cfg.window_seconds)
        )
        self.history = deque(maxlen=self.window)

    def reset(self):
        self.history.clear()

    def update(self, pose, action):
        pose = np.asarray(pose, dtype=np.float32)
        action = np.asarray(action, dtype=np.float32)

        self.history.append(
            (pose.copy(), action.copy())
        )

        if len(self.history) < self.window:
            return {"stagnant": False}

        poses = np.stack(
            [x[0] for x in self.history]
        )
        actions = np.stack(
            [x[1] for x in self.history]
        )

        displacement = np.linalg.norm(
            poses[-1, :2] - poses[0, :2]
        )

        path_length = np.linalg.norm(
            np.diff(poses[:, :2], axis=0),
            axis=1
        ).sum()

        yaw = np.unwrap(poses[:, 2])

        rotation = abs(yaw[-1] - yaw[0])

        angular_travel = np.abs(
            np.diff(yaw)
        ).sum()

        commanded_speed = np.mean(
            np.abs(actions[:, 0])
        ) * 1.2

        commanded_rotation = np.mean(
            np.abs(actions[:, 1])
        ) * 1.5

        low_translation = (
            displacement < self.cfg.min_displacement
        )

        legitimate_turn = (
            rotation >= self.cfg.min_rotation
            and commanded_rotation >=
                self.cfg.min_command_rotation
        )

        tracking_failure = (
            low_translation
            and not legitimate_turn
            and (commanded_speed > self.cfg.min_command_speed
                 or commanded_rotation >= self.cfg.min_command_rotation)
        )

        idle = (
            low_translation
            and rotation < self.cfg.min_rotation
            and commanded_speed <
                self.cfg.min_command_speed
            and commanded_rotation <
                self.cfg.min_command_rotation
        )

        oscillation = (
            low_translation
            and angular_travel > 1.5
            and rotation < self.cfg.min_rotation
        )

        stagnant = (
            tracking_failure or idle or oscillation
        )

        return {
            "stagnant": bool(stagnant),
            "tracking_failure": bool(tracking_failure),
            "idle": bool(idle),
            "oscillation": bool(oscillation),
            "displacement": float(displacement),
            "path_length": float(path_length),
            "rotation": float(rotation),
            "angular_travel": float(angular_travel),
            "commanded_speed": float(commanded_speed),
        }
