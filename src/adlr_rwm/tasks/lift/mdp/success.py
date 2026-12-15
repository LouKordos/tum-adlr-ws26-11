from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from isaaclab.envs.mdp.terminations import time_out
from isaaclab.managers import ManagerTermBase, TerminationTermCfg
from isaaclab.utils.math import combine_frame_transforms

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def lift_success(
    env: ManagerBasedRLEnv,
    position_threshold: float = 0.05,
) -> torch.Tensor:
    """True when the cube is within the goal tolerance at the time limit."""
    robot = env.scene["robot"]
    obj = env.scene["object"]
    command = env.command_manager.get_command("object_pose")

    # The command is relative to the robot root; compare in world coordinates.
    goal_pos_w, _ = combine_frame_transforms(
        robot.data.root_pos_w.torch,
        robot.data.root_quat_w.torch,
        command[:, :3],
    )
    distance = torch.linalg.vector_norm(
        obj.data.root_pos_w.torch - goal_pos_w,
        dim=-1,
    )

    return time_out(env) & (distance < position_threshold)


class object_held_at_goal(ManagerTermBase):
    """Terminate when the object stays within goal tolerance for N consecutive steps.

    This is intended as a success termination: it triggers only after the object has
    remained close to the commanded goal for ``hold_steps`` environment steps, which
    avoids ending the episode at the first brief contact with the goal region.
    """

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._hold_steps = torch.zeros(env.num_envs, device=env.device, dtype=torch.int32)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self._hold_steps[env_ids] = 0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        position_threshold: float = 0.05,
        hold_steps: int = 25,
    ) -> torch.Tensor:
        robot = env.scene["robot"]
        obj = env.scene["object"]
        command = env.command_manager.get_command("object_pose")

        # The command is relative to the robot root; compare in world coordinates.
        goal_pos_w, _ = combine_frame_transforms(
            robot.data.root_pos_w.torch,
            robot.data.root_quat_w.torch,
            command[:, :3],
        )
        distance = torch.linalg.vector_norm(
            obj.data.root_pos_w.torch - goal_pos_w,
            dim=-1,
        )
        is_near = distance < position_threshold

        # Count consecutive steps near the goal; reset the counter when the object leaves.
        self._hold_steps = torch.where(is_near, self._hold_steps + 1, torch.zeros_like(self._hold_steps))

        return self._hold_steps >= int(hold_steps)
