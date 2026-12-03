from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def linear_reward_weight(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    term_name: str,
    start_weight: float,
    end_weight: float,
    start_step: int,
    end_step: int,
) -> float:
    # Compute linear interpolation (clamped between 0.0 and 1.0)
    step = env.common_step_counter
    alpha = min(max((step - start_step) / max(1, end_step - start_step), 0.0), 1.0)
    new_weight = start_weight + alpha * (end_weight - start_weight)

    # Update the reward term config
    term_cfg = env.reward_manager.get_term_cfg(term_name)
    term_cfg.weight = new_weight
    env.reward_manager.set_term_cfg(term_name, term_cfg)

    return new_weight
