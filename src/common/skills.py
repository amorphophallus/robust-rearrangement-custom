from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch


SKILL_ORDER = ("pick", "place", "insert", "screw", "push")
SKILL_TO_INDEX = {skill: idx for idx, skill in enumerate(SKILL_ORDER)}
SKILL_TO_ONEHOT = {
    skill: np.eye(len(SKILL_ORDER), dtype=np.float32)[idx]
    for idx, skill in enumerate(SKILL_ORDER)
}

# Match the policy action convention: open=-1, close=+1.
GRIPPER_ACTION_BY_SKILL = {
    "pick": 1.0,
    "place": -1.0,
    "insert": -1.0,
    "screw": 1.0,
    "push": -1.0,
}


def skill_onehot_to_gripper_action_vector(skill: torch.Tensor) -> torch.Tensor:
    """Convert a valid five-way skill one-hot to a raw (..., 1) gripper signal."""
    if skill.ndim < 1 or skill.shape[-1] != len(SKILL_ORDER):
        raise ValueError(
            f"Expected skill one-hot last dimension {len(SKILL_ORDER)}, "
            f"got {tuple(skill.shape)}."
        )
    valid = (
        torch.isfinite(skill).all()
        and torch.all((skill == 0) | (skill == 1))
        and torch.all(skill.sum(dim=-1) == 1)
    )
    if not valid:
        raise ValueError(
            "gripper_action_vector requires a valid, non-empty skill one-hot "
            "for every observation."
        )
    values = skill.new_tensor([GRIPPER_ACTION_BY_SKILL[name] for name in SKILL_ORDER])
    return (skill * values).sum(dim=-1, keepdim=True)


def _normalize_skill_label(skill: Optional[str]) -> Optional[str]:
    if skill is None:
        return None
    if isinstance(skill, bytes):
        skill = skill.decode("utf-8")
    return skill


def skill_to_onehot_tensor(
    skill: Optional[str],
    skill_dim: int,
    device=None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    skill = _normalize_skill_label(skill)
    onehot = torch.zeros(skill_dim, device=device, dtype=dtype)
    if skill is None:
        return onehot

    if skill not in SKILL_TO_INDEX:
        raise ValueError(
            f"Unknown skill label {skill!r}. Expected one of {SKILL_ORDER}."
        )

    skill_idx = SKILL_TO_INDEX[skill]
    if skill_idx >= skill_dim:
        raise ValueError(
            f"Skill dim {skill_dim} is too small for skill {skill!r} at index {skill_idx}."
        )

    onehot[skill_idx] = 1
    return onehot


def batch_skills_to_onehot_tensor(
    skills: Sequence[Optional[str]],
    skill_dim: int,
    device=None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if skill_dim == 0:
        return torch.zeros((len(skills), 0), device=device, dtype=dtype)

    if len(skills) == 0:
        return torch.zeros((0, skill_dim), device=device, dtype=dtype)

    return torch.stack(
        [
            skill_to_onehot_tensor(skill, skill_dim, device=device, dtype=dtype)
            for skill in skills
        ],
        dim=0,
    )


def skill_onehot_to_ids(skill_values: np.ndarray) -> np.ndarray:
    """Convert `(N, skill_dim)` one-hot skill arrays into `(N,)` int64 IDs.

    Rows without an active skill (all zeros) are mapped to `-1`.
    """
    skills = np.asarray(skill_values, dtype=np.float32)
    if skills.ndim != 2:
        raise ValueError(
            f"Expected 2D skill one-hot array (N, skill_dim), got shape {skills.shape}."
        )
    if skills.shape[1] == 0:
        return np.full((skills.shape[0],), -1, dtype=np.int64)
    has_skill = np.max(skills, axis=-1) > 0.5
    ids = np.argmax(skills, axis=-1).astype(np.int64)
    return np.where(has_skill, ids, -1)
