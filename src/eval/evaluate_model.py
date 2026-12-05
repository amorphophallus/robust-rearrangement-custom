import argparse
import hashlib
import os
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path
import time

from src.pc_util.point_cloud_generator import PointCloudGenerator

# 需要在 torch 之前加载 isaacgym 本地扩展以避免段错误
# Preload isaacgym native extensions before importing torch to avoid segfaults
try:
    import isaacgym  # noqa: F401
    from isaacgym import gymapi as _ig_gymapi  # noqa: F401
    from isaacgym import gymtorch as _ig_gymtorch  # noqa: F401
except Exception as _e:
    print(f"[WARN] isaacgym preload failed or unavailable: {_e}")

from gymnasium import Env
import numpy as np
import torch  # needs to be after isaac gym imports
from omegaconf import DictConfig, OmegaConf
from src.behavior.base import Actor  # noqa
from src.behavior.base import (
    model_requires_skill_input,
    model_uses_grasp,
    model_uses_grasp_colored,
    model_uses_grasp_part,
    model_uses_grasp_axes,
    model_uses_online_guidance_point,
    model_uses_guidance_point,
    model_uses_guidance_point_colored,
    validate_annotation_config,
)
from src.behavior.diffusion import DiffusionPolicy  # noqa
from src.eval.rollout import calculate_success_rate
from src.common.vision import (
    CENTER_CROP_224_SPATIAL_TRANSFORM,
    LEGACY_224_SPATIAL_TRANSFORM,
)
from src.common.eepose import EEPPOSE_FRAME_HELP, ROBOT_BASE, SIM_LOCAL, resolve_eepose_frame
from src.behavior import get_actor
from src.common.tasks import task2idx, task_timeout
from src.common.files import trajectory_save_dir
from src.gym import get_rl_env
from src.eval.eval_utils import load_checkpoint_payload
from src.eval.perturb_util import PERTURB_MODES, PerturbRunner
from src.eval.annotation_noise import (
    make_annotation_noise_config,
    merge_annotation_noise_summaries,
)
from src.eval.vlm_guidance import VLMGuidanceClient, resolve_policy_depth_contract
from src.eval.vlm_point_metrics import merge_vlm_point_error_summaries
from src.eval.progress_schema import (
    get_task_progress_labels,
    normalize_progress_counts,
)

from typing import Any, Dict, List, Optional
from ipdb import set_trace as bp  # noqa
import wandb
from wandb import Api
from wandb.sdk.wandb_run import Run

_wandb_api: Optional[Api] = None


def _sha256_file(path: Path, chunk_size: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


class LocalCheckpointWrapper:
    def __init__(self, checkpoint_path: str, map_location: Optional[torch.device] = None):
        self.checkpoint_path = Path(checkpoint_path)

        # Load checkpoint using provided map_location (from main's device) to avoid CUDA mismatches
        if map_location is None:
            self.checkpoint = torch.load(self.checkpoint_path)
        else:
            self.checkpoint = torch.load(self.checkpoint_path, map_location=map_location)

        self.config: DictConfig = OmegaConf.create(self.checkpoint["config"])
        self.name = self.checkpoint_path.stem
        self.id = self.name
        self.project = "local_evaluation"
        self.entity = "local"
        self.summary = {}

    @property
    def state(self):
        return "finished"

    def update(self):
        # In a real WandB run, this would push updates to the server
        # For local evaluation, we'll just save the summary to a JSON file
        import json

        summary_path = self.checkpoint_path.with_suffix(".summary.json")
        with open(summary_path, "w") as f:
            json.dump(self.summary, f, indent=2)
        print(f"Updated summary saved to {summary_path}")

    def file(self, name: str):
        # This method would normally return a WandB file object
        # For local evaluation, we'll return a dummy object with a download method
        class DummyFile:
            def __init__(self, path):
                self.path = path
                self.name = os.path.basename(path)

            def download(self, replace=True):
                # For local files, we don't need to download anything
                pass

        return DummyFile(self.checkpoint_path)

    def files(self):
        # This method would normally return an iterator of WandB file objects
        # For local evaluation, we'll return an iterator with just the checkpoint file
        yield self.file(self.checkpoint_path.name)

    def get(self, key: str, default: Any = None) -> Any:
        # This method mimics the behavior of wandb.run.config.get()
        return self.config.get(key, default)

    def __getitem__(self, key: str) -> Any:
        # This method allows accessing config items using square bracket notation
        return self.config[key]


def get_wandb_api() -> Api:
    global _wandb_api
    if _wandb_api is None:
        _wandb_api = Api()
    return _wandb_api


def validate_args(args: argparse.Namespace):
    tasks = args.task if isinstance(args.task, list) else [args.task]
    rollout_after_success_values = (
        args.rollout_after_success
        if isinstance(args.rollout_after_success, list)
        else [args.rollout_after_success]
    )

    assert (
        sum(
            [
                args.run_id is not None,
                args.sweep_id is not None,
                args.project_id is not None,
                args.wt_path is not None,
            ]
        )
        == 1
    ), "Exactly one of run-id, sweep-id, project-id must be provided"
    assert args.run_state is None or all(
        [
            state in ["running", "finished", "failed", "crashed"]
            for state in args.run_state
        ]
    ), (
        "Invalid run-state: "
        f"{args.run_state}. Valid options are: None, running, finished, failed, crashed"
    )

    assert not args.leaderboard, "Leaderboard mode is not supported as of now"

    assert not args.store_video_wandb or args.wandb, "store-video-wandb requires wandb"
    assert not (args.output_only_pickle and args.output_only_video), (
        "--output-only-pickle and --output-only-video are mutually exclusive"
    )
    assert not args.output_only_video or args.save_rollouts, (
        "--output-only-video requires --save-rollouts"
    )
    assert not args.skill_on_image or args.annotate_skill, (
        "--skill-on-image requires --annotate-skill"
    )
    assert not args.grasp_part_annotate or args.annotate_skill, (
        "--grasp-part-annotate requires --annotate-skill"
    )
    assert not args.grasp_part_annotate or (
        not args.guidance_point_on_image and not args.grasp_annotation_on_image
    ), (
        "--grasp-part-annotate cannot be combined with "
        "--guidance-point-on-image or --grasp-annotation-on-image"
    )
    assert not args.guidance_point_colored or (
        args.guidance_point_on_image or args.grasp_part_annotate
    ), (
        "--guidance-point-colored requires --guidance-point-on-image "
        "or --grasp-part-annotate"
    )
    assert not args.grasp_annotation_colored or (
        args.grasp_annotation_on_image or args.grasp_part_annotate
    ), (
        "--grasp-annotation-colored requires --grasp-annotation-on-image "
        "or --grasp-part-annotate"
    )
    assert not args.enable_annotation_verify or args.annotate_skill, (
        "--enable-annotation-verify requires --annotate-skill"
    )
    assert not args.annotation_shuffle_guidance or args.annotation_shuffle_bank, (
        "--annotation-shuffle-guidance requires --annotation-shuffle-bank"
    )
    assert not args.annotation_shuffle_guidance or (
        args.annotation_noise_pos_std_m == 0.0
        and args.annotation_noise_ori_std_deg == 0.0
    ), "shuffled guidance cannot be combined with numeric annotation noise"
    assert all(
        value >= 0 for value in rollout_after_success_values
    ), "--rollout-after-success must be non-negative"
    assert len(rollout_after_success_values) in (
        1,
        len(tasks),
    ), (
        "--rollout-after-success must provide either one value for all tasks "
        "or one value per task in the same order as --task"
    )
    if args.annotation_source == "vlm":
        assert args.vlm_base_url, (
            "--annotation-source vlm requires --vlm-base-url or VLM_GUIDANCE_URL"
        )
        unsupported = sorted(set(tasks) - {"one_leg", "round_table", "lamp"})
        assert not unsupported, f"VLM guidance does not support tasks: {unsupported}"
        assert args.vlm_timeout_seconds > 0
        assert args.vlm_query_interval >= 0
        assert args.vlm_noise_projection_samples > 0
    if args.state_bank_out_dir is not None:
        assert args.annotation_source == "scripted", (
            "--state-bank-out-dir requires --annotation-source scripted"
        )
        assert all(value >= 0 for value in args.state_bank_skill_offsets), (
            "--state-bank-skill-offsets must be non-negative"
        )
        assert args.state_bank_stride >= 0, "--state-bank-stride must be non-negative"
        assert args.state_bank_skill_offsets or args.state_bank_stride > 0, (
            "state-bank capture needs offsets or a positive stride"
        )


def resolve_rollout_after_success_by_task(
    tasks: List[str], rollout_after_success_values: List[int]
) -> Dict[str, int]:
    if len(rollout_after_success_values) == 1:
        value = int(rollout_after_success_values[0])
        return {task: value for task in tasks}

    return {
        task: int(value)
        for task, value in zip(tasks, rollout_after_success_values)
    }


def get_runs(args: argparse.Namespace, map_location: Optional[torch.device] = None) -> List[Run]:
    # Clear the cache to make sure we get the latest runs
    if args.wt_path:

        run = LocalCheckpointWrapper(args.wt_path, map_location=map_location)
        # 输出 checkpoint.config
        try:
            print("checkpoint.config:")
            print(OmegaConf.to_yaml(run.config))
        except Exception:
            print(run.config)
        runs = [run]

    else:
        api = get_wandb_api()
        api.flush()
        if args.sweep_id:
            runs: List[Run] = list(api.sweep(args.sweep_id).runs)
        elif args.run_id:
            runs: List[Run] = [api.run(run_id) for run_id in args.run_id]
        elif args.project_id:
            runs: List[Run] = list(api.runs(args.project_id))
        else:
            raise ValueError

        # Filter out the runs based on the run state
        if args.run_state:
            runs = [run for run in runs if run.state in args.run_state]

    return runs


def vision_encoder_field_hotfix(run, config):
    if isinstance(config.vision_encoder, str):
        # Read in the vision encoder config from the `vision_encoder` config group and set it
        OmegaConf.set_readonly(config, False)
        config.vision_encoder = OmegaConf.load(
            f"src/config/vision_encoder/{config.vision_encoder}.yaml"
        )
        OmegaConf.set_readonly(config, True)

        # Write it back to the run
        run.config = OmegaConf.to_container(config, resolve=True)
        run.update()


def convert_state_dict(state_dict):
    if not any(k.startswith("encoder1.0") for k in state_dict.keys()) and not any(
        k.startswith("encoder1.model.nets.3") for k in state_dict.keys()
    ):
        print("Dict already in the correct format")
        return

    # Change all instances of "encoder1.0" to "encoder1" and "encoder2.0" to "encoder2"
    # and all instances of "encoder1.1" to encoder1_proj and "encoder2.1" to "encoder2_proj"
    for k in list(state_dict.keys()):
        if k.startswith("encoder1.0"):
            new_k = k.replace("encoder1.0", "encoder1")
            state_dict[new_k] = state_dict.pop(k)
        elif k.startswith("encoder2.0"):
            new_k = k.replace("encoder2.0", "encoder2")
            state_dict[new_k] = state_dict.pop(k)
        elif k.startswith("encoder1.1"):
            new_k = k.replace("encoder1.1", "encoder1_proj")
            state_dict[new_k] = state_dict.pop(k)
        elif k.startswith("encoder2.1"):
            new_k = k.replace("encoder2.1", "encoder2_proj")
            state_dict[new_k] = state_dict.pop(k)


def format_success_rate(n_success: int, n_rollouts: int) -> str:
    if n_rollouts <= 0:
        return "n/a (0/0)"
    return f"{n_success / n_rollouts:.2%} ({n_success}/{n_rollouts})"


def _coerce_count_dict(counts: Optional[Dict[str, Any]]) -> Dict[str, int]:
    if not isinstance(counts, dict):
        return {}

    normalized_counts: Dict[str, int] = {}
    for key, value in counts.items():
        try:
            normalized_counts[str(key)] = int(value)
        except (TypeError, ValueError):
            continue
    return normalized_counts


def _merge_count_dicts(
    existing_counts: Optional[Dict[str, Any]],
    new_counts: Optional[Dict[str, Any]],
) -> Dict[str, int]:
    merged_counts: Dict[str, int] = {}
    for source in (_coerce_count_dict(existing_counts), _coerce_count_dict(new_counts)):
        for key, value in source.items():
            merged_counts[key] = merged_counts.get(key, 0) + value
    return merged_counts


def _build_success_rate_dict(
    reached_counts: Dict[str, int],
    completion_counts: Dict[str, int],
) -> Dict[str, float]:
    return {
        key: (completion_counts.get(key, 0) / value if value > 0 else 0.0)
        for key, value in reached_counts.items()
    }


def _print_skill_progress_stats(
    task: str,
    state_counts: Dict[str, int],
    skill_completion_counts: Dict[str, int],
    step_counts: Dict[str, int],
    step_completion_counts: Dict[str, int],
):
    state_counts = normalize_progress_counts(
        state_counts,
        get_task_progress_labels(task, "skill_states"),
    )
    skill_completion_counts = normalize_progress_counts(
        skill_completion_counts,
        state_counts.keys(),
    )
    step_counts = normalize_progress_counts(
        step_counts,
        get_task_progress_labels(task, "assembly_steps"),
    )
    step_completion_counts = normalize_progress_counts(
        step_completion_counts,
        step_counts.keys(),
    )

    if not state_counts:
        print(f"Skill-state statistics ({task}): unavailable")
        return

    print(f"Reached skill states ({task}):")
    for state_label, reached in state_counts.items():
        print(f"  {state_label}: {reached}")

    print(f"Skill success rates ({task}):")
    for state_label, reached in state_counts.items():
        completed = skill_completion_counts.get(state_label, 0)
        if reached <= 0:
            print(f"  {state_label}: — (0/0)")
            continue
        print(f"  {state_label}: {completed / reached:.2%} ({completed}/{reached})")

    if not step_counts:
        print(f"Assembly step success rates ({task}): unavailable")
        return

    print(f"Assembly step success rates ({task}):")
    for step_label, reached in step_counts.items():
        completed = step_completion_counts.get(step_label, 0)
        if reached <= 0:
            print(f"  {step_label}: — (0/0)")
            continue
        print(f"  {step_label}: {completed / reached:.2%} ({completed}/{reached})")


def _print_tracking_error_stats(
    task: str,
    tracking_error: Optional[Dict[str, Any]],
):
    overall_count = int((tracking_error or {}).get("overall", {}).get("count", 0))
    by_skill = (tracking_error or {}).get("by_skill", {})
    if overall_count <= 0 or not by_skill:
        print(f"Tracking error ({task}): unavailable")
        return

    metric_type = (tracking_error or {}).get("metric_type", "pose")
    episode_count = int((tracking_error or {}).get("episode_count", 0))
    expected_episode_count = int(
        (tracking_error or {}).get("expected_episode_count", 0)
    )
    incomplete_count = int(
        (tracking_error or {}).get("incomplete_episode_count", 0)
    )
    print(
        f"Tracking error ({task}, {metric_type}, episodes="
        f"{episode_count}/{expected_episode_count}, incomplete={incomplete_count}):"
    )
    for state_label, stats in by_skill.items():
        count = int(stats.get("count", 0))
        if count <= 0:
            print(f"  {state_label}: — (n=0)")
            continue
        fields = [f"pos={stats.get('mean_pos_m', 0.0):.4f}m"]
        if metric_type == "pose":
            fields.extend(
                [
                    f"ori={stats.get('mean_ori_deg', 0.0):.2f}deg",
                    f"total={stats.get('mean_total', 0.0):.2f}",
                ]
            )
        print(f"  {state_label}: {', '.join(fields)}, n={count}")


def _print_vlm_point_error_stats(task: str, summary: Optional[Dict[str, Any]]):
    if not summary:
        return
    print(f"VLM point error ({task}):")
    for scope in ("all", "success_only", "failure_only"):
        scoped = summary.get(scope, {})
        overall = scoped.get("overall", {})
        count = int(overall.get("count_valid", 0))
        mean = overall.get("mean_error_px")
        coverage = overall.get("coverage")
        mean_text = "—" if mean is None else f"{float(mean):.2f}px"
        coverage_text = "—" if coverage is None else f"{float(coverage):.1%}"
        print(f"  {scope}: mean={mean_text}, n={count}, coverage={coverage_text}")
        for skill, stats in scoped.get("by_skill", {}).items():
            skill_count = int(stats.get("count_valid", 0))
            skill_mean = stats.get("mean_error_px")
            if skill_count <= 0 or skill_mean is None:
                continue
            print(f"    {skill}: mean={float(skill_mean):.2f}px, n={skill_count}")


def _write_vlm_point_error_to_wandb(summary_dict, prefix, summary):
    if not summary:
        return
    for scope, scoped in summary.items():
        overall = scoped.get("overall", {})
        for field in ("mean_error_px", "rmse_px", "coverage", "count_valid"):
            value = overall.get(field)
            if value is not None:
                summary_dict[f"{prefix}vlm_point_error/{scope}/overall/{field}"] = value
        for skill, stats in scoped.get("by_skill", {}).items():
            value = stats.get("mean_error_px")
            if value is not None:
                summary_dict[
                    f"{prefix}vlm_point_error/{scope}/by_skill/{skill}/mean_error_px"
                ] = value


def _build_progress_summary(
    task: str,
    state_counts: Dict[str, int],
    skill_completion_counts: Dict[str, int],
    step_counts: Dict[str, int],
    step_completion_counts: Dict[str, int],
) -> Dict[str, Dict[str, Any]]:
    state_counts = normalize_progress_counts(
        state_counts,
        get_task_progress_labels(task, "skill_states"),
    )
    skill_completion_counts = normalize_progress_counts(
        skill_completion_counts,
        state_counts.keys(),
    )
    step_counts = normalize_progress_counts(
        step_counts,
        get_task_progress_labels(task, "assembly_steps"),
    )
    step_completion_counts = normalize_progress_counts(
        step_completion_counts,
        step_counts.keys(),
    )

    return {
        "skill_state_counts": dict(state_counts),
        "skill_completion_counts": dict(skill_completion_counts),
        "skill_success_rates": _build_success_rate_dict(
            state_counts, skill_completion_counts
        ),
        "assembly_step_counts": dict(step_counts),
        "assembly_step_completion_counts": dict(step_completion_counts),
        "assembly_step_success_rates": _build_success_rate_dict(
            step_counts, step_completion_counts
        ),
    }


def _default_eval_logs_dir() -> Path:
    log_dir = Path.cwd() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir


def _safe_path_part(value: str) -> str:
    safe = str(value).strip()
    safe = re.sub(r"[^A-Za-z0-9_.+-]+", "_", safe)
    return safe.strip("._") or "unknown"


def _resolve_checkpoint_name(args: argparse.Namespace) -> str:
    if args.wt_path:
        return Path(args.wt_path).stem

    wt_type = getattr(args, "wt_type", None)
    if wt_type is None:
        return "unknown_checkpoint"

    wt_name = Path(str(wt_type)).stem.strip()
    if not wt_name:
        return "unknown_checkpoint"
    if wt_name.startswith("actor_chkpt_") or wt_name.startswith("student_chkpt_"):
        return wt_name
    if wt_name == "latest":
        return "actor_chkpt_latest"
    return f"actor_chkpt_{wt_name}"


def _resolve_checkpoint_name_from_path(
    args: argparse.Namespace,
    checkpoint_path: Optional[str],
) -> str:
    if checkpoint_path:
        return Path(checkpoint_path).stem
    return _resolve_checkpoint_name(args)


def _config_to_plain_dict(cfg: DictConfig) -> Dict[str, Any]:
    container = OmegaConf.to_container(cfg, resolve=True)
    return container if isinstance(container, dict) else {"config": container}


def _extract_model_state_dict(checkpoint_payload: Any) -> Any:
    if isinstance(checkpoint_payload, dict):
        if "model_state_dict" in checkpoint_payload:
            return checkpoint_payload["model_state_dict"]
        if "state_dict" in checkpoint_payload:
            return checkpoint_payload["state_dict"]
    return checkpoint_payload


def _resolve_eval_annotation_settings(
    cfg: DictConfig,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    uses_guidance_point = model_uses_guidance_point(cfg)
    uses_guidance_point_colored = model_uses_guidance_point_colored(cfg)
    uses_grasp = model_uses_grasp(cfg)
    uses_grasp_colored = model_uses_grasp_colored(cfg)
    uses_grasp_part = model_uses_grasp_part(cfg)
    uses_grasp_axes = model_uses_grasp_axes(cfg)

    return {
        "annotate_skill": bool(args.annotate_skill),
        "skill_on_image": bool(args.skill_on_image),
        "policy_annotate_guidance_point": uses_guidance_point,
        "policy_annotate_grasp": uses_grasp,
        "policy_grasp_part_annotate": uses_grasp_part,
        "policy_grasp_axes_mode": uses_grasp_axes,
        "policy_guidance_point_colored": uses_guidance_point_colored,
        "policy_grasp_annotation_colored": uses_grasp_colored,
        "policy_post_transform_gp": model_uses_online_guidance_point(cfg) and not uses_grasp_axes,
        # These five values control images persisted in the rollout pickle.
        # They intentionally come only from the CLI.
        "guidance_point_on_image": bool(args.guidance_point_on_image),
        "grasp_annotation_on_image": bool(args.grasp_annotation_on_image),
        "grasp_part_annotate": bool(args.grasp_part_annotate),
        "guidance_point_colored": bool(args.guidance_point_colored),
        "grasp_annotation_colored": bool(args.grasp_annotation_colored),
        "requested_guidance_point_on_image": bool(args.guidance_point_on_image),
        "requested_grasp_annotation_on_image": bool(args.grasp_annotation_on_image),
        "requested_grasp_part_annotate": bool(args.grasp_part_annotate),
        "requested_guidance_point_colored": bool(args.guidance_point_colored),
        "requested_grasp_annotation_colored": bool(args.grasp_annotation_colored),
    }


def _print_eval_annotation_resolution(resolved: Dict[str, Any]) -> None:
    print(
        "Policy input annotations (checkpoint config): "
        f"guidance_point={resolved['policy_annotate_guidance_point']} "
        f"grasp={resolved['policy_annotate_grasp']} "
        f"grasp_part={resolved['policy_grasp_part_annotate']} "
        f"grasp_axes={resolved['policy_grasp_axes_mode']} "
        f"post_transform_gp={resolved['policy_post_transform_gp']} "
        f"guidance_point_colored={resolved['policy_guidance_point_colored']} "
        f"grasp_colored={resolved['policy_grasp_annotation_colored']}"
    )
    print(
        "Saved pickle image annotations (CLI flags): "
        f"guidance_point_on_image={resolved['guidance_point_on_image']} "
        f"grasp_annotation_on_image={resolved['grasp_annotation_on_image']} "
        f"grasp_part_annotate={resolved['grasp_part_annotate']} "
        f"guidance_point_colored={resolved['guidance_point_colored']} "
        f"grasp_annotation_colored={resolved['grasp_annotation_colored']}"
    )


def _write_eval_stats_log(
    *,
    log_dir: Path,
    task_name: str,
    checkpoint_name: str,
    payload: Dict[str, Any],
) -> Path:
    timestamp = time.strftime("%Y-%m-%dT%H-%M-%S")
    directory_parts = ["evaluate_model", _safe_path_part(task_name), _safe_path_part(checkpoint_name)]

    target_dir = log_dir.joinpath(*directory_parts)
    target_dir.mkdir(parents=True, exist_ok=True)

    log_path = target_dir / f"{timestamp}.json"
    duplicate_idx = 1
    while log_path.exists():
        log_path = target_dir / f"{timestamp}_{duplicate_idx:02d}.json"
        duplicate_idx += 1

    with open(log_path, "w") as f:
        import json

        json.dump(payload, f, indent=2, sort_keys=True)

    print(f"Saved evaluation stats log to: {log_path}")
    return log_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", type=str, required=False, nargs="*")
    parser.add_argument("--wt-path", type=str, default=None)

    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0, help="Simulator, policy, NumPy, and Python RNG seed.")
    parser.add_argument("--n-envs", type=int, default=1)
    parser.add_argument("--n-rollouts", type=int, default=1)
    parser.add_argument("--randomness", type=str, default="low")
    parser.add_argument(
        "--disable-obstacle-randomization",
        action="store_true",
        help="Keep the simulator obstacle at its nominal pose for camera tuning.",
    )
    parser.add_argument(
        "--task",
        "-f",
        type=str,
        nargs="+",
        choices=[
            "one_leg",
            "lamp",
            "round_table",
            "desk",
            "square_table",
            "cabinet",
            "mug_rack",
            "factory_peg_hole",
            "bimanual_insertion",
        ],
        required=True,
    )
    parser.add_argument("--n-parts-assemble", type=int, default=None)

    parser.add_argument("--save-rollouts", action="store_true")
    parser.add_argument("--save-failures", action="store_true")
    parser.add_argument(
        "--init-state-file",
        type=str,
        default=None,
        help="Path to .npz file with training init states for train-init evaluation.",
    )
    parser.add_argument("--store-full-resolution-video", action="store_true")
    parser.add_argument(
        "--preserve-full-frame-images",
        action="store_true",
        help="Store rollout RGB-D frames as 240x320 instead of cropping to 224x224.",
    )

    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--leaderboard", action="store_true")

    # Define what should be done if the success rate fields are already present
    parser.add_argument(
        "--if-exists",
        type=str,
        choices=["skip", "overwrite", "append", "error"],
        default="error",
    )
    parser.add_argument(
        "--run-state",
        type=str,
        default=None,
        choices=["running", "finished", "failed", "crashed"],
        nargs="*",
    )

    # For batch evaluating runs from a sweep or a project
    parser.add_argument("--sweep-id", type=str, default=None)
    parser.add_argument("--project-id", type=str, default=None)

    parser.add_argument("--continuous-mode", action="store_true")
    parser.add_argument(
        "--continuous-interval",
        type=int,
        default=60,
        help="Pause interval before next evaluation",
    )
    parser.add_argument("--ignore-currently-evaluating-flag", action="store_true")

    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--store-video-wandb", action="store_true")
    parser.add_argument("--eval-top-k", type=int, default=None)
    parser.add_argument(
        "--action-type", type=str, default="pos", choices=["delta", "pos", "relative"]
    )
    parser.add_argument("--prioritize-fewest-rollouts", action="store_true")
    parser.add_argument("--multitask", action="store_true")
    parser.add_argument("--compress-pickles", action="store_true")
    parser.add_argument(
        "--output-only-pickle",
        action="store_true",
        help="When saving rollouts locally, only write pickle files and skip txt/mp4 side outputs.",
    )
    parser.add_argument(
        "--output-only-video",
        action="store_true",
        help="When saving rollouts locally, write MP4 files without the large trajectory pickle.",
    )
    parser.add_argument("--max-rollouts", type=int, default=None)
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable verbose assembly debug output from the evaluation environments.",
    )
    parser.add_argument("--max-rollout-steps", type=int, default=None)
    parser.add_argument("--april-tags", action="store_true")
    parser.add_argument(
        "--sim-front-camera-preset",
        type=str,
        default=None,
        help="Simulation front-camera preset, e.g. original or locked_20260910.",
    )
    parser.add_argument(
        "--wrist-image-transform",
        choices=("checkpoint", "legacy-resize", "center-crop-224"),
        default="checkpoint",
        help=(
            "Policy-facing wrist RGB-D spatial transform. Use center-crop-224 "
            "for checkpoints trained on canonical 224x224 center-cropped LMDBs; "
            "checkpoint preserves the transform saved in the training config."
        ),
    )
    parser.add_argument(
        "--policy-depth-contract",
        choices=("auto", "legacy-signed", "positive-meters"),
        default="auto",
        help=(
            "Actor-facing RGB-D convention. Use legacy-signed for historical "
            "main checkpoints and positive-meters for the new main-3-seed "
            "protocol. This does not change the legacy VLM image/point contract."
        ),
    )

    parser.add_argument(
        "--observation-space", choices=["image", "state"], default="state"
    )
    parser.add_argument("--action-horizon", type=int, default=None)
    parser.add_argument(
        "--eepose-frame",
        default=ROBOT_BASE,
        help=EEPPOSE_FRAME_HELP + " In sim, original and sim-local are equivalent.",
    )
    parser.add_argument("--wt-type", type=str, default="best_success_rate")

    parser.add_argument("--stop-after-n-success", type=int, default=0)
    parser.add_argument("--break-on-n-success", action="store_true")
    parser.add_argument(
        "--target-successes",
        type=int,
        default=0,
        help="If >0, keep running rollouts until this many successes are collected. "
        "n-rollouts acts as the batch size per iteration.",
    )
    parser.add_argument(
        "--perturb-mode",
        type=str,
        choices=PERTURB_MODES,
        default="none",
        help="End-effector perturbation mode. All non-mode parameters live in src/eval/perturb_util.py.",
    )
    parser.add_argument(
        "--rollout-after-success",
        type=int,
        nargs="+",
        default=[0],
        help="After the success step, continue rollout for this many additional frames before stopping. Max rollout steps still apply.",
    )
    parser.add_argument(
        "--full-length-rollout",
        action="store_true",
        help="Continue each rollout until max rollout steps even after success, and save the full trajectory.",
    )
    parser.add_argument("--record-for-coverage", action="store_true")
    parser.add_argument("--annotate-skill", action="store_true")
    parser.add_argument(
        "--enable-annotation-verify",
        action="store_true",
        help="Enable consistency verification of guidance points during rollout. "
        "Flags offset_detected when guidance point drifts from its reference part "
        "within the same skill phase.",
    )
    parser.add_argument("--guidance-point-on-image", action="store_true")
    parser.add_argument("--grasp-annotation-on-image", action="store_true")
    parser.add_argument("--grasp-part-annotate", action="store_true")
    parser.add_argument("--guidance-point-colored", action="store_true")
    parser.add_argument("--grasp-annotation-colored", action="store_true")
    parser.add_argument("--skill-on-image", action="store_true")
    parser.add_argument(
        "--annotation-source",
        choices=["scripted", "vlm"],
        default="scripted",
        help="Source for policy skill and 2-D guidance point annotations.",
    )
    parser.add_argument(
        "--tracking-metric-type",
        choices=["auto", "position", "pose"],
        default="auto",
        help=(
            "Tracking target metric. Use pose to reproduce the P/O/T table "
            "definition used by the annotation-noise report."
        ),
    )
    parser.add_argument(
        "--vlm-base-url",
        default=os.environ.get("VLM_GUIDANCE_URL"),
        help="Base URL of the remote VLM guidance service.",
    )
    parser.add_argument("--vlm-timeout-seconds", type=float, default=10.0)
    parser.add_argument(
        "--vlm-policy-version",
        type=int,
        default=int(os.environ.get("VLM_POLICY_VERSION", "3")),
        help="Expected VLM service contract version (3=point, 4=point+Rotation6D).",
    )
    parser.add_argument(
        "--vlm-output-schema",
        choices=["skill_point", "skill_point_rotation6d"],
        default=os.environ.get("VLM_OUTPUT_SCHEMA"),
        help="Expected response schema advertised by the VLM service.",
    )
    parser.add_argument(
        "--vlm-expected-model-revision",
        default=os.environ.get("VLM_EXPECTED_MODEL_REVISION"),
        help=(
            "Exact VLM model revision required from /ready. Evaluation fails "
            "before rollout when the service exposes a different checkpoint."
        ),
    )
    parser.add_argument(
        "--vlm-invalid-prediction-policy",
        choices=("error", "blank", "reuse-previous"),
        default="error",
        help=(
            "Invalid VLM output handling. error reproduces the registered "
            "1-seed fail-fast contract; reuse-previous keeps the last valid "
            "query within the same rollout and records raw invalid frequency."
        ),
    )
    parser.add_argument(
        "--vlm-query-interval",
        type=int,
        default=0,
        help="Environment steps between VLM queries; 0 follows actor.action_horizon.",
    )
    parser.add_argument(
        "--vlm-noise-projection-samples",
        type=int,
        default=200,
        help=(
            "Per valid control-step GT/VLM pair, number of clipped standard-Gaussian "
            "3-D samples projected for every n0--n4 reference level."
        ),
    )
    parser.add_argument("--annotation-noise-pos-std-m", type=float, default=0.0)
    parser.add_argument("--annotation-noise-ori-std-deg", type=float, default=0.0)
    parser.add_argument("--annotation-noise-seed", type=int, default=0)
    parser.add_argument(
        "--record-fixed-guidance-noise",
        action="store_true",
        help=(
            "Persist clean, n2 (6 mm), and n4 (24 mm) 3-D/2-D guidance targets "
            "in every scripted raw pickle without drawing on source RGB."
        ),
    )
    parser.add_argument(
        "--annotation-noise-mode",
        type=str,
        choices=["gaussian_clip_2sigma", "uniform", "fixed_geodesic"],
        default="gaussian_clip_2sigma",
    )
    parser.add_argument(
        "--annotation-noise-apply-to",
        type=str,
        choices=["point", "grasp", "all"],
        default="all",
    )
    parser.add_argument(
        "--annotation-shuffle-guidance",
        action="store_true",
        help="Replace annotation guidance with a same-task donor from a clean bank.",
    )
    parser.add_argument(
        "--annotation-shuffle-bank",
        type=str,
        default=None,
        help="Guidance bank JSON file, or directory containing one JSON per task.",
    )
    parser.add_argument("--annotation-shuffle-seed", type=int, default=0)
    parser.add_argument(
        "--guidance-bank-out-dir",
        type=str,
        default=None,
        help="Write clean per-skill guidance donors to <dir>/<task>.json.",
    )
    parser.add_argument(
        "--state-bank-out-dir",
        type=str,
        default=None,
        help=(
            "Capture restorable scripted-provenance FurnitureBench intermediate "
            "states into this new or empty directory."
        ),
    )
    parser.add_argument(
        "--state-bank-skill-offsets",
        type=int,
        nargs="+",
        default=[0, 8, 16, 32],
        help="Zero-based frame offsets from each skill-state entry to capture.",
    )
    parser.add_argument(
        "--state-bank-stride",
        type=int,
        default=0,
        help="Also capture every N frames within a skill; 0 disables stride capture.",
    )
    parser.add_argument(
        "--state-bank-no-preview",
        action="store_true",
        help="Do not embed raw wrist/front RGB previews in state records.",
    )

    parser.add_argument("--save-rollouts-suffix", type=str, default="")
    parser.add_argument(
        "--max-saved-rollouts",
        type=int,
        default=-1,
        help=(
            "Maximum saved trajectories per task; 0 saves none and the default "
            "-1 preserves unlimited saving."
        ),
    )
    parser.add_argument(
        "--rollout-suffix-model-name",
        type=str,
        default=None,
        help=(
            "Optional extra subdirectory inserted into the raw rollout save path "
            "(placed after task-group suffix and before success/failure)."
        ),
    )
    parser.add_argument(
        "--task-group",
        type=str,
        default=None,
        help="Optional task group name used for rollout path suffix when running multitask via subprocesses.",
    )
    parser.add_argument(
        "--task-summary-out",
        type=str,
        default=None,
        help="Optional path to write JSON summary for this task run.",
    )

    # params for RGBD
    parser.add_argument("--save-depth-image", action="store_true", help="Enable depth images collection")
    # additional params for point cloud observation
    parser.add_argument("--save-pc-for-dp3", action="store_true", help="Enable point cloud generation and pickle export for DP3")
    parser.add_argument("--pc-points", type=int, default=4096, help="Downsampled point count for generated point clouds")
    parser.add_argument("--pc-bbox-half-extent", type=float, nargs="+", default=[0.2], help="Half-extent of the cubic bbox for point cloud cropping (in meters). Can be scalar or [x, y, z]")
    parser.add_argument(
        "--pc-downsample-mode",
        type=str,
        default="random",
        choices=["random", "uniform", "fps"],
        help="Downsample mode for point cloud generation",
    )
    parser.add_argument(
        "--pc-bbox-crop-mode",
        type=str,
        default="eepose-centered",
        choices=["eepose-centered", "fixed-scene"],
        help="Mode for 3D bbox cropping: 'eepose-centered' (default) or 'fixed-scene'",
    )

    # Parse the arguments
    args = parser.parse_args()

    try:
        resolved_eepose_frame = resolve_eepose_frame(
            args.eepose_frame, original_frame=SIM_LOCAL
        )
    except ValueError as exc:
        parser.error(str(exc))
    if resolved_eepose_frame not in {ROBOT_BASE, SIM_LOCAL}:
        parser.error(
            f"eepose frame {resolved_eepose_frame!r} is not available in simulation"
        )

    # Validate the arguments
    validate_args(args)
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.max_saved_rollouts < -1:
        parser.error("--max-saved-rollouts must be -1 or greater")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    print(f"Simulator and policy seed: {args.seed}")
    annotation_noise_config = make_annotation_noise_config(
        pos_std_m=args.annotation_noise_pos_std_m,
        ori_std_deg=args.annotation_noise_ori_std_deg,
        seed=args.annotation_noise_seed,
        mode=("shuffle" if args.annotation_shuffle_guidance else args.annotation_noise_mode),
        apply_to=args.annotation_noise_apply_to,
        shuffle_seed=args.annotation_shuffle_seed,
        shuffle_bank_path=args.annotation_shuffle_bank,
    )
    print(f"Annotation noise config: {annotation_noise_config.to_dict()}")

    # Make the device
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    tasks: List[str] = args.task if isinstance(args.task, list) else [args.task]
    rollout_after_success_by_task = resolve_rollout_after_success_by_task(
        tasks, args.rollout_after_success
    )
    if len(tasks) > 1:
        args.multitask = True
    task_group = (
        args.task_group
        if args.task_group is not None
        else ("+".join(tasks) if len(tasks) > 1 else None)
    )
    eval_logs_dir = _default_eval_logs_dir()

    # If multiple tasks are provided, run each task in a fresh process to avoid IsaacGym core dumps.
    is_child = os.environ.get("RR_EVAL_MT_CHILD", "0") == "1"
    if len(tasks) > 1 and not is_child:
        base_argv = []
        skip_next = False
        raw_argv = sys.argv[1:]
        i = 0
        while i < len(raw_argv):
            arg = raw_argv[i]
            if skip_next:
                skip_next = False
                i += 1
                continue
            if arg in ["-f", "--task"]:
                i += 1
                while i < len(raw_argv) and not raw_argv[i].startswith("-"):
                    i += 1
                continue
            if arg == "--rollout-after-success":
                i += 1
                while i < len(raw_argv) and not raw_argv[i].startswith("-"):
                    i += 1
                continue
            if arg in ["--task-group", "--task-summary-out"]:
                skip_next = True
                i += 1
                continue
            base_argv.append(arg)
            i += 1

        total_success_all_tasks = 0
        total_rollouts_all_tasks = 0
        per_task_summaries = {}

        for task in tasks:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".json") as tmp:
                tmp.write(b"{}")
                summary_path = tmp.name

            cmd = [
                sys.executable,
                "-m",
                "src.eval.evaluate_model",
                *base_argv,
                "-f",
                task,
                "--rollout-after-success",
                str(rollout_after_success_by_task[task]),
            ]
            if task_group is not None:
                cmd.extend(["--task-group", task_group])
            cmd.extend(["--task-summary-out", summary_path])

            child_env = os.environ.copy()
            child_env["RR_EVAL_MT_CHILD"] = "1"
            result = subprocess.run(cmd, env=child_env)
            if result.returncode != 0:
                print(f"[ERROR] Task {task} failed with return code {result.returncode}")
                sys.exit(result.returncode)

            try:
                import json

                with open(summary_path, "r") as f:
                    summary = json.load(f)
                task_n_success = summary.get("n_success", 0)
                task_n_rollouts = summary.get("n_rollouts", 0)
                per_task_summaries[task] = summary
                total_success_all_tasks += task_n_success
                total_rollouts_all_tasks += task_n_rollouts
            finally:
                try:
                    os.remove(summary_path)
                except OSError:
                    pass

        print("Final success rate summary:")
        for task in tasks:
            task_summary = per_task_summaries.get(
                task, {"n_success": 0, "n_rollouts": 0}
            )
            print(
                f"Success rate ({task}): "
                f"{format_success_rate(task_summary['n_success'], task_summary['n_rollouts'])}"
            )
        print(
            "Success rate (all tasks): "
            f"{format_success_rate(total_success_all_tasks, total_rollouts_all_tasks)}"
        )
        first_task_summary = per_task_summaries.get(tasks[0], {}) if tasks else {}
        child_point_error_summaries = [
            summary["vlm_point_error"]
            for summary in per_task_summaries.values()
            if summary.get("vlm_point_error")
        ]
        multitask_vlm_point_error = (
            merge_vlm_point_error_summaries(child_point_error_summaries)
            if child_point_error_summaries
            else None
        )
        child_noise_summaries = [
            summary["annotation_noise_stats"]
            for summary in per_task_summaries.values()
            if summary.get("annotation_noise_stats")
        ]
        multitask_payload = {
            "task_group": task_group,
            "checkpoint_name": first_task_summary.get(
                "checkpoint_name", _resolve_checkpoint_name(args)
            ),
            "checkpoint_path": first_task_summary.get("checkpoint_path"),
            "training_config": first_task_summary.get("training_config"),
            "eval_annotation_config": first_task_summary.get(
                "eval_annotation_config"
            ),
            "annotation_noise_config": annotation_noise_config.to_dict(),
            "eval_randomness": args.randomness,
            "simulator_seed": args.seed,
            "n_envs": args.n_envs,
            "observation_space": args.observation_space,
            "action_type": args.action_type,
            "annotation_source": args.annotation_source,
            "eval_command": sys.argv,
            "n_success": total_success_all_tasks,
            "n_rollouts": total_rollouts_all_tasks,
            "success_rate": (
                total_success_all_tasks / total_rollouts_all_tasks
                if total_rollouts_all_tasks > 0
                else None
            ),
            "vlm_point_error": multitask_vlm_point_error,
            "annotation_noise_stats": merge_annotation_noise_summaries(
                child_noise_summaries
            ),
            "vlm_model_revision": first_task_summary.get("vlm_model_revision"),
            "per_task": per_task_summaries,
        }
        _write_eval_stats_log(
            log_dir=eval_logs_dir,
            task_name=task_group or "multitask",
            checkpoint_name=multitask_payload["checkpoint_name"],
            payload=multitask_payload,
        )
        sys.exit(0)

    primary_task = tasks[0]
    primary_spf = f"{primary_task}/" if args.multitask else ""

    vlm_client = None
    if args.annotation_source == "vlm":
        vlm_client = VLMGuidanceClient(
            args.vlm_base_url,
            timeout_seconds=args.vlm_timeout_seconds,
            expected_policy_version=args.vlm_policy_version,
            expected_output_schema=args.vlm_output_schema,
            expected_model_revision=args.vlm_expected_model_revision,
            invalid_prediction_policy=args.vlm_invalid_prediction_policy,
        )
        readiness = vlm_client.check_ready()
        print(
            "VLM guidance ready: "
            f"url={args.vlm_base_url} revision={readiness.get('model_revision')} "
            f"device={readiness.get('device')} "
            f"request_mode={'batch_with_singleton_422_retry' if readiness.get('model_mode') == 'original_sft' else 'batch'}"
        )

    # Get the environment(s)
    # TODO: This needs to be changed to enable recreation the env for each run
    print(
        f"Creating the environment(s) with action_type {args.action_type} (this needs to be changed to enable recreation the env for each run)"
    )
    env: Optional[Env] = None
    env_task: Optional[str] = None
    run: Optional[Run] = None

    summary_total_success = 0
    summary_total_rollouts = 0
    summary_state_counts: Dict[str, int] = {}
    summary_skill_completion_counts: Dict[str, int] = {}
    summary_step_counts: Dict[str, int] = {}
    summary_step_completion_counts: Dict[str, int] = {}
    summary_tracking_error: Optional[Dict[str, Any]] = None
    summary_annotation_noise_stats: Optional[Dict[str, Any]] = None
    summary_vlm_point_error: Optional[Dict[str, Any]] = None
    summary_vlm_model_revision: Optional[str] = None
    summary_saved_rollouts = 0
    summary_checkpoint_name: Optional[str] = None
    summary_checkpoint_path: Optional[str] = None
    summary_training_config: Optional[Dict[str, Any]] = None
    summary_eval_annotation_config: Optional[Dict[str, Any]] = None

    # Start the evaluation loop
    print(f"Starting evaluation loop in continuous mode: {args.continuous_mode}")
    try:
        while True:
            runs = get_runs(args, map_location=device)

            if args.eval_top_k is not None:
                runs = sorted(
                    runs,
                    key=lambda current_run: current_run.summary.get(
                        primary_spf + "success_rate", 0
                    ),
                    reverse=True,
                )[: args.eval_top_k]

            runs = sorted(
                runs,
                key=lambda current_run: current_run.summary.get(
                    primary_spf + "n_rollouts", 0
                ),
            )

            print(f"Found {len(runs)} runs to evaluate:")
            for current_run in runs:
                print(
                    f"    Run: {current_run.name}: "
                    f"{current_run.summary.get(primary_spf + 'n_rollouts', 0)}, "
                    f"{current_run.summary.get(primary_spf + 'success_rate', None)}"
                )

            for run in runs:
                if not args.wt_path:
                    api = get_wandb_api()
                    api.flush()
                    run = api.run("/".join([run.project, run.id]))

                if (
                    run.config.get("currently_evaluating", False)
                    and not args.ignore_currently_evaluating_flag
                ):
                    print(f"Run: {run.name} is currently being evaluated, skipping")
                    continue

                if args.wandb:
                    print(
                        f"Setting currently_evaluating flag to true for run: {run.name}"
                    )
                    run.config["currently_evaluating"] = True
                    run.update()

                test_epoch_loss = run.summary.get("test_epoch_loss", None)
                print(
                    f"Evaluating run: {run.name} at test_epoch_loss: {test_epoch_loss}"
                )

                checkpoint_path = args.wt_path
                checkpoint_payload: Any
                if args.wt_path:
                    checkpoint_payload = run.checkpoint
                else:
                    checkpoint_payload, checkpoint_path = load_checkpoint_payload(
                        run=run,
                        wt_type=args.wt_type,
                        map_location=device,
                    )
                    if checkpoint_path is None:
                        print(
                            f"Skipping run: {run.name} as no weights for wt_type: {args.wt_type} were found"
                        )
                        if args.wandb:
                            run.config["currently_evaluating"] = False
                            run.update()
                        continue

                checkpoint_cfg = (
                    checkpoint_payload.get("config")
                    if isinstance(checkpoint_payload, dict)
                    else None
                )
                cfg = OmegaConf.create(
                    checkpoint_cfg if checkpoint_cfg is not None else run.config
                )
                assert cfg.control.control_mode == args.action_type
                validate_annotation_config(cfg)
                if (
                    cfg.get("data", {}).get("gripper_action_vector", False)
                    and args.annotation_source != "scripted"
                ):
                    raise ValueError(
                        "gripper_action_vector evaluation requires "
                        "--annotation-source scripted."
                    )

                print(OmegaConf.to_yaml(cfg))

                if "base_policy" in cfg:
                    print("Applying residual field hotfix")
                    cfg.action_dim = cfg.base_policy.action_dim

                if "student_policy" in cfg:
                    print("Applying dagger field hotfix")
                    cfg.action_dim = cfg.student_policy.action_dim

                if "critic" in cfg:
                    print("Applying critic field hotfix")
                    cfg.actor.critic = cfg.critic
                    cfg.actor.init_logstd = cfg.init_logstd
                    cfg.discount = cfg.base_policy.discount

                requires_skill_input = model_requires_skill_input(cfg)
                uses_guidance_point = model_uses_guidance_point(cfg)
                uses_guidance_point_colored = model_uses_guidance_point_colored(cfg)
                uses_grasp = model_uses_grasp(cfg)
                uses_grasp_colored = model_uses_grasp_colored(cfg)
                uses_grasp_part = model_uses_grasp_part(cfg)
                resolved_eval_annotations = _resolve_eval_annotation_settings(cfg, args)
                actor_name = cfg.actor_name if "actor_name" in cfg else cfg.actor.name
                # The canonical dataset contract uses positive metric depth,
                # while Isaac Gym's camera tensor is negative along camera z.
                # Older single-FB checkpoints may not carry a complete
                # observation_type field, so retain the RGB-D encoder fallback.
                cfg_observation_type = str(cfg.get("observation_type", ""))
                cfg_vision_model = str(
                    cfg.get("vision_encoder", {}).get("model", "")
                    if isinstance(cfg.get("vision_encoder", {}), (dict, DictConfig))
                    else ""
                )
                resolved_policy_depth_contract = resolve_policy_depth_contract(
                    observation_type=cfg_observation_type,
                    vision_model=cfg_vision_model,
                    requested=args.policy_depth_contract,
                )
                policy_requires_depth = (
                    resolved_policy_depth_contract != "not_applicable"
                )
                depth_positive_meters = (
                    resolved_policy_depth_contract == "positive_meters"
                )
                print(
                    "Skill input requirement: "
                    f"{requires_skill_input} "
                    f"(observation_type={cfg.observation_type}, "
                    f"actor={actor_name}, skill_dim={cfg.get('skill_dim', None)})"
                )
                print(
                    "Annotation config: "
                    f"guidance_point={uses_guidance_point} "
                    f"guidance_point_colored={uses_guidance_point_colored} "
                    f"grasp={uses_grasp} "
                    f"grasp_colored={uses_grasp_colored} "
                    f"grasp_part={uses_grasp_part}"
                )
                _print_eval_annotation_resolution(resolved_eval_annotations)
                print(
                    "Policy depth contract: "
                    f"requested={args.policy_depth_contract} "
                    f"resolved={resolved_policy_depth_contract}"
                )
                if args.action_horizon is not None:
                    cfg.actor.action_horizon = args.action_horizon
                    print(f"Overriding action_horizon to {args.action_horizon}")

                actor: Actor = get_actor(cfg=cfg, device=device)

                if args.wrist_image_transform == "center-crop-224":
                    actor.camera1_transform.spatial_transform = (
                        CENTER_CROP_224_SPATIAL_TRANSFORM
                    )
                elif args.wrist_image_transform == "legacy-resize":
                    actor.camera1_transform.spatial_transform = (
                        LEGACY_224_SPATIAL_TRANSFORM
                    )
                resolved_wrist_image_transform = (
                    actor.camera1_transform.spatial_transform
                )
                resolved_wrist_policy_size = (
                    [240, 320]
                    if resolved_wrist_image_transform == "none"
                    else [224, 224]
                )
                print(
                    "Resolved wrist image transform: "
                    f"requested={args.wrist_image_transform} "
                    f"actor={resolved_wrist_image_transform}"
                )

                if isinstance(actor, DiffusionPolicy):
                    actor.inference_steps = 4

                checkpoint_name = _resolve_checkpoint_name_from_path(
                    args, checkpoint_path
                )
                model_state_dict = _extract_model_state_dict(checkpoint_payload)
                if cfg.actor.name != "dp3":
                    actor.load_state_dict(model_state_dict)
                actor.eval()
                actor.to(device)

                summary_checkpoint_name = checkpoint_name
                summary_checkpoint_path = checkpoint_path
                summary_training_config = _config_to_plain_dict(cfg)
                summary_eval_annotation_config = resolved_eval_annotations

                total_success = 0
                total_rollouts = 0

                for task in tasks:
                    task_rollout_after_success = rollout_after_success_by_task[task]
                    spf = f"{task}/" if args.multitask else ""
                    rollout_max_steps = (
                        task_timeout(task, n_parts=args.n_parts_assemble)
                        if args.max_rollout_steps is None
                        else args.max_rollout_steps
                    )

                    if args.max_rollouts is not None:
                        if run.summary.get(spf + "n_rollouts", 0) >= args.max_rollouts:
                            print(
                                f"Run: {run.name} task {task} has already been evaluated "
                                f"{run.summary.get(spf + 'n_rollouts', 0)} times, skipping"
                            )
                            continue

                    how_update = "overwrite"
                    if run.summary.get(spf + "success_rate", None) is not None:
                        if args.if_exists == "skip":
                            print(
                                f"Run: {run.name} task {task} has already been evaluated, skipping"
                            )
                            continue
                        if args.if_exists == "error":
                            raise ValueError(
                                f"Run: {run.name} task {task} has already been evaluated"
                            )
                        if args.if_exists == "overwrite":
                            print(
                                f"Run: {run.name} task {task} has already been evaluated, overwriting"
                            )
                            how_update = "overwrite"
                        elif args.if_exists == "append":
                            print(
                                f"Run: {run.name} task {task} has already been evaluated, appending"
                            )
                            how_update = "append"

                    explicit_rollout_suffix = args.save_rollouts_suffix.strip()
                    suffix = explicit_rollout_suffix
                    if actor_name == "dp3":
                        suffix = "dp3"
                    if args.save_pc_for_dp3:
                        suffix = f"pc/{args.pc_points}/{args.pc_downsample_mode}"
                    image_mode = "rgbd" if args.save_depth_image else "rgb"
                    image_annotation_tokens = []
                    if resolved_eval_annotations["grasp_part_annotate"]:
                        part_token = "grasp-part"
                        if (
                            resolved_eval_annotations["grasp_annotation_colored"]
                            or resolved_eval_annotations["guidance_point_colored"]
                        ):
                            part_token += "-colored"
                        image_annotation_tokens.append(part_token)
                    if resolved_eval_annotations["grasp_annotation_on_image"]:
                        grasp_token = "grasp"
                        if resolved_eval_annotations["grasp_annotation_colored"]:
                            grasp_token += "-colored"
                        image_annotation_tokens.append(grasp_token)
                    if resolved_eval_annotations["guidance_point_on_image"]:
                        point_token = "point"
                        if resolved_eval_annotations["guidance_point_colored"]:
                            point_token += "-colored"
                        image_annotation_tokens.append(point_token)

                    if explicit_rollout_suffix:
                        # The caller owns the dataset namespace.  This is
                        # required when several independent rollout campaigns
                        # use the same checkpoint with different annotations.
                        pass
                    elif image_annotation_tokens:
                        suffix = "-".join([image_mode, *image_annotation_tokens])
                    elif args.annotate_skill:
                        if args.skill_on_image:
                            skill_tokens = ["skill"]
                            if args.guidance_point_colored:
                                skill_tokens.append("colored")
                            suffix = "-".join([image_mode, *skill_tokens])
                        else:
                            suffix = f"{image_mode}-only-skill"
                    elif args.save_depth_image:
                        suffix = image_mode
                    if args.annotation_source == "vlm" and not explicit_rollout_suffix:
                        suffix = f"{suffix}-vlm" if suffix else "vlm"
                    if task_group:
                        suffix = f"{suffix}/{task_group}" if suffix else task_group
                    if args.rollout_suffix_model_name is not None:
                        model_name = args.rollout_suffix_model_name.strip()
                        if model_name:
                            suffix = f"{suffix}/{model_name}" if suffix else model_name

                    save_dir = (
                        trajectory_save_dir(
                            controller="diffik",
                            domain="sim",
                            task=task,
                            demo_source="rollout",
                            randomness=args.randomness,
                            suffix=suffix,
                            create=True,
                        )
                        if args.save_rollouts
                        else None
                    )
                    rollout_path_hint = (
                        save_dir
                        if save_dir is not None
                        else (
                            Path("diffik")
                            / "sim"
                            / task
                            / "rollout"
                            / args.randomness
                            / suffix
                        )
                    )

                    if args.store_video_wandb:
                        wandb.init(
                            project=run.project,
                            entity=run.entity,
                            id=run.id,
                            resume="allow",
                        )

                    if env is None or env_task != task:
                        if env is not None and env_task != task:
                            close_fn = getattr(env, "close", None)
                            if callable(close_fn):
                                close_fn()
                            env = None
                            env_task = None

                        env_obs_keys = None
                        if (
                            args.save_pc_for_dp3
                            or args.save_depth_image
                            or actor_name == "dp3"
                            or policy_requires_depth
                        ):
                            from src.gym import FULL_OBS

                            env_obs_keys = list(FULL_OBS)
                            if args.observation_space == "state":
                                env_obs_keys = [
                                    key
                                    for key in env_obs_keys
                                    if "color_image" not in key
                                ]
                            if "depth_image1" not in env_obs_keys:
                                env_obs_keys.append("depth_image1")
                            if "depth_image2" not in env_obs_keys:
                                env_obs_keys.append("depth_image2")

                        env = get_rl_env(
                            gpu_id=args.gpu,
                            task=task,
                            num_envs=args.n_envs,
                            randomness=args.randomness,
                            observation_space=args.observation_space,
                            max_env_steps=5_000,
                            resize_img=False,
                            act_rot_repr=cfg.control.act_rot_repr,
                            action_type=args.action_type,
                            april_tags=args.april_tags,
                            verbose=args.verbose,
                            debug=args.debug,
                            headless=not args.visualize,
                            obs_keys=env_obs_keys,
                            depth_positive_meters=depth_positive_meters,
                            randomize_obstacle=not args.disable_obstacle_randomization,
                            sim_front_camera_preset=args.sim_front_camera_preset,
                        )
                        env_task = task

                    pc_generator = None
                    if args.save_pc_for_dp3 or actor_name == "dp3":
                        bbox_ext = args.pc_bbox_half_extent
                        if isinstance(bbox_ext, list) and len(bbox_ext) == 1:
                            bbox_ext = bbox_ext[0]
                        pc_generator = PointCloudGenerator(
                            env=env,
                            camera_name="front",
                            max_points=args.pc_points,
                            bbox_half_extent=bbox_ext,
                            bbox_crop_mode=args.pc_bbox_crop_mode,
                        )

                    print(
                        f"Starting rollout of run: {run.name} task: {task} "
                        f"(rollout_after_success={task_rollout_after_success}, "
                        f"perturb_mode={args.perturb_mode})"
                    )

                    # Load init states for train-init evaluation
                    task_init_states = None
                    if args.init_state_file is not None:
                        import numpy as np
                        data = np.load(args.init_state_file, allow_pickle=True)
                        tasks_arr = data["tasks"]
                        parts_poses_arr = data["parts_poses"]
                        joints_arr = data["joint_positions"]
                        gf1_arr = data.get("gripper_finger_1_pos", data.get("gripper_finger_1"))
                        # v2 npz uses gripper_finger_1_pos; v1 used gripper_finger_1 + gripper_finger_2
                        has_gf2 = "gripper_finger_2" in data

                        # Filter init states by current task
                        task_init_states = []
                        for i in range(len(tasks_arr)):
                            if tasks_arr[i] == task:
                                pp = np.asarray(parts_poses_arr[i], dtype=np.float64)
                                # Use default Franka joint positions (same as env.reset() default)
                                DEFAULT_JP = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785], dtype=np.float64)
                                state = {
                                    "robot_state": {
                                        "joint_positions": DEFAULT_JP.copy(),
                                        "gripper_finger_1_pos": 0.04,
                                        "gripper_finger_2_pos": 0.04,
                                    },
                                    "parts_poses": pp,
                                }
                                task_init_states.append(state)
                        print(
                            f"Loaded {len(task_init_states)} training init states "
                            f"for task '{task}' (from {args.init_state_file})"
                        )
                        if not task_init_states:
                            print(
                                f"Warning: No init states found for task '{task}', "
                                f"falling back to random env reset."
                            )
                            task_init_states = None

                    actor.set_task(task2idx[task])
                    perturb_runner = (
                        None
                        if args.perturb_mode == "none"
                        else PerturbRunner(args.perturb_mode)
                    )
                    rollout_stats = calculate_success_rate(
                        actor=actor,
                        env=env,
                        n_rollouts=args.n_rollouts,
                        target_successes=args.target_successes or None,
                        rollout_max_steps=rollout_max_steps,
                        epoch_idx=0,
                        discount=cfg.discount,
                        rollout_save_dir=save_dir,
                        save_failures=args.save_failures,
                        n_parts_assemble=args.n_parts_assemble,
                        compress_pickles=args.compress_pickles,
                        resize_video=not args.store_full_resolution_video,
                        preserve_full_frame_images=args.preserve_full_frame_images,
                        break_on_n_success=args.break_on_n_success,
                        stop_after_n_success=args.stop_after_n_success,
                        rollout_after_success=task_rollout_after_success,
                        full_length_rollout=args.full_length_rollout,
                        record_first_state_only=args.record_for_coverage,
                        pc_generator=pc_generator,
                        annotate_skill=resolved_eval_annotations["annotate_skill"],
                        enable_annotation_verify=args.enable_annotation_verify,
                        annotate_guidance_point=resolved_eval_annotations["policy_annotate_guidance_point"],
                        annotate_grasp=resolved_eval_annotations["policy_annotate_grasp"],
                        guidance_point_on_image=resolved_eval_annotations["guidance_point_on_image"],
                        grasp_annotation_on_image=resolved_eval_annotations["grasp_annotation_on_image"],
                        grasp_part_annotate=resolved_eval_annotations["grasp_part_annotate"],
                        guidance_point_colored=resolved_eval_annotations["guidance_point_colored"],
                        grasp_annotation_colored=resolved_eval_annotations["grasp_annotation_colored"],
                        model_guidance_point_colored=resolved_eval_annotations["policy_guidance_point_colored"],
                        model_grasp_annotation_colored=resolved_eval_annotations["policy_grasp_annotation_colored"],
                        model_grasp_part_annotate=resolved_eval_annotations["policy_grasp_part_annotate"],
                        model_grasp_axes_mode=resolved_eval_annotations["policy_grasp_axes_mode"],
                        skill_on_image=resolved_eval_annotations["skill_on_image"],
                        provide_skill_input=requires_skill_input,
                        # Skill/tracking statistics are data products, not video
                        # annotations.  In particular, RGBD+GP checkpoints do not
                        # draw skill text, but a task summary must still contain
                        # their per-skill progress and pose-tracking metrics.
                        collect_skill_stats=bool(
                            args.task_summary_out
                            or resolved_eval_annotations["annotate_skill"]
                        ),
                        annotation_noise_config=annotation_noise_config,
                        eepose_frame=args.eepose_frame,
                        output_only_pickle=args.output_only_pickle,
                        output_only_video=args.output_only_video,
                        perturb_runner=perturb_runner,
                        init_states=task_init_states,
                        max_saved_rollouts=(
                            args.max_saved_rollouts
                            if args.max_saved_rollouts >= 0
                            else None
                        ),
                        guidance_bank_out=(
                            Path(args.guidance_bank_out_dir) / f"{task}.json"
                            if args.guidance_bank_out_dir
                            else None
                        ),
                        annotation_source=args.annotation_source,
                        vlm_client=vlm_client,
                        vlm_query_interval=(
                            args.vlm_query_interval
                            if args.vlm_query_interval > 0
                            else None
                        ),
                        tracking_metric_type=(
                            None
                            if args.tracking_metric_type == "auto"
                            else args.tracking_metric_type
                        ),
                        vlm_noise_projection_samples=(
                            args.vlm_noise_projection_samples
                        ),
                        record_fixed_guidance_noise=args.record_fixed_guidance_noise,
                        guidance_noise_seed=args.annotation_noise_seed,
                        state_bank_out_dir=(
                            Path(args.state_bank_out_dir)
                            if args.state_bank_out_dir
                            else None
                        ),
                        state_bank_skill_offsets=tuple(args.state_bank_skill_offsets),
                        state_bank_stride=args.state_bank_stride,
                        state_bank_include_preview=not args.state_bank_no_preview,
                        state_bank_source_metadata=(
                            {
                                "policy_kind": "rl_expert",
                                "checkpoint_path": str(
                                    Path(checkpoint_path).expanduser().resolve()
                                ),
                                "checkpoint_sha256": _sha256_file(
                                    Path(checkpoint_path).expanduser().resolve()
                                ),
                                "command": [sys.executable, *sys.argv],
                                "annotation_source": args.annotation_source,
                            }
                            if args.state_bank_out_dir
                            else None
                        ),
                        collection_metadata={
                            "sim_front_camera_preset": (
                                getattr(env, "sim_front_camera_preset", None)
                                or args.sim_front_camera_preset
                            ),
                            "simulator_seed": int(args.seed),
                            "randomness": args.randomness,
                        },
                    )

                    if args.store_video_wandb:
                        wandb.finish()

                    success_rate = rollout_stats.success_rate
                    print(
                        f"Success rate ({task}): "
                        f"{format_success_rate(rollout_stats.n_success, rollout_stats.n_rollouts)}"
                    )
                    _print_skill_progress_stats(
                        task=task,
                        state_counts=rollout_stats.state_counts,
                        skill_completion_counts=rollout_stats.skill_completion_counts,
                        step_counts=rollout_stats.step_counts,
                        step_completion_counts=rollout_stats.step_completion_counts,
                    )
                    _print_tracking_error_stats(
                        task,
                        rollout_stats.tracking_error,
                    )
                    _print_vlm_point_error_stats(
                        task,
                        rollout_stats.vlm_point_error,
                    )
                    task_payload = {
                        "run_name": run.name,
                        "run_id": getattr(run, "id", None),
                        "task": task,
                        "task_group": task_group,
                        "checkpoint_name": checkpoint_name,
                        "checkpoint_path": checkpoint_path,
                        "training_config": summary_training_config,
                        "eval_annotation_config": summary_eval_annotation_config,
                        "annotation_noise_config": annotation_noise_config.to_dict(),
                        "eval_randomness": args.randomness,
                        "simulator_seed": args.seed,
                        "n_envs": args.n_envs,
                        "observation_space": args.observation_space,
                        "wrist_image_transform_requested": args.wrist_image_transform,
                        "wrist_image_transform": resolved_wrist_image_transform,
                        "wrist_image_input_size": [240, 320],
                        "wrist_image_policy_size": resolved_wrist_policy_size,
                        "policy_depth_contract_requested": args.policy_depth_contract,
                        "policy_requires_depth": policy_requires_depth,
                        "eval_depth_positive_meters": depth_positive_meters,
                        "eval_depth_contract": resolved_policy_depth_contract,
                        "action_type": args.action_type,
                        "annotation_source": args.annotation_source,
                        "eval_command": sys.argv,
                        "n_success": rollout_stats.n_success,
                        "success_criterion": "physics_reward",
                        "n_rollouts": rollout_stats.n_rollouts,
                        "n_saved_rollouts": rollout_stats.n_saved_rollouts,
                        "max_saved_rollouts": (
                            args.max_saved_rollouts if args.max_saved_rollouts >= 0 else None
                        ),
                        "success_rate": success_rate,
                        "rollout_max_steps": rollout_stats.rollout_max_steps,
                        "total_return": rollout_stats.total_return,
                        "total_reward": rollout_stats.total_reward,
                        "rollout_path_hint": str(rollout_path_hint),
                        "perturb_mode": args.perturb_mode,
                        "tracking_error": rollout_stats.tracking_error,
                        "annotation_noise_stats": rollout_stats.annotation_noise_stats,
                        "vlm_point_error": rollout_stats.vlm_point_error,
                        "vlm_model_revision": rollout_stats.vlm_model_revision,
                        "vlm_expected_model_revision": args.vlm_expected_model_revision,
                        "vlm_invalid_prediction_policy": args.vlm_invalid_prediction_policy,
                        "vlm_input_image_size": [240, 320],
                        "vlm_point_coordinate_frame": "front_original_320x240",
                        "vlm_transport": (
                            vlm_client.transport_stats() if vlm_client is not None else None
                        ),
                        **_build_progress_summary(
                            task=task,
                            state_counts=rollout_stats.state_counts,
                            skill_completion_counts=rollout_stats.skill_completion_counts,
                            step_counts=rollout_stats.step_counts,
                            step_completion_counts=rollout_stats.step_completion_counts,
                        ),
                    }
                    if perturb_runner is not None:
                        task_payload["perturb_stats"] = perturb_runner.stats.summary()
                    _write_eval_stats_log(
                        log_dir=eval_logs_dir,
                        task_name=task,
                        checkpoint_name=checkpoint_name,
                        payload=task_payload,
                    )

                    if args.wandb:
                        print("Writing to wandb...")
                        s: dict = run.summary

                        if how_update == "overwrite":
                            state_counts = dict(rollout_stats.state_counts)
                            skill_completion_counts = dict(
                                rollout_stats.skill_completion_counts
                            )
                            step_counts = dict(rollout_stats.step_counts)
                            step_completion_counts = dict(
                                rollout_stats.step_completion_counts
                            )
                        elif how_update == "append":
                            state_counts = _merge_count_dicts(
                                s.get(spf + "skill_state_counts"),
                                rollout_stats.state_counts,
                            )
                            skill_completion_counts = _merge_count_dicts(
                                s.get(spf + "skill_completion_counts"),
                                rollout_stats.skill_completion_counts,
                            )
                            step_counts = _merge_count_dicts(
                                s.get(spf + "assembly_step_counts"),
                                rollout_stats.step_counts,
                            )
                            step_completion_counts = _merge_count_dicts(
                                s.get(spf + "assembly_step_completion_counts"),
                                rollout_stats.step_completion_counts,
                            )
                        else:
                            raise ValueError(f"Invalid how_update: {how_update}")

                        progress_summary = _build_progress_summary(
                            task=task,
                            state_counts=state_counts,
                            skill_completion_counts=skill_completion_counts,
                            step_counts=step_counts,
                            step_completion_counts=step_completion_counts,
                        )

                        if how_update == "overwrite":
                            s[spf + "success_rate"] = success_rate
                            s[spf + "n_success"] = rollout_stats.n_success
                            s[spf + "n_rollouts"] = rollout_stats.n_rollouts
                            s[spf + "total_return"] = rollout_stats.total_return
                            s[spf + "average_return"] = (
                                rollout_stats.total_return / rollout_stats.n_rollouts
                            )
                            s[spf + "total_reward"] = rollout_stats.total_reward
                            s[spf + "average_reward"] = (
                                rollout_stats.total_reward / rollout_stats.n_rollouts
                            )
                        elif how_update == "append":
                            s[spf + "n_success"] = s.get(spf + "n_success", 0) + rollout_stats.n_success
                            s[spf + "n_rollouts"] = s.get(spf + "n_rollouts", 0) + rollout_stats.n_rollouts
                            s[spf + "success_rate"] = (
                                s[spf + "n_success"] / s[spf + "n_rollouts"]
                            )
                            s[spf + "total_return"] = (
                                s.get(spf + "total_return", 0) + rollout_stats.total_return
                            )
                            s[spf + "average_return"] = (
                                s[spf + "total_return"] / s[spf + "n_rollouts"]
                            )
                            s[spf + "total_reward"] = (
                                s.get(spf + "total_reward", 0) + rollout_stats.total_reward
                            )
                            s[spf + "average_reward"] = (
                                s[spf + "total_reward"] / s[spf + "n_rollouts"]
                            )

                        for key, value in progress_summary.items():
                            s[spf + key] = value

                        wandb_vlm_point_error = rollout_stats.vlm_point_error
                        if how_update == "append" and wandb_vlm_point_error:
                            existing_vlm_point_error = s.get(
                                spf + "vlm_point_error"
                            )
                            if existing_vlm_point_error:
                                wandb_vlm_point_error = merge_vlm_point_error_summaries(
                                    [existing_vlm_point_error, wandb_vlm_point_error]
                                )
                        if wandb_vlm_point_error:
                            s[spf + "vlm_point_error"] = wandb_vlm_point_error
                        if rollout_stats.vlm_model_revision:
                            s[spf + "vlm_model_revision"] = (
                                rollout_stats.vlm_model_revision
                            )
                        _write_vlm_point_error_to_wandb(
                            s,
                            spf,
                            wandb_vlm_point_error,
                        )

                        run.update()
                    else:
                        print("Not writing to wandb")

                    total_success += rollout_stats.n_success
                    total_rollouts += rollout_stats.n_rollouts
                    summary_total_success += rollout_stats.n_success
                    summary_total_rollouts += rollout_stats.n_rollouts
                    summary_saved_rollouts += rollout_stats.n_saved_rollouts
                    summary_state_counts = _merge_count_dicts(
                        summary_state_counts, rollout_stats.state_counts
                    )
                    summary_skill_completion_counts = _merge_count_dicts(
                        summary_skill_completion_counts,
                        rollout_stats.skill_completion_counts,
                    )
                    summary_step_counts = _merge_count_dicts(
                        summary_step_counts, rollout_stats.step_counts
                    )
                    summary_step_completion_counts = _merge_count_dicts(
                        summary_step_completion_counts,
                        rollout_stats.step_completion_counts,
                    )
                    if len(tasks) == 1:
                        summary_tracking_error = rollout_stats.tracking_error
                        summary_annotation_noise_stats = (
                            rollout_stats.annotation_noise_stats
                        )
                        if rollout_stats.vlm_point_error:
                            summary_vlm_point_error = (
                                merge_vlm_point_error_summaries(
                                    [
                                        summary_vlm_point_error,
                                        rollout_stats.vlm_point_error,
                                    ]
                                )
                                if summary_vlm_point_error
                                else rollout_stats.vlm_point_error
                            )
                        if rollout_stats.vlm_model_revision:
                            if (
                                summary_vlm_model_revision is not None
                                and summary_vlm_model_revision
                                != rollout_stats.vlm_model_revision
                            ):
                                raise RuntimeError("VLM revision changed across evaluations")
                            summary_vlm_model_revision = rollout_stats.vlm_model_revision

                if total_rollouts > 0:
                    print(
                        "Success rate (all tasks): "
                        f"{format_success_rate(total_success, total_rollouts)}"
                    )

                if args.wandb:
                    run.config["currently_evaluating"] = False
                    run.update()

                if args.prioritize_fewest_rollouts:
                    break

            if not args.continuous_mode:
                break

            print(
                f"Sleeping for {args.continuous_interval} seconds before checking for new runs..."
            )
            time.sleep(args.continuous_interval)

        if args.task_summary_out:
            import json

            with open(args.task_summary_out, "w") as f:
                progress_summary = _build_progress_summary(
                    task=primary_task if len(tasks) == 1 else task_group,
                    state_counts=summary_state_counts,
                    skill_completion_counts=summary_skill_completion_counts,
                    step_counts=summary_step_counts,
                    step_completion_counts=summary_step_completion_counts,
                )
                json.dump(
                    {
                        "task": primary_task if len(tasks) == 1 else task_group,
                        "checkpoint_name": summary_checkpoint_name,
                        "checkpoint_path": summary_checkpoint_path,
                        "training_config": summary_training_config,
                        "eval_annotation_config": summary_eval_annotation_config,
                        "annotation_noise_config": annotation_noise_config.to_dict(),
                        "eval_randomness": args.randomness,
                        "simulator_seed": args.seed,
                        "n_envs": args.n_envs,
                        "observation_space": args.observation_space,
                        "wrist_image_transform_requested": args.wrist_image_transform,
                        "wrist_image_transform": resolved_wrist_image_transform,
                        "wrist_image_input_size": [240, 320],
                        "wrist_image_policy_size": resolved_wrist_policy_size,
                        "policy_depth_contract_requested": args.policy_depth_contract,
                        "policy_requires_depth": policy_requires_depth,
                        "eval_depth_positive_meters": depth_positive_meters,
                        "eval_depth_contract": resolved_policy_depth_contract,
                        "action_type": args.action_type,
                        "annotation_source": args.annotation_source,
                        "eval_command": sys.argv,
                        "n_success": summary_total_success,
                        "success_criterion": "physics_reward",
                        "n_rollouts": summary_total_rollouts,
                        "n_saved_rollouts": summary_saved_rollouts,
                        "max_saved_rollouts": (
                            args.max_saved_rollouts if args.max_saved_rollouts >= 0 else None
                        ),
                        "success_rate": (
                            summary_total_success / summary_total_rollouts
                            if summary_total_rollouts > 0
                            else None
                        ),
                        "tracking_error": summary_tracking_error,
                        "annotation_noise_stats": summary_annotation_noise_stats,
                        "vlm_point_error": summary_vlm_point_error,
                        "vlm_model_revision": summary_vlm_model_revision,
                        "vlm_expected_model_revision": args.vlm_expected_model_revision,
                        "vlm_invalid_prediction_policy": args.vlm_invalid_prediction_policy,
                        "vlm_input_image_size": [240, 320],
                        "vlm_point_coordinate_frame": "front_original_320x240",
                        "vlm_transport": (
                            vlm_client.transport_stats() if vlm_client is not None else None
                        ),
                        **progress_summary,
                    },
                    f,
                )
    finally:
        if args.wandb and run is not None:
            print("Exiting the evaluation loop")
            print("Unsetting the currently_evaluating flag")
            run.config["currently_evaluating"] = False
            run.update()
