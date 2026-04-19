#!/usr/bin/env python3
import argparse
import glob
import json
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


CKPT_RE = re.compile(r"ppo_ckpt_(\d+)_steps\.zip$")


@dataclass
class EvalPoint:
    step: int
    mean_reward: float
    std_reward: float
    traj_steps: int
    traj_path_completed: bool
    traj_fail_reason: str
    traj_terminated: bool
    traj_truncated: bool


@dataclass
class Ckpt:
    step: int
    path: str


def load_eval_points(eval_dir: str) -> List[EvalPoint]:
    paths = sorted(glob.glob(os.path.join(eval_dir, "eval_*.json")))
    points: List[EvalPoint] = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        traj = data.get("trajectory_eval", {}) if isinstance(data.get("trajectory_eval", {}), dict) else {}
        points.append(
            EvalPoint(
                step=int(data.get("train_step", 0)),
                mean_reward=float(data.get("mean_reward", 0.0)),
                std_reward=float(data.get("std_reward", 0.0)),
                traj_steps=int(traj.get("steps", 0)),
                traj_path_completed=bool(traj.get("path_completed", False)),
                traj_fail_reason=str(traj.get("fail_reason", "")),
                traj_terminated=bool(traj.get("terminated", False)),
                traj_truncated=bool(traj.get("truncated", False)),
            )
        )
    points.sort(key=lambda p: p.step)
    return points


def load_ckpts(models_dir: str) -> Tuple[List[Ckpt], Optional[str]]:
    paths = sorted(glob.glob(os.path.join(models_dir, "*.zip")))
    ckpts: List[Ckpt] = []
    best_model_path: Optional[str] = None

    for path in paths:
        name = os.path.basename(path)
        if name == "best_model.zip":
            best_model_path = path
            continue
        m = CKPT_RE.match(name)
        if not m:
            continue
        ckpts.append(Ckpt(step=int(m.group(1)), path=path))

    ckpts.sort(key=lambda c: c.step)
    return ckpts, best_model_path


def nearest_ckpt(ckpts: List[Ckpt], target_step: int, side: str = "any") -> Optional[Ckpt]:
    if not ckpts:
        return None

    if side == "left":
        left = [c for c in ckpts if c.step <= target_step]
        return left[-1] if left else None
    if side == "right":
        right = [c for c in ckpts if c.step >= target_step]
        return right[0] if right else None

    return min(ckpts, key=lambda c: abs(c.step - target_step))


def detect_segments(points: List[EvalPoint]) -> Dict[str, Optional[EvalPoint]]:
    if not points:
        return {"best": None, "last": None, "worst": None}
    best = max(points, key=lambda p: p.mean_reward)
    worst = min(points, key=lambda p: p.mean_reward)
    last = points[-1]
    return {"best": best, "last": last, "worst": worst}


def fail_reason_stats(points: List[EvalPoint]) -> Dict[str, int]:
    stats: Dict[str, int] = {}
    for p in points:
        k = p.traj_fail_reason.strip() or "none"
        stats[k] = stats.get(k, 0) + 1
    return stats


def choose_models(points: List[EvalPoint], ckpts: List[Ckpt], best_model_path: Optional[str]) -> List[Tuple[str, str]]:
    picks: List[Tuple[str, str]] = []

    seg = detect_segments(points)
    best = seg["best"]
    last = seg["last"]

    if best_model_path:
        picks.append(("best_model", best_model_path))

    if best is not None:
        left = nearest_ckpt(ckpts, best.step, side="left")
        right = nearest_ckpt(ckpts, best.step, side="right")
        if left:
            picks.append((f"best_left_ckpt_{left.step}", left.path))
        if right and (not left or right.path != left.path):
            picks.append((f"best_right_ckpt_{right.step}", right.path))

    if last is not None:
        latest = nearest_ckpt(ckpts, last.step, side="left")
        if latest:
            picks.append((f"latest_ckpt_{latest.step}", latest.path))

    if ckpts:
        early = ckpts[min(len(ckpts) - 1, 1)]
        picks.append((f"early_ckpt_{early.step}", early.path))

    # de-duplicate by path while preserving order
    out: List[Tuple[str, str]] = []
    seen = set()
    for tag, path in picks:
        if path in seen:
            continue
        seen.add(path)
        out.append((tag, path))
    return out


def print_summary(run_name: str, points: List[EvalPoint], picks: List[Tuple[str, str]], config_path: str, ws_root: str) -> None:
    print(f"run_name: {run_name}")
    print(f"eval_points: {len(points)}")
    if not points:
        return

    seg = detect_segments(points)
    best = seg["best"]
    last = seg["last"]
    worst = seg["worst"]

    assert best is not None and last is not None and worst is not None
    print(
        "best_eval: "
        f"step={best.step} mean={best.mean_reward:.3f} std={best.std_reward:.3f} "
        f"traj_steps={best.traj_steps} completed={best.traj_path_completed} fail={best.traj_fail_reason or 'none'}"
    )
    print(
        "last_eval: "
        f"step={last.step} mean={last.mean_reward:.3f} std={last.std_reward:.3f} "
        f"traj_steps={last.traj_steps} completed={last.traj_path_completed} fail={last.traj_fail_reason or 'none'}"
    )
    print(
        "worst_eval: "
        f"step={worst.step} mean={worst.mean_reward:.3f} std={worst.std_reward:.3f} "
        f"traj_steps={worst.traj_steps} completed={worst.traj_path_completed} fail={worst.traj_fail_reason or 'none'}"
    )
    print(f"delta_last_vs_best: {last.mean_reward - best.mean_reward:+.3f}")

    stats = fail_reason_stats(points)
    print("fail_reason_counts:")
    for k in sorted(stats.keys()):
        print(f"  - {k}: {stats[k]}")

    print("\nrecommended_models:")
    for tag, path in picks:
        print(f"  - {tag}: {path}")

    print("\nrecommended_eval_commands:")
    for tag, path in picks:
        safe_run = f"eval_{run_name}_{tag}"
        cmd = (
            f"{ws_root}/scripts/eval_model.sh {path} "
            f"--config {config_path} --run-name {safe_run} --n-eval-episodes 7"
        )
        print(f"  - {cmd}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize one PPO run and recommend model checkpoints for evaluation")
    parser.add_argument("--run-name", required=True, help="Run folder name, e.g. ppo_20260408_223124")
    parser.add_argument("--ws-root", default="/home/ln/code/auv_ws")
    parser.add_argument("--config", default="/home/ln/code/auv_ws/src/rt_bridge/config/hierarchical_ppo.yaml")
    args = parser.parse_args()

    eval_dir = os.path.join(args.ws_root, "src/rl_training/eval", args.run_name)
    models_dir = os.path.join(args.ws_root, "src/rl_training/models", args.run_name)

    if not os.path.isdir(eval_dir):
        raise SystemExit(f"eval directory not found: {eval_dir}")
    if not os.path.isdir(models_dir):
        raise SystemExit(f"models directory not found: {models_dir}")

    points = load_eval_points(eval_dir)
    ckpts, best_model_path = load_ckpts(models_dir)
    picks = choose_models(points, ckpts, best_model_path)
    print_summary(args.run_name, points, picks, args.config, args.ws_root)


if __name__ == "__main__":
    main()
