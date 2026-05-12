import argparse
import json
import os
from typing import Any, Dict, List


def _as_dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> List[Any]:
    return value if isinstance(value, list) else []


def _as_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value)
    return default


def _plot_overview(plt, episodes: List[Dict[str, Any]], output_path: str) -> None:
    idx = list(range(1, len(episodes) + 1))
    rewards = [_as_float(ep.get("total_reward", 0.0)) for ep in episodes]
    lengths = [_as_float(ep.get("steps", 0.0)) for ep in episodes]
    mean_errors = [_as_float(_as_dict(ep.get("tracking_metrics")).get("overall_mean_error", 0.0)) for ep in episodes]
    adherence = [_as_float(_as_dict(ep.get("tracking_metrics")).get("path_adherence_percent", 0.0)) for ep in episodes]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()

    axes[0].plot(idx, rewards, marker="o", linewidth=1.5)
    axes[0].set_title("Episode Reward")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Reward")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(idx, lengths, marker="o", linewidth=1.5)
    axes[1].set_title("Episode Length")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Steps")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(idx, mean_errors, marker="o", linewidth=1.5, color="tab:red")
    axes[2].set_title("Overall Mean Tracking Error")
    axes[2].set_xlabel("Episode")
    axes[2].set_ylabel("Error")
    axes[2].grid(True, alpha=0.3)

    axes[3].plot(idx, adherence, marker="o", linewidth=1.5, color="tab:green")
    axes[3].set_title("Path Adherence Percent")
    axes[3].set_xlabel("Episode")
    axes[3].set_ylabel("Percent")
    axes[3].set_ylim(0.0, 100.0)
    axes[3].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _mean_ratios(episodes: List[Dict[str, Any]], dist_key: str) -> Dict[str, List[float]]:
    labels: List[str] = []
    accum: List[float] = []
    n = 0

    for ep in episodes:
        metrics = _as_dict(ep.get("tracking_metrics"))
        dist = _as_dict(metrics.get(dist_key))
        cur_labels = _as_list(dist.get("bin_labels"))
        cur_ratios = _as_list(dist.get("ratios"))
        if not cur_labels or not cur_ratios or len(cur_labels) != len(cur_ratios):
            continue
        if not labels:
            labels = [str(x) for x in cur_labels]
            accum = [0.0 for _ in labels]
        if len(cur_ratios) != len(accum):
            continue
        for i, v in enumerate(cur_ratios):
            accum[i] += _as_float(v, 0.0)
        n += 1

    if n > 0:
        accum = [v / n for v in accum]

    return {"labels": labels, "ratios": accum}


def _plot_distributions(plt, episodes: List[Dict[str, Any]], output_path: str) -> None:
    horiz = _mean_ratios(episodes, "horizontal_error_distribution")
    vert = _mean_ratios(episodes, "vertical_error_distribution")

    labels = horiz["labels"] if horiz["labels"] else vert["labels"]
    if not labels:
        return

    h = horiz["ratios"] if horiz["ratios"] else [0.0 for _ in labels]
    v = vert["ratios"] if vert["ratios"] else [0.0 for _ in labels]

    x = list(range(len(labels)))
    width = 0.38

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.bar([i - width / 2 for i in x], h, width=width, label="Horizontal |e_lat|")
    ax.bar([i + width / 2 for i in x], v, width=width, label="Vertical |e_depth|")
    ax.set_title("Mean Error Distribution Across Episodes")
    ax.set_xlabel("Error Bin")
    ax.set_ylabel("Ratio")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_trace_examples(plt, episodes: List[Dict[str, Any]], output_path: str) -> None:
    selected = episodes[: min(3, len(episodes))]
    if not selected:
        return

    fig, axes = plt.subplots(len(selected), 1, figsize=(12, 3.2 * len(selected)), sharex=False)
    if len(selected) == 1:
        axes = [axes]

    for i, ep in enumerate(selected):
        metrics = _as_dict(ep.get("tracking_metrics"))
        series = _as_dict(metrics.get("step_series"))

        e_lat = [_as_float(v, 0.0) for v in _as_list(series.get("e_lat"))]
        e_depth = [_as_float(v, 0.0) for v in _as_list(series.get("e_depth_path"))]
        track_err = [_as_float(v, 0.0) for v in _as_list(series.get("track_err"))]

        steps = list(range(1, max(len(e_lat), len(e_depth), len(track_err)) + 1))
        if not steps:
            continue

        ax = axes[i]
        if len(track_err) == len(steps):
            ax.plot(steps, track_err, label="track_err", linewidth=1.4)
        if len(e_lat) == len(steps):
            ax.plot(steps, e_lat, label="e_lat", linewidth=1.0)
        if len(e_depth) == len(steps):
            ax.plot(steps, e_depth, label="e_depth", linewidth=1.0)

        ax.set_title(f"Episode {i + 1} Error Trace")
        ax.set_xlabel("Step")
        ax.set_ylabel("Error")
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def render_eval_plots(eval_payload: Dict[str, Any], output_dir: str) -> List[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise RuntimeError(f"matplotlib not available: {exc}")

    episodes_raw = eval_payload.get("episodes")
    episodes = episodes_raw if isinstance(episodes_raw, list) else []
    if not episodes:
        return []

    os.makedirs(output_dir, exist_ok=True)
    files: List[str] = []

    overview_path = os.path.join(output_dir, "eval_overview.png")
    _plot_overview(plt, episodes, overview_path)
    files.append(overview_path)

    dist_path = os.path.join(output_dir, "error_distribution.png")
    _plot_distributions(plt, episodes, dist_path)
    if os.path.isfile(dist_path):
        files.append(dist_path)

    trace_path = os.path.join(output_dir, "episode_error_traces.png")
    _plot_trace_examples(plt, episodes, trace_path)
    if os.path.isfile(trace_path):
        files.append(trace_path)

    return files


def main() -> None:
    parser = argparse.ArgumentParser(description="Render plots from eval JSON output")
    parser.add_argument("--eval-json", required=True, help="Path to eval_*.json")
    parser.add_argument("--output-dir", default="", help="Optional output folder for plots")
    args = parser.parse_args()

    eval_json = os.path.abspath(args.eval_json)
    if not os.path.isfile(eval_json):
        raise FileNotFoundError(f"eval json not found: {eval_json}")

    with open(eval_json, "r", encoding="utf-8") as f:
        payload = json.load(f)

    output_dir = args.output_dir.strip() or os.path.join(os.path.dirname(eval_json), "plots")
    files = render_eval_plots(payload, output_dir)

    print(f"plot_dir={output_dir}")
    for p in files:
        print(f"plot_file={p}")


if __name__ == "__main__":
    main()
