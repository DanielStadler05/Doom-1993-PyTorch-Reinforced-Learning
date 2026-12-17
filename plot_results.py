"""Create publication-style figures from training logs and evaluation results.

Examples
--------
    python plot_results.py learning \
        --conditions "Shaped reward=dtc_shaped_s1,dtc_shaped_s2,dtc_shaped_s3" \
                     "Native reward=dtc_native_s1,dtc_native_s2,dtc_native_s3" \
        --out results/plots/learning_curves.png

    python plot_results.py eval \
        --entries "PPO shaped=results/eval/dtc_shaped.json" \
                  "PPO native=results/eval/dtc_native.json" \
                  "Random policy=results/eval/random.json" \
        --out results/plots/eval_comparison.png

Palette and mark choices follow the project's data-visualisation guidelines:
fixed categorical hue order, one y-axis per panel, solid hairline grid,
recessive axes, values labelled at bar tips, a legend for multiple series.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# --------------------------------------------------------------------------- #
# Design tokens (light surface; validated categorical palette)
# --------------------------------------------------------------------------- #
SURFACE = "#ffffff"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SERIES_COLORS = [
    "#257de0",  # blue
    "#f47230",  # orange
    "#00b894",  # aqua
    "#f2a600",  # yellow
    "#ee7fac",  # magenta
    "#008a17",  # green
    "#6a4ce2",  # violet
    "#ec4647",  # red
]

METRIC_PANELS: list[tuple[str, str, str, float, str | None]] = [
    ("reward", "Episode reward", "Training return (each condition's own reward)", 1.0, None),
    ("kills", "Kills per episode", "Enemies eliminated per episode", 1.0, None),
    ("accuracy", "Hit accuracy", "Share of fired rounds that hit an enemy", 100.0, "%"),
    ("steps", "Episode length", "Agent decisions before the episode ends", 1.0, "steps"),
]


def _style_axes(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(axis="both", colors=TEXT_SECONDARY, labelsize=9, length=0, pad=6)
    ax.grid(axis="y", color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)


def _rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return values
    window = max(1, int(window))
    csum = np.cumsum(np.insert(values, 0, 0.0))
    idx = np.arange(values.size)
    start = np.maximum(0, idx - window + 1)
    return (csum[1:] - csum[start]) / (idx - start + 1)


def _parse_runs(spec: str, runs_dir: Path) -> tuple[str, list[Path]]:
    if "=" not in spec:
        raise SystemExit(f"Condition must look like 'Label=run1,run2': got {spec!r}")
    label, names = spec.split("=", 1)
    paths = []
    for name in names.split(","):
        name = name.strip()
        if not name:
            continue
        run_dir = Path(name) if Path(name).is_dir() else runs_dir / name
        if not (run_dir / "episodes.csv").is_file():
            raise SystemExit(f"Missing episodes.csv for run {name!r} (looked in {run_dir})")
        paths.append(run_dir)
    if not paths:
        raise SystemExit(f"No runs listed for condition {label!r}")
    return label.strip(), paths


def _load_episodes(run_dirs: Sequence[Path]) -> list[dict[str, np.ndarray]]:
    import pandas as pd

    runs = []
    for run_dir in run_dirs:
        df = pd.read_csv(run_dir / "episodes.csv")
        runs.append(
            {
                "timesteps": df["timesteps"].to_numpy(dtype=np.float64),
                "reward": df["reward"].to_numpy(dtype=np.float64),
                "kills": df["kills"].to_numpy(dtype=np.float64),
                "accuracy": df["accuracy"].to_numpy(dtype=np.float64),
                "steps": df["steps"].to_numpy(dtype=np.float64),
                "length": df["episode"].to_numpy(dtype=np.float64),
            }
        )
    return runs


def plot_learning_curves(
    conditions: Sequence[tuple[str, list[Path]]],
    out_path: Path,
    window: int = 50,
    title: str = "PPO on ViZDoom: learning curves",
    grid_points: int = 80,
) -> Path:
    """2x2 small multiples: reward, kills, accuracy and episode length vs environment steps."""
    loaded = [(label, _load_episodes(run_dirs)) for label, run_dirs in conditions]
    for idx, (label, _) in enumerate(loaded):
        if idx >= len(SERIES_COLORS):
            raise SystemExit("Too many conditions for the categorical palette (max 8).")

    # Common x-range: only where every run has data.
    max_steps = min(float(r["timesteps"].max()) for _, runs in loaded for r in runs)
    min_steps = 0.0
    grid = np.linspace(min_steps, max_steps, grid_points)

    n_cols = 2
    n_rows = int(np.ceil(len(METRIC_PANELS) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(10.5, 3.4 * n_rows + 1.1), dpi=160)
    fig.patch.set_facecolor(SURFACE)
    axes = np.atleast_1d(axes).ravel()

    any_band = any(len(runs) > 1 for _, runs in loaded)
    for ax, (key, panel_title, panel_sub, scale, unit) in zip(axes, METRIC_PANELS):
        _style_axes(ax)
        for c_idx, (label, runs) in enumerate(loaded):
            color = SERIES_COLORS[c_idx]
            curves = []
            for run in runs:
                t = run["timesteps"]
                mask = t > 0
                y_smooth = _rolling_mean(run[key] * scale, window)
                curves.append(np.interp(grid, t[mask], y_smooth[mask]))
            curves = np.asarray(curves)
            mean = curves.mean(axis=0)
            ax.plot(grid / 1000.0, mean, color=color, linewidth=1.9, solid_capstyle="round", label=label, zorder=3)
            if len(runs) > 1:
                std = curves.std(axis=0)
                ax.fill_between(grid / 1000.0, mean - std, mean + std, color=color, alpha=0.13, linewidth=0, zorder=2)

        ax.set_title(panel_title, loc="left", fontsize=11.5, fontweight="semibold", color=TEXT_PRIMARY, pad=14)
        ax.text(0.0, 1.02, panel_sub, transform=ax.transAxes, fontsize=8.8, color=TEXT_SECONDARY, va="bottom")
        ax.set_xlabel("Training environment steps (thousands)", fontsize=9, color=TEXT_SECONDARY, labelpad=6)
        ax.set_xlim(min_steps / 1000.0, max_steps / 1000.0)
        if key == "reward":
            ax.axhline(0.0, color=AXIS, linewidth=0.8, zorder=1)
        if unit == "%":
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))

    for ax in axes[len(METRIC_PANELS):]:
        ax.set_visible(False)

    fig.suptitle(title, x=0.055, y=0.985, ha="left", fontsize=15, fontweight="bold", color=TEXT_PRIMARY)
    subtitle = "Rolling mean of finished episodes" + (" (line: mean across seeds, band: ±1 std)" if any_band else "")
    fig.text(0.055, 0.947, subtitle, ha="left", fontsize=9.5, color=TEXT_SECONDARY)

    handles = [
        Line2D([0], [0], color=SERIES_COLORS[i], lw=2.4, label=label)
        for i, (label, _) in enumerate(loaded)
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.048, 0.925),
        ncol=min(len(handles), 4),
        frameon=False,
        fontsize=9.5,
        labelcolor=TEXT_PRIMARY,
        handlelength=1.8,
        columnspacing=1.6,
    )
    fig.subplots_adjust(left=0.075, right=0.975, top=0.83, bottom=0.085, wspace=0.2, hspace=0.52)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print(f"[plot] Wrote {out_path.resolve()}")
    return out_path


EVAL_PANELS: list[tuple[str, str, str, float, str | None]] = [
    ("kills", "Kills per episode", "Mean enemies eliminated", 1.0, None),
    ("accuracy", "Hit accuracy", "Share of fired rounds that hit", 100.0, "%"),
    ("steps", "Episode length", "Mean decisions before episode end", 1.0, "steps"),
    ("native_reward", "Native ViZDoom reward", "Unmodified environment return", 1.0, None),
]


EVAL_METRICS = ("kills", "accuracy", "steps", "native_reward")


def _combined_summary(paths: Sequence[Path]) -> dict[str, Any]:
    """Merge one or more evaluation JSON files (e.g. several seeds) into one summary."""
    episodes: list[dict[str, Any]] = []
    run_summaries: list[dict[str, Any]] = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        run_summaries.append(payload["summary"])
        episodes.extend(payload.get("episodes", []))
    summary: dict[str, Any] = {"episodes": sum(int(s["episodes"]) for s in run_summaries)}
    if episodes:
        for metric in EVAL_METRICS:
            values = np.asarray([float(ep.get(metric, 0.0)) for ep in episodes], dtype=np.float64)
            summary[metric] = {"mean": float(values.mean()), "std": float(values.std())}
    else:  # fall back to episode-weighted means of the per-run summaries
        total = max(1, summary["episodes"])
        for metric in EVAL_METRICS:
            weighted = sum(float(s[metric]["mean"]) * int(s["episodes"]) for s in run_summaries) / total
            summary[metric] = {"mean": weighted, "std": 0.0}
    summary["n_runs"] = len(paths)
    return summary


def plot_eval_bars(
    entries: Sequence[tuple[str, Sequence[Path]]],
    out_path: Path,
    title: str = "Final evaluation: PPO agents vs baselines",
    subtitle: str | None = None,
) -> Path:
    """Horizontal bar panels comparing final evaluation summaries.

    Each entry is ``(label, [eval.json, ...])``; several JSON files (one per
    training seed) are merged into one pooled evaluation.
    """
    summaries: list[tuple[str, dict[str, Any]]] = [
        (label, _combined_summary(paths)) for label, paths in entries
    ]
    n_entries = len(summaries)
    if n_entries > len(SERIES_COLORS):
        raise SystemExit("Too many entries for the categorical palette (max 8).")

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), dpi=160)
    fig.patch.set_facecolor(SURFACE)
    axes = axes.ravel()
    if subtitle is None:
        n_eps = {int(s["episodes"]) for _, s in summaries}
        subtitle = f"Deterministic evaluation, {max(n_eps)} episodes per policy, mean values"

    y_positions = np.arange(n_entries)[::-1]  # first entry on top
    for ax, (metric, panel_title, panel_sub, scale, unit) in zip(axes, EVAL_PANELS):
        _style_axes(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8, linestyle="-")
        values = [float(s[metric]["mean"]) * scale for _, s in summaries]
        colors = [SERIES_COLORS[i] for i in range(n_entries)]
        bars = ax.barh(
            y_positions,
            values,
            height=0.5,
            color=colors,
            edgecolor="none",
            zorder=3,
        )
        ax.set_yticks(y_positions)
        ax.set_yticklabels([label for label, _ in summaries], fontsize=9.5, color=TEXT_PRIMARY)
        ax.tick_params(axis="y", length=0, pad=8)
        ax.set_title(panel_title, loc="left", fontsize=11.5, fontweight="semibold", color=TEXT_PRIMARY, pad=14)
        ax.text(0.0, 1.02, panel_sub, transform=ax.transAxes, fontsize=8.8, color=TEXT_SECONDARY, va="bottom")

        vmax = max(values) if values else 1.0
        ax.set_xlim(0.0, vmax * 1.22 if vmax > 0 else 1.0)
        if unit == "%":
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
        for bar, value in zip(bars, values):
            if metric == "accuracy":
                text = f"{value:.0f}%"
            elif metric in ("kills", "native_reward"):
                text = f"{value:.1f}"
            else:
                text = f"{value:.0f}"
            ax.text(
                bar.get_width() + vmax * 0.025,
                bar.get_y() + bar.get_height() / 2.0,
                text,
                va="center",
                ha="left",
                fontsize=9.5,
                color=TEXT_PRIMARY,
                fontweight="semibold",
            )

    fig.suptitle(title, x=0.045, y=0.985, ha="left", fontsize=15, fontweight="bold", color=TEXT_PRIMARY)
    fig.text(0.045, 0.925, subtitle, ha="left", fontsize=9.5, color=TEXT_SECONDARY)
    fig.subplots_adjust(left=0.14, right=0.975, top=0.84, bottom=0.075, wspace=0.28, hspace=0.55)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print(f"[plot] Wrote {out_path.resolve()}")
    return out_path


def _parse_entries(specs: Sequence[str]) -> list[tuple[str, list[Path]]]:
    entries: list[tuple[str, list[Path]]] = []
    for spec in specs:
        if "=" not in spec:
            raise SystemExit(f"Entry must look like 'Label=path.json[,path2.json]': got {spec!r}")
        label, paths = spec.split("=", 1)
        path_list = [Path(p.strip()) for p in paths.split(",") if p.strip()]
        if not path_list:
            raise SystemExit(f"No evaluation JSON given for entry {label!r}")
        for path_obj in path_list:
            if not path_obj.is_file():
                raise SystemExit(f"Evaluation JSON not found: {path_obj}")
        entries.append((label.strip(), path_list))
    return entries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot ViZDoom PPO training and evaluation results.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_learn = sub.add_parser("learning", help="Learning curves from episodes.csv files")
    p_learn.add_argument("--conditions", nargs="+", required=True, help="'Label=run1,run2,...' specifications")
    p_learn.add_argument("--runs-dir", default="results/runs")
    p_learn.add_argument("--out", required=True)
    p_learn.add_argument("--window", type=int, default=50, help="Rolling-mean window in episodes")
    p_learn.add_argument("--title", default="PPO on ViZDoom: learning curves")

    p_eval = sub.add_parser("eval", help="Bar comparison from evaluation JSON files")
    p_eval.add_argument("--entries", nargs="+", required=True, help="'Label=path/to/eval.json' specifications")
    p_eval.add_argument("--out", required=True)
    p_eval.add_argument("--title", default="Final evaluation: PPO agents vs baselines")
    p_eval.add_argument("--subtitle", default=None)

    args = parser.parse_args(argv)
    if args.command == "learning":
        conditions = [_parse_runs(spec, Path(args.runs_dir)) for spec in args.conditions]
        plot_learning_curves(conditions, Path(args.out), window=args.window, title=args.title)
    elif args.command == "eval":
        entries = _parse_entries(args.entries)
        plot_eval_bars(entries, Path(args.out), title=args.title, subtitle=args.subtitle)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
