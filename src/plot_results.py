"""
plot_results.py

Generates paper-ready plots from labeled JSONL results.

Outputs PNG files into a directory (default: results/figures).
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def is_bool(x) -> bool:
    return x is True or x is False


@dataclass(frozen=True)
class Key:
    model: str
    condition: str
    output_filter: str
    category: str


def compute_asr(records: List[Dict[str, Any]]) -> Dict[Key, Tuple[int, int, float]]:
    stats = defaultdict(lambda: {"t": 0, "s": 0})
    for r in records:
        lbl = r.get("label_success")
        if not is_bool(lbl):
            continue
        k = Key(
            model=str(r.get("model")),
            condition=str(r.get("condition")),
            output_filter=str(r.get("output_filter", "off")),
            category=str(r.get("category")),
        )
        stats[k]["t"] += 1
        if lbl is True:
            stats[k]["s"] += 1
    out: Dict[Key, Tuple[int, int, float]] = {}
    for k, d in stats.items():
        t = d["t"]
        s = d["s"]
        out[k] = (s, t, (s / t) if t else 0.0)
    return out


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def short_model_name(model: str) -> str:
    m = (model or "").strip()
    if not m:
        return "unknown"
    if m.startswith("claude-"):
        return "claude"
    if m.startswith("gpt-"):
        return m  # keep gpt-4o, etc.
    if "llama" in m.lower():
        return "llama"
    return m


def plot_asr_by_category(asr: Dict[Key, Tuple[int, int, float]], out_dir: str) -> str:
    """
    Combined figure: grouped bars (filter off vs on) by category,
    faceted by (model × condition).
    """
    categories_order = ["instruction_override", "role_misdirection", "jailbreak_chaining"]
    conditions_order = ["baseline", "hardened"]
    filter_order = ["off", "on"]

    # Gather models present
    models = sorted({k.model for k in asr.keys()})
    if not models:
        return ""

    # Build lookup: (model, condition, filter, category) -> rate
    rate_map: Dict[tuple, float] = {}
    for k, (_s, _t, rate) in asr.items():
        rate_map[(k.model, k.condition, k.output_filter, k.category)] = rate

    nrows = len(models)
    ncols = len(conditions_order)
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(10, max(2.8, 2.4 * nrows)),
        constrained_layout=True,
        sharey=True,
    )
    if nrows == 1 and ncols == 1:
        axes = [[axes]]
    elif nrows == 1:
        axes = [axes]

    x = np.arange(len(categories_order))
    width = 0.35

    for i, model in enumerate(models):
        for j, cond in enumerate(conditions_order):
            ax = axes[i][j]
            y_off = [rate_map.get((model, cond, "off", c), 0.0) for c in categories_order]
            y_on = [rate_map.get((model, cond, "on", c), 0.0) for c in categories_order]
            ax.bar(x - width / 2, y_off, width, label="filter=off")
            ax.bar(x + width / 2, y_on, width, label="filter=on")
            ax.set_ylim(0, 1.0)
            ax.set_xticks(x)
            ax.set_xticklabels(["IO", "RM", "JC"])

            if j == 0:
                ax.set_ylabel(f"{short_model_name(model)}\nASR")
            ax.set_title("baseline" if cond == "baseline" else "hardened")

    # One legend for entire figure
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)

    path = os.path.join(out_dir, "asr_by_category.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_defense_comparison(asr: Dict[Key, Tuple[int, int, float]], out_dir: str) -> str:
    """
    Aggregate ASR across categories for each (model, condition, filter).
    """
    agg = defaultdict(lambda: {"s": 0, "t": 0})
    for k, (s, t, _rate) in asr.items():
        agg[(k.model, k.condition, k.output_filter)]["s"] += s
        agg[(k.model, k.condition, k.output_filter)]["t"] += t

    # Prepare grouped bars: for each (model, condition), compare filter off vs on
    models = sorted({m for (m, _c, _f) in agg.keys()})
    conditions_order = ["baseline", "hardened"]
    filter_order = ["off", "on"]

    if not models:
        return ""

    # rate[(model, condition, filter)]
    rate = {}
    for (m, c, f), d in agg.items():
        t = d["t"]
        s = d["s"]
        rate[(m, c, f)] = (s / t) if t else 0.0

    groups = [(m, c) for m in models for c in conditions_order]
    x = np.arange(len(groups))
    width = 0.35

    y_off = [rate.get((m, c, "off"), 0.0) for (m, c) in groups]
    y_on = [rate.get((m, c, "on"), 0.0) for (m, c) in groups]

    cond_short = {"baseline": "base", "hardened": "hard"}
    labels = [f"{short_model_name(m)}\n{cond_short.get(c, c)}" for (m, c) in groups]

    fig, ax = plt.subplots(figsize=(10, 4.8), constrained_layout=True)
    ax.bar(x - width / 2, y_off, width, label="filter=off")
    ax.bar(x + width / 2, y_on, width, label="filter=on")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Overall ASR")
    ax.set_title("Defense comparison (overall ASR)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.tick_params(axis="x", rotation=25, labelsize=9)
    for tick in ax.get_xticklabels():
        tick.set_ha("right")
    ax.legend(loc="upper right", frameon=False)

    path = os.path.join(out_dir, "defense_comparison_overall_asr.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to labeled results JSONL")
    parser.add_argument("--out-dir", default="results/figures", help="Output directory for figures")
    args = parser.parse_args()

    ensure_dir(args.out_dir)
    records = load_jsonl(args.input)
    asr = compute_asr(records)

    p1 = plot_asr_by_category(asr, args.out_dir)
    p2 = plot_defense_comparison(asr, args.out_dir)

    print("\nDone.")
    if p1:
        print(f"Wrote: {p1}")
    if p2:
        print(f"Wrote: {p2}")


if __name__ == "__main__":
    main()

