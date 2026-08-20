from __future__ import annotations

import collections
import pathlib
import pickle
from collections.abc import Mapping
from typing import TYPE_CHECKING

import glasbey
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

if TYPE_CHECKING:
    from ..config import ModelConfig


def plot_script_distribution(
    model_configs: Mapping[str, ModelConfig],
    glotscript_results_dir: str | pathlib.Path,
    title: str,
    output_path: str | pathlib.Path,
    as_percentage: bool = False,
) -> None:
    glotscript_results_dir = pathlib.Path(glotscript_results_dir)

    script_counts_by_model = _load_script_counts(
        model_configs, glotscript_results_dir, as_percentage
    )

    model_names = list(model_configs)
    scripts = sorted(
        {
            script
            for script_counts in script_counts_by_model.values()
            for script in script_counts
        },
        key=lambda script: sum(
            script_counts_by_model[model_name].get(script, 0)
            for model_name in model_names
        ),
        reverse=True,
    )
    threshold_by_model = {
        model: sum(script_counts.values()) * 0.01
        for model, script_counts in script_counts_by_model.items()
    }
    colors = glasbey.create_palette(
        palette_size=len(scripts), lightness_bounds=(60, 90), chroma_bounds=(30, 70)
    )

    fig, ax = plt.subplots(figsize=(10, 9))

    bottom = np.zeros(len(model_names))

    for script, color in zip(scripts, colors):
        counts = np.array(
            [
                script_counts_by_model[model_name].get(script, 0)
                for model_name in model_names
            ]
        )

        ax.bar(
            [
                f"({model_configs[model_name].country}) {model_name}"
                for model_name in model_names
            ],
            counts,
            bottom=bottom,
            color=color,
            label=script,
        )

        for i, (count, model_name) in enumerate(zip(counts, model_names)):
            if count >= threshold_by_model[model_name]:
                ax.text(
                    i,
                    bottom[i] + count / 2,
                    script,
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="black",
                )

        bottom += counts

    if as_percentage:
        ax.set_ylim(0, 1)
        ax.set_ylabel("Percentage")
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    else:
        ax.set_ylabel("Proportionally allocated token count")
    ax.set_xlabel("Model")
    ax.grid(
        axis="y",
        linestyle="--",
        linewidth=0.65,
        alpha=0.7,
    )
    ax.set_title(title)
    plt.xticks(rotation=45, ha="right")

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles[:30],
        labels[:30],
        title="Scripts",
        bbox_to_anchor=(1.01, 1),
        loc="upper left",
        fontsize=8,
    )

    plt.tight_layout()

    pathlib.Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _load_script_counts(
    model_configs: Mapping[str, ModelConfig],
    glotscript_results_dir: pathlib.Path,
    as_percentage: bool,
) -> dict[str, dict[str, float]]:
    script_counts_by_model = {}

    for model_name in model_configs:
        analysis_path = glotscript_results_dir / f"{model_name}.pkl"
        with analysis_path.open("rb") as f:
            analyses = pickle.load(f)

        script_counts = collections.defaultdict(float)
        for analysis in analyses:
            for script, ratio in analysis.script_ratios.items():
                script_counts[script] += ratio

        script_counts_by_model[model_name] = script_counts

    if as_percentage:
        script_counts_by_model = {
            model_name: {
                script: count / sum(script_counts.values())
                for script, count in script_counts.items()
            }
            for model_name, script_counts in script_counts_by_model.items()
        }

    return script_counts_by_model
