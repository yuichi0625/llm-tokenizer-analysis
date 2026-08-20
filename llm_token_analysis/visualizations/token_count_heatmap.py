from __future__ import annotations

import pathlib
from typing import TYPE_CHECKING, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from ..config import ModelConfig


def plot_token_count_heatmap(
    model_configs: dict[str, ModelConfig],
    df: pd.DataFrame,  # カラムがモデル、インデックスが言語の想定
    title: str,
    output_path: str | pathlib.Path,
) -> None:
    counts = df.to_numpy(dtype=float)

    max_count = np.nanmax(counts)
    if max_count > 0:
        exponent = int(np.floor(np.log10(max_count) / 3) * 3)
    else:
        exponent = 0

    scale = 10**exponent
    scaled_counts = counts / scale

    fig, ax = plt.subplots(figsize=(15, 7))

    heatmap = ax.imshow(scaled_counts, aspect="auto", cmap="Blues")

    for i in range(df.shape[0]):
        for j in range(df.shape[1]):
            value = scaled_counts[i, j]
            if np.isnan(value):
                continue

            decimals = 2 if value < 10 else 1 if 10 <= value < 100 else 0
            text = f"{value:.{decimals}f}"
            color = "white" if cast(float, heatmap.norm(value)) > 0.65 else "black"

            ax.text(j, i, text, ha="center", va="center", fontsize=9, color=color)

    cbar = fig.colorbar(heatmap, ax=ax, pad=0.03)
    if exponent == 0:
        cbar.set_label("Token count")
    else:
        cbar.set_label(rf"Token count ($\times 10^{exponent}$)")

    ax.set_xticks(np.arange(df.shape[1]))
    ax.set_xticklabels(
        [
            f"({model_configs[model_name].country}) {model_name}"
            for model_name in df.columns
        ],
        rotation=45,
        ha="right",
    )
    ax.set_yticks(np.arange(df.shape[0]))
    ax.set_yticklabels(df.index)
    ax.set_xlabel("Model")
    ax.set_ylabel("Language")
    ax.set_title(title)

    fig.tight_layout()

    pathlib.Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
