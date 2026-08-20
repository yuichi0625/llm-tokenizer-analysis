from __future__ import annotations

import pathlib
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from PIL import Image

if TYPE_CHECKING:
    from ..config import ModelConfig

LOGO_SIZE = 128
LOGO_DIR = pathlib.Path(__file__).parents[2] / "assets" / "logos"


def plot_token_count_scatter(
    model_configs: dict[str, ModelConfig],
    df: pd.DataFrame,  # カラムがモデル、インデックスが言語の想定
    title: str,
    output_path: str | pathlib.Path,
) -> None:
    counts = df.to_numpy(dtype=float)

    logos = {}
    for model_name, model_config in model_configs.items():
        image = Image.open(LOGO_DIR / f"{model_config.company}.png").convert("RGBA")
        image = image.resize((LOGO_SIZE, LOGO_SIZE), Image.Resampling.LANCZOS)
        logos[model_name] = np.asarray(image, dtype=np.uint8)

    offsets = np.array([_compute_overlap_offsets(row, 0.02, 0.14) for row in counts])

    fig, ax = plt.subplots(figsize=(12, 7))
    fig.suptitle(title)

    _plot_token_count_points(
        ax=ax,
        counts=counts,
        model_names=df.columns.tolist(),
        languages=df.index.tolist(),
        offsets=offsets,
        logos=logos,
    )

    fig.subplots_adjust(left=0.075, right=0.835, bottom=0.11, top=0.95)

    legend_ax = fig.add_axes(
        (
            0.85,  # left
            0.11,  # bottom
            0.13,  # width
            0.82,  # height
        )
    )
    _plot_model_legend(ax=legend_ax, model_configs=model_configs, logos=logos)

    pathlib.Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _compute_overlap_offsets(
    values: np.ndarray,
    threshold_ratio: float = 0.02,
    max_offset: float = 0.14,
) -> np.ndarray:
    """近接する要素を分散させるためのオフセットを計算する"""
    offsets = np.empty(len(values), dtype=float)
    for group in _group_nearby_values(values, threshold_ratio):
        offsets[group] = _make_balanced_offsets(len(group), max_offset)

    return offsets


def _group_nearby_values(values: np.ndarray, threshold_ratio: float):
    """近接する値のインデックスをグループ化する"""
    order = values.argsort()
    sorted_values = values[order]
    diffs = np.diff(sorted_values)

    scales = (sorted_values[:-1] + sorted_values[1:]) / 2
    relative_diffs = diffs / scales

    split_points = np.where(relative_diffs > threshold_ratio)[0] + 1

    return np.split(order, split_points)


def _make_balanced_offsets(count: int, max_offset: float) -> np.ndarray:
    """左右対称なばらつきを生成する"""
    if count < 1:
        raise ValueError("count must be at least 1")
    if count == 1:
        return np.array([0.0])

    offsets = np.linspace(-max_offset, max_offset, count)

    return offsets[np.argsort(np.abs(offsets))]


def _plot_token_count_points(
    ax: Axes,
    counts: np.ndarray,
    model_names: list[str],
    languages: list[str],
    offsets: np.ndarray,
    logos: dict[str, np.ndarray],
) -> None:
    for i, (row_counts, row_offsets) in enumerate(zip(counts, offsets)):
        for model_name, count, offset in zip(model_names, row_counts, row_offsets):
            ab = AnnotationBbox(
                OffsetImage(logos[model_name], zoom=0.14),
                (i + offset, count),
                xycoords="data",
                frameon=False,
                box_alignment=(0.5, 0.5),
            )
            ax.add_artist(ab)

    y_min = counts.min()
    y_max = counts.max()
    y_margin = (y_max - y_min) * 0.06

    ax.set_ylim(y_min - y_margin, y_max + y_margin)
    ax.set_xlim(-0.45, len(languages) - 0.55)

    ax.set_xticks(np.arange(len(languages)))
    ax.set_xticklabels(languages)
    ax.set_xlabel("Language")
    ax.set_ylabel("Token count")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)


def _plot_model_legend(
    ax: Axes,
    model_configs: dict[str, ModelConfig],
    logos: dict[str, np.ndarray],
) -> None:
    ax.set_axis_off()

    ax.text(
        0,
        1,
        "Models",
        fontsize=9,
        fontweight="bold",
        ha="left",
        va="top",
        transform=ax.transAxes,
    )

    ys = np.linspace(0.93, 0.15, len(model_configs))

    for y, (model_name, model_config) in zip(ys, model_configs.items()):
        ab = AnnotationBbox(
            OffsetImage(logos[model_name], zoom=0.13),
            (0.12, y),
            xycoords="axes fraction",
            frameon=False,
            box_alignment=(0.5, 0.5),
        )
        ax.add_artist(ab)

        ax.text(
            0.26,
            y,
            f"{model_name}\n({model_config.company})",
            fontsize=7.5,
            ha="left",
            va="center",
            linespacing=1.05,
            transform=ax.transAxes,
        )
