import pathlib

import matplotlib.pyplot as plt
import pandas as pd

LANGUAGE_NAMES = {
    "ar": "Arabic",
    "de": "German",
    "en": "English",
    "fr": "French",
    "ja": "Japanese",
    "ko": "Korean",
    "vi": "Vietnamese",
    "zh": "Chinese",
}


def plot_token_efficiency_scatter(
    counts_dir: str | pathlib.Path,
    title: str,
    output_path: str | pathlib.Path,
) -> None:
    counts_dir = pathlib.Path(counts_dir)

    token_df = (
        pd.concat(
            [
                pd.read_csv(path, sep="\t", index_col=0, engine="python")
                for path in counts_dir.glob("token_counts_for_*.tsv")
            ]
        )
        .groupby(level=0)
        .sum()
    )
    char_series = (
        pd.concat(
            [
                pd.read_csv(path, sep="\t", header=None, index_col=0, engine="python")
                for path in counts_dir.glob("character_counts_for_*.tsv")
            ]
        )
        .groupby(level=0)
        .sum()
        .iloc[:, 0]
    )

    char_count_ratio_series = char_series / char_series["en"]
    chars_per_token_df = token_df.rdiv(char_series, axis=0)
    chars_per_token_ratio_df = chars_per_token_df.div(
        chars_per_token_df.loc["en"], axis=1
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    for i in chars_per_token_ratio_df.index:
        ax.scatter(
            [char_count_ratio_series[i]] * chars_per_token_ratio_df.shape[1],
            chars_per_token_ratio_df.loc[i].values,
            label=LANGUAGE_NAMES[i],
        )

    ax.axline((0, 0), slope=1, linestyle="--", color="gray", alpha=0.3, zorder=0)
    ax.grid(True, linestyle="--", alpha=0.3, zorder=0)

    ax.set_xlabel("Character count ratio (English = 1)")
    ax.set_ylabel("Characters per token ratio (English = 1)")
    ax.set_title(title)
    ax.legend(title="language")

    plt.tight_layout()

    pathlib.Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
