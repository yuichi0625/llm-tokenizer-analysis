import argparse
import pathlib

import pandas as pd

from llm_token_analysis.config import load_model_configs
from llm_token_analysis.visualizations.script_distribution import (
    plot_script_distribution,
)
from llm_token_analysis.visualizations.token_count_heatmap import (
    plot_token_count_heatmap,
)
from llm_token_analysis.visualizations.token_count_scatter import (
    plot_token_count_scatter,
)
from llm_token_analysis.visualizations.token_efficiency_scatter import (
    plot_token_efficiency_scatter,
)

DATASET_DISPLAY_NAMES = {"bible": "Bible", "flores_plus": "Flores+"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--counts-dir",
        "-c",
        type=pathlib.Path,
        default=pathlib.Path(__file__).parent / "outputs" / "counts",
    )
    parser.add_argument(
        "--glotscript-results-dir",
        "-g",
        type=pathlib.Path,
        default=pathlib.Path(__file__).parent / "outputs" / "glotscript",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=pathlib.Path,
        default=pathlib.Path(__file__).parent / "outputs" / "visualizations",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model_configs = load_model_configs()

    plot_token_efficiency_scatter(
        args.counts_dir,
        "Character Count vs. Characters per Token",
        args.output_dir / "token_efficiency_scatter.png",
    )
    plot_script_distribution(
        model_configs,
        args.glotscript_results_dir,
        "Script Distribution by Token Count",
        args.output_dir / "script_distribution_token_count.png",
        as_percentage=False,
    )
    plot_script_distribution(
        model_configs,
        args.glotscript_results_dir,
        "Script Distribution by Percentage",
        args.output_dir / "script_distribution_percentage.png",
        as_percentage=True,
    )

    for token_counts_path in args.counts_dir.glob("token_counts_for_*.tsv"):
        file_stem = token_counts_path.stem.replace("token_counts_for_", "")
        display_name = DATASET_DISPLAY_NAMES[file_stem]

        df = pd.read_csv(token_counts_path, sep="\t", index_col=0, engine="python")

        plot_token_count_heatmap(
            model_configs,
            df,
            f"{display_name} Token Count",
            args.output_dir / f"{file_stem}_token_count_heatmap.png",
        )
        plot_token_count_scatter(
            model_configs,
            df,
            f"{display_name} Token Count",
            args.output_dir / f"{file_stem}_token_count_scatter.png",
        )


if __name__ == "__main__":
    main()
