from __future__ import annotations

import argparse
import os
import pathlib
from typing import TYPE_CHECKING

import pandas as pd
import tqdm
from datasets import load_dataset

from llm_token_analysis.config import load_model_configs
from llm_token_analysis.tokenizer import Tokenizer, create_tokenizer

if TYPE_CHECKING:
    from llm_token_analysis.config import ModelConfig

FLORES_PLUS_CONFIG_BY_LANGUAGE = {
    "ar": "arb_Arab",
    "de": "deu_Latn",
    "en": "eng_Latn",
    "fr": "fra_Latn",
    "ja": "jpn_Jpan",
    "ko": "kor_Hang",
    "vi": "vie_Latn",
    "zh": "cmn_Hans",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        "-d",
        choices=["bibles", "flores_plus"],
        required=True,
    )
    parser.add_argument(
        "--bibles-dir",
        "-b",
        type=pathlib.Path,
        default=pathlib.Path(__file__).parent / "outputs" / "bibles",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=pathlib.Path,
        default=pathlib.Path(__file__).parent / "outputs" / "token_counts",
    )
    args = parser.parse_args()

    if args.dataset == "flores_plus" and not os.getenv("HF_TOKEN"):
        raise RuntimeError("HF_TOKEN must be set when using the FLORES+ dataset.")

    return args


def _count_tokens_for_bibles(
    bibles_dir: pathlib.Path, model_configs: dict[str, ModelConfig]
) -> dict[str, dict[str, int]]:
    bible_paths = sorted(bibles_dir.glob("*.txt"))
    total = len(model_configs) * len(bible_paths)

    token_counts_by_model = {}
    with tqdm.tqdm(total=total) as pbar:
        for model_name, model_config in model_configs.items():
            tokenizer = create_tokenizer(
                model_config.tokenizer.id, model_config.tokenizer.backend
            )

            token_counts = {}
            for bible_path in bible_paths:
                text = bible_path.read_text(encoding="utf-8")
                token_counts[bible_path.stem] = _count_tokens_in_chunks(tokenizer, text)

                pbar.update(1)

            token_counts_by_model[model_name] = token_counts

    return token_counts_by_model


def _count_tokens_for_flores_plus(
    model_configs: dict[str, ModelConfig],
) -> dict[str, dict[str, int]]:
    dataset_dicts_by_language = {
        language: load_dataset("openlanguagedata/flores_plus", config_name)
        for language, config_name in FLORES_PLUS_CONFIG_BY_LANGUAGE.items()
    }
    total = len(model_configs) * len(dataset_dicts_by_language)

    token_counts_by_model = {}
    with tqdm.tqdm(total=total) as pbar:
        for model_name, model_config in model_configs.items():
            tokenizer = create_tokenizer(
                model_config.tokenizer.id, model_config.tokenizer.backend
            )

            token_counts = {}
            for language, dataset_dict in dataset_dicts_by_language.items():
                count = 0
                for dataset in dataset_dict.values():
                    for text in dataset["text"]:
                        count += _count_tokens_in_chunks(tokenizer, text)

                token_counts[language] = count
                pbar.update(1)

            token_counts_by_model[model_name] = token_counts

    return token_counts_by_model


def _count_tokens_in_chunks(
    tokenizer: Tokenizer, text: str, chunk_size_chars: int = 200000
) -> int:
    """
    Chunk boundaries can affect tokenization, so this may differ slightly from
    tokenizing the full text at once. We accept this trade-off to limit input size.
    """
    return sum(
        tokenizer.count_tokens(text[start : start + chunk_size_chars])
        for start in range(0, len(text), chunk_size_chars)
    )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model_configs = load_model_configs()

    if args.dataset == "bibles":
        token_counts_by_model = _count_tokens_for_bibles(args.bibles_dir, model_configs)
    else:
        token_counts_by_model = _count_tokens_for_flores_plus(model_configs)

    pd.DataFrame(token_counts_by_model).to_csv(
        args.output_dir / f"{args.dataset}.tsv", sep="\t", header=True, index=True
    )


if __name__ == "__main__":
    main()
