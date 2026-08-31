from __future__ import annotations

import argparse
import collections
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
        choices=["bible", "flores_plus"],
        required=True,
    )
    parser.add_argument(
        "--bible-dir",
        "-b",
        type=pathlib.Path,
        default=pathlib.Path(__file__).parent / "outputs" / "bibles",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=pathlib.Path,
        default=pathlib.Path(__file__).parent / "outputs" / "counts",
    )
    args = parser.parse_args()

    if args.dataset == "flores_plus" and not os.getenv("HF_TOKEN"):
        raise RuntimeError("HF_TOKEN must be set when using the FLORES+ dataset.")

    return args


def _load_bible_texts(bible_dir: pathlib.Path) -> dict[str, list[str]]:
    bible_paths = sorted(bible_dir.glob("*.txt"))

    texts_by_language = {}
    for bible_path in tqdm.tqdm(bible_paths, desc="Loading Bible texts"):
        texts_by_language[bible_path.stem] = [bible_path.read_text(encoding="utf-8")]

    return texts_by_language


def _load_flores_plus_texts() -> dict[str, list[str]]:
    dataset_dicts_by_language = {
        language: load_dataset("openlanguagedata/flores_plus", config_name)
        for language, config_name in FLORES_PLUS_CONFIG_BY_LANGUAGE.items()
    }

    texts_by_language = collections.defaultdict(list)
    for language, dataset_dict in tqdm.tqdm(
        dataset_dicts_by_language.items(), desc="Loading Flores+ texts"
    ):
        for dataset in dataset_dict.values():
            texts_by_language[language].extend(dataset["text"])

    return texts_by_language


def _count_characters(texts_by_language: dict[str, list[str]]) -> dict[str, int]:
    character_counts_by_language = {}
    for language, texts in tqdm.tqdm(
        texts_by_language.items(), desc="Counting characters"
    ):
        character_counts_by_language[language] = sum(len(text) for text in texts)

    return character_counts_by_language


def _count_utf8_bytes(texts_by_language: dict[str, list[str]]) -> dict[str, int]:
    utf8_counts_by_language = {}
    for language, texts in tqdm.tqdm(
        texts_by_language.items(), desc="Counting UTF-8 bytes"
    ):
        utf8_counts_by_language[language] = sum(
            len(text.encode("utf-8")) for text in texts
        )

    return utf8_counts_by_language


def _count_tokens(
    model_configs: dict[str, ModelConfig],
    texts_by_language: dict[str, list[str]],
) -> dict[str, dict[str, int]]:
    token_counts_by_model = {}
    for model_name, model_config in tqdm.tqdm(
        model_configs.items(), desc="Counting tokens"
    ):
        tokenizer = create_tokenizer(
            model_config.tokenizer.id, model_config.tokenizer.backend
        )

        token_counts_by_language = {}
        for language, texts in texts_by_language.items():
            token_counts_by_language[language] = sum(
                _count_tokens_in_chunks(tokenizer, text) for text in texts
            )

        token_counts_by_model[model_name] = token_counts_by_language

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

    if args.dataset == "bible":
        texts_by_language = _load_bible_texts(args.bible_dir)
    else:
        texts_by_language = _load_flores_plus_texts()

    character_counts_by_language = _count_characters(texts_by_language)
    pd.Series(character_counts_by_language).to_csv(
        args.output_dir / f"character_counts_for_{args.dataset}.tsv",
        sep="\t",
        header=False,
        index=True,
    )

    utf8_counts_by_language = _count_utf8_bytes(texts_by_language)
    pd.Series(utf8_counts_by_language).to_csv(
        args.output_dir / f"utf8_byte_counts_for_{args.dataset}.tsv",
        sep="\t",
        header=False,
        index=True,
    )

    token_counts_by_model = _count_tokens(model_configs, texts_by_language)
    pd.DataFrame(token_counts_by_model).to_csv(
        args.output_dir / f"token_counts_for_{args.dataset}.tsv",
        sep="\t",
        header=True,
        index=True,
    )


if __name__ == "__main__":
    main()
