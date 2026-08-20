import argparse
import os
import pathlib
import pickle

import tqdm

from llm_token_analysis.config import load_model_configs
from llm_token_analysis.glotscript import analyze_vocabulary
from llm_token_analysis.tokenizer import create_tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        "-o",
        type=pathlib.Path,
        default=pathlib.Path(__file__).parent / "outputs" / "glotscript",
    )

    if not os.getenv("HF_TOKEN"):
        raise RuntimeError("HF_TOKEN must be set to access Hugging Face tokenizers.")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model_configs = load_model_configs()

    for model_name, model_config in tqdm.tqdm(model_configs.items()):
        tokenizer = create_tokenizer(
            model_config.tokenizer.id, model_config.tokenizer.backend
        )

        vocabulary = tokenizer.get_vocabulary()
        analyses = analyze_vocabulary(vocabulary)

        output_path = args.output_dir / f"{model_name}.pkl"
        with output_path.open("wb") as f:
            pickle.dump(analyses, f)


if __name__ == "__main__":
    main()
