from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from .tokenizer import TokenizerBackend

DEFAULT_MODELS_PATH = Path(__file__).parents[1] / "config" / "models.yaml"


@dataclass(frozen=True)
class ModelConfig:
    company: str
    country: str
    tokenizer: TokenizerConfig


@dataclass(frozen=True)
class TokenizerConfig:
    backend: TokenizerBackend
    id: str


def load_model_configs(
    path: str | Path = DEFAULT_MODELS_PATH,
) -> dict[str, ModelConfig]:
    model_configs = yaml.safe_load(Path(path).read_text(encoding="utf-8"))

    return {
        model_name: ModelConfig(
            company=model_config["company"],
            country=model_config["country"],
            tokenizer=TokenizerConfig(
                backend=model_config["tokenizer"]["backend"],
                id=model_config["tokenizer"]["id"],
            ),
        )
        for model_name, model_config in model_configs.items()
    }
