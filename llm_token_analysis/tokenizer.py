from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal

import tiktoken
from transformers import AutoTokenizer

type TokenizerBackend = Literal["tiktoken", "huggingface"]


def create_tokenizer(tokenizer_id: str, backend: TokenizerBackend) -> Tokenizer:
    match backend:
        case "tiktoken":
            return TiktokenTokenizer(tokenizer_id)
        case "huggingface":
            return HuggingFaceTokenizer(tokenizer_id)
        case _:
            raise ValueError(f"Invalid backend: {backend}")


class Tokenizer(ABC):
    @abstractmethod
    def get_vocabulary(self) -> list[str]: ...

    @abstractmethod
    def count_tokens(self, text: str) -> int: ...


class TiktokenTokenizer(Tokenizer):
    def __init__(self, tokenizer_id: str) -> None:
        self.encoding = tiktoken.get_encoding(tokenizer_id)

    def get_vocabulary(self) -> list[str]:
        tokens = []

        for token_id in range(self.encoding.n_vocab):
            try:
                token_bytes = self.encoding.decode_single_token_bytes(token_id)
            except KeyError:
                continue

            # UTF-8としてデコードできない部分は�で置き換える
            # HuggingFaceでは勝手に置き換えられるので、挙動を合わせている
            tokens.append(token_bytes.decode("utf-8", errors="replace"))

        return tokens

    def count_tokens(self, text: str) -> int:
        return len(self.encoding.encode(text))


class HuggingFaceTokenizer(Tokenizer):
    def __init__(self, tokenizer_id: str) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_id, trust_remote_code=True
        )

    def get_vocabulary(self) -> list[str]:
        return [
            self.tokenizer.decode(
                [token_id],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            for token_id in range(len(self.tokenizer))
        ]

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])
