import re
import string
from collections.abc import Iterable
from dataclasses import dataclass

from GlotScript import sp

EXCLUDED_TOKEN_PATTERN = re.compile(r"<.*>|\[.*\]")  # 特殊トークンやHTMLタグなど
REPLACEMENT_MAP = {
    ord(char): "" for char in string.whitespace + string.punctuation + string.digits
}


@dataclass(frozen=True)
class TokenScriptAnalysis:
    token_string: str
    dominant_script: str
    script_ratios: dict[str, float]


def analyze_vocabulary(vocabulary: Iterable[str]) -> list[TokenScriptAnalysis]:
    analyses = []

    for token in _prepare_vocabulary(vocabulary):
        dominant_script, _, metadata = sp(token)
        if dominant_script is None:
            continue

        analyses.append(
            TokenScriptAnalysis(
                token_string=token,
                dominant_script=dominant_script,
                script_ratios=metadata["details"],
            )
        )

    return analyses


def _prepare_vocabulary(vocabulary: Iterable[str]) -> list[str]:
    tokens = set()

    for token in vocabulary:
        # 文字種別の判定にいらない特殊トークンを大まかに落とす
        if EXCLUDED_TOKEN_PATTERN.fullmatch(token):
            continue

        # UTF-8としてデコードできなかった部分は文字体系を判定できないので落とす
        token = token.replace("�", "")
        # GlotScriptの出力は前処理後の文字列を基準にしているので、
        # 出力と文字列の対応が取れるように、先に前処理を施しておく
        token = _clean_text(token)
        if not token:
            continue

        tokens.add(token)

    return sorted(tokens, key=lambda token: (len(token), token))


def _clean_text(text: str) -> str:
    """GlotScriptの前処理を模倣する

    get_script_predictorで行われている前処理をそのまま実装し直した
    https://github.com/cisnlp/GlotScript/blob/v2.0/GlotScript/GlotScript.py#L205
    """
    return text.translate(REPLACEMENT_MAP)
