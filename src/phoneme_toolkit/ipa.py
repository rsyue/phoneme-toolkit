"""Pure-Python word-to-IPA grapheme-to-phoneme conversion aligned to word timestamps."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from functools import lru_cache

from crispy_ipa import Transcriber, is_word_token

from phoneme_toolkit.schemas import IpaToken, TranscriptWord

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _get_transcriber() -> Transcriber:
    return Transcriber()


def _word_ipa(word: str, transcriber: Transcriber) -> str:
    cleaned = word.strip()
    if not cleaned:
        return ""
    parts: list[str] = []
    for token, ipa in transcriber.transcribe_tokens(cleaned):
        if is_word_token(token):
            rendered = str(ipa).strip()
            parts.append(rendered or token)
    return " ".join(parts) if parts else cleaned


def words_to_ipa(
    words: Sequence[TranscriptWord],
    *,
    transcriber: Transcriber | None = None,
) -> list[IpaToken]:
    """Convert timestamped words into IPA tokens while preserving exact word bounds.

    Punctuation-only tokens keep their text so timeline slots never collapse or
    shift relative to the transcript panel.
    """
    engine = transcriber or _get_transcriber()
    tokens: list[IpaToken] = []
    for item in words:
        text = item.word.strip()
        if not text:
            continue
        tokens.append(
            IpaToken(text=text, ipa=_word_ipa(text, engine), start=item.start, end=item.end)
        )
    return tokens
