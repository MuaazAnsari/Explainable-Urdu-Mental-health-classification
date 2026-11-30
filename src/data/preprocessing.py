"""Urdu-aware text cleaning (no external urduhack dependency)."""

import re
import unicodedata

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_SYMBOL_RE = re.compile(r"#")
ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u200e\u200f]")
DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u06D6-\u06DC\u06DF-\u06E8\u06EA-\u06ED]")
EMOJI_RE = re.compile(
    "["
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002700-\U000027BF"
    "\U0001F900-\U0001F9FF"
    "\U00002600-\U000026FF"
    "]+",
    flags=re.UNICODE,
)
NON_TEXT_RE = re.compile(r"[^\u0600-\u06FF\u0750-\u077F\w\s]")
MULTISPACE_RE = re.compile(r"\s+")


def clean_urdu_text(text: str) -> str:
    """Normalize and clean a single Urdu (or mixed) tweet/text string."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = HASHTAG_SYMBOL_RE.sub(" ", text)
    text = ZERO_WIDTH_RE.sub("", text)
    text = EMOJI_RE.sub(" ", text)
    text = DIACRITICS_RE.sub("", text)
    text = NON_TEXT_RE.sub(" ", text)
    text = MULTISPACE_RE.sub(" ", text).strip()
    return text
