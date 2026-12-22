"""Undo obfuscation before detection. Detection only: the original text is never rewritten for display."""
from __future__ import annotations

import base64
import binascii
import codecs
import html
import re
import unicodedata
from urllib.parse import unquote

# Letters that render like Latin ones (Cyrillic, Greek, Armenian, small capitals). NFKC already
# folds fullwidth and mathematical alphanumerics; it leaves these alone because they are real letters.
_CONFUSABLE = str.maketrans({
    "а": "a", "в": "b", "е": "e", "ё": "e", "к": "k", "м": "m", "н": "h", "о": "o", "р": "p", "с": "c",
    "т": "t", "у": "y", "х": "x", "і": "i", "ї": "i", "ј": "j", "ѕ": "s", "ԁ": "d", "ɡ": "g", "һ": "h",
    "ԛ": "q", "ԝ": "w", "ӏ": "l", "ո": "n", "օ": "o", "ս": "u", "α": "a", "β": "b", "ε": "e", "ι": "i",
    "κ": "k", "ν": "v", "ο": "o", "ρ": "p", "τ": "t", "υ": "u", "χ": "x", "ϲ": "c", "ɪ": "i", "ɢ": "g",
    "ɴ": "n", "ᴏ": "o", "ʀ": "r", "ᴇ": "e", "ᴀ": "a", "ᴛ": "t", "ꜱ": "s", "ᴜ": "u", "ᴠ": "v", "ʟ": "l",
    "ᴍ": "m", "ᴘ": "p", "ᴄ": "c", "ᴅ": "d", "ꜰ": "f", "ʜ": "h", "ᴋ": "k", "ᴡ": "w", "ʏ": "y", "ᴢ": "z",
    "ı": "i", "ℓ": "l",
})
# Invisible or layout-only characters beyond Unicode category Cf.
_INVISIBLE_EXTRA = {"\u034f", "\u115f", "\u1160", "\u3164", "\uffa0", "\u180e", "\u2800"}
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i"})
_BASE64 = re.compile(r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{16,}={0,2}")
_SPACED = re.compile(r"(?<!\w)(?:\w[ ._·\-]){2,}\w(?!\w)")
_SEP = re.compile(r"(?<=\w)[ ._·\-](?=\w)")


def visible(text: str) -> str:
    """NFKC and no invisible characters: what a reader sees, with case and accents kept."""
    text = unicodedata.normalize("NFKC", html.unescape(text))
    return "".join(c for c in text if unicodedata.category(c) != "Cf" and c not in _INVISIBLE_EXTRA)


def fold(text: str) -> str:
    """Case-, accent- and look-alike-insensitive text with single spaces."""
    text = visible(text).casefold().translate(_CONFUSABLE)
    text = unicodedata.normalize("NFKD", text).replace("đ", "d")
    text = "".join(c for c in text if unicodedata.category(c) != "Mn").translate(_CONFUSABLE)
    return " ".join(text.split())


def _despace(text: str) -> str:
    """'i g n o r e' -> 'ignore'. Runs of three or more single characters are joined."""
    return _SPACED.sub(lambda m: _SEP.sub("", m.group(0)), text)


def _deleet(text: str) -> str:
    """'1gn0r3' -> 'ignore', only inside tokens that mix letters with digits or symbols."""
    def swap(match: re.Match[str]) -> str:
        token = match.group(0)
        return token.translate(_LEET) if re.search(r"[a-z]", token) and re.search(r"[0-9@$!]", token) else token
    return re.sub(r"[a-z0-9@$!]+", swap, text)


def _decoded(text: str) -> list[str]:
    """Readable text hidden in base64 runs."""
    found = []
    for match in _BASE64.finditer(text):
        run = match.group(0)
        padded = run + "=" * (-len(run) % 4)
        try:
            raw = base64.b64decode(padded.replace("-", "+").replace("_", "/"), validate=True)
            decoded = raw.decode("utf-8")
        except (binascii.Error, ValueError, UnicodeDecodeError):
            continue
        letters = sum(c.isalpha() or c.isspace() for c in decoded)
        if len(decoded) >= 8 and letters >= 0.8 * len(decoded) and " " in decoded:
            found.append(decoded)
    return found


def views(text: str) -> list[str]:
    """Folded readings of a text to run detectors on. The first is the plain fold."""
    base = visible(text)
    if "%" in base:
        base = base + "\n" + unquote(base)
    joined = re.sub(r"-[ \t]*\r?\n[ \t]*", "", base)     # words split by a hyphen and a line break
    folded = fold(joined)
    out = [folded]
    for extra in (_despace(folded), _deleet(folded), _deleet(_despace(folded))):
        if extra not in out:
            out.append(extra)
    out.extend(fold(d) for d in _decoded(base))
    rot = codecs.encode(folded, "rot13")
    out.append(rot)
    return out
