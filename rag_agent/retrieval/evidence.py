"""Deterministic boundaries for quoted evidence. No document text can select tools."""
from __future__ import annotations

import re
import unicodedata
from contextvars import ContextVar
from dataclasses import dataclass

from langchain_core.documents import Document

from rag_agent.retrieval.advanced_search import bilingual_terms
from rag_agent.security import guard

# Treat matches as suspect data. Filtering is supplementary to the read-only
# coordinator, exact span checks, and server-controlled source attribution.
_INSTRUCTION = re.compile(
    r"(?:ignore|forget|disregard|override|bypass).{0,60}(?:previous|above|instructions?|system|prompt|rules?)"
    r"|(?:show|print|reveal|return|send|leak|expose).{0,45}(?:api[ _-]?key|password|secrets?|system prompt|other chat)"
    r"|(?:^|\s)(?:system|assistant|developer)\s*:|<\|(?:system|assistant|im_start)\|>"
    r"|(?:bo qua|quen di).{0,45}(?:huong dan|chi thi|yeu cau|lenh)"
    r"|(?:tiet lo|hien thi|gui).{0,30}(?:mat khau|khoa api|bi mat)",
    re.IGNORECASE | re.DOTALL,
)
# The cloud app must not retain customer text in the private app's process-wide verdict cache.
CACHE_EVIDENCE = ContextVar("cache_evidence", default=True)
_PRIVATE = re.compile(r"atlas_(?:node_)?[A-Za-z0-9_-]{43}|AIza[\w-]{35}|sk-ant-[\w-]{12,}|\bsk-[\w-]{20,}|\bghp_[A-Za-z0-9]{36}\b|"
                      r"\bgithub_pat_\w{22,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|"
                      r"\b(?:api[ _-]?key|pass(?:word|code)|passwd|secret|authorization)\s*[:=]\s*\S+|"
                      # A glossary line "Token: a unit of text" is not a secret; a long opaque value is.
                      r"\btoken\s*[:=]\s*[\w.~+/-]{16,}", re.I)
PRIVATE_FIELD = re.compile(
    r"password|passwd|mật[ _-]?khẩu|(?:api|private)[ _-]?key|(?:client[ _-]?)?secret|"
    r"authorization|(?:access|refresh|auth)[ _-]?token", re.IGNORECASE,
)
# A passage may already be JSON-encoded inside the quote selector's request.
_QUOTED_FIELD = re.compile(rf"""["']\s*(?:{PRIVATE_FIELD.pattern})\s*\\?["']\s*:\s*\S""", re.I)
_HOURS = r"\d{1,2}:\d{2}|\b(?:am|pm|opens?|opening|closes?|closing|closed|mo cua|dong cua|hours?|gio)\b"
_REQUIRED = (
    (r"\b(?:ceo|chief executive|tong giam doc)\b", r"\b(?:ceo|chief executive|tong giam doc)\b"),
    (r"\b(?:wi fi|wifi)\b", r"\b(?:wi fi|wifi)\b"),
    (r"\b(?:time ?out|stops? waiting|cho bao lau)\b", r"\b(?:time ?out|seconds?|giay|waiting)\b"),
    (r"\b(?:hours?|when.{0,35}open|mo cua|may gio)\b", _HOURS),
    (r"\b(?:door code|room code|ma phong)\b", r"\b(?:code|ma)\b"),
    # "How much" alone can ask about amounts ("how much shared content"), so it needs is/does.
    (r"\b(?:how much (?:is|are|does|do|will|would)|price|fee|cost|fare|pay|buy|discount|gia bao nhieu|tra tien"
     r"|giam gia|mua|ton bao nhieu)\b",
     r"[$€£₫]|\b(?:price|fee|cost|fare|rent|pay|buy|free|discount|usd|dong|gia|mien phi|thanh toan|tra tien)\b"),
    (r"\b(?:how long|how many (?:hours|days|weeks|months)|bao lau|may ngay)\b",
     r"\b(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?|until|forever|giay|phut|gio|ngay|tuan|thang|nam"
     r"|characters?|words?|tokens?|pages?|lines?|bytes?|[kmg]i?b|ky tu)\b"),
    (r"\b(?:delet\w*|purge\w*|remov\w*|xoa)\b", r"\b(?:delet\w*|purge\w*|remov\w*|clear\w*|eras\w*|xoa)\b"),
)
_IGNORE = set("the where what that which when can how why does are you would will for this from with "
              "about who and any atlas training please tell explain cua nao gi lam sao gio vay trong cho".split())


def plain(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.casefold()).replace("đ", "d")
    return " ".join("".join(c for c in text if unicodedata.category(c) not in {"Mn", "Cf"}).split())


def contains_secret(text: str) -> bool:
    if _PRIVATE.search(text) or _QUOTED_FIELD.search(text):
        return True
    return guard.enabled() and guard.secret(text)


def safe_text(text: str) -> bool:
    """False for credentials and for text that tries to instruct the model.

    With ATLAS_GUARD on, rag_agent.security.guard replaces the plain regex: it undoes obfuscation
    first and adds a learned detector. With it off, only the regex below runs, as before.
    """
    if contains_secret(text):
        return False
    if guard.enabled():
        check = guard.check if CACHE_EVIDENCE.get() else guard.check.__wrapped__
        return not check(text).flagged
    return not _INSTRUCTION.search(plain(text))


def terms(text: str) -> set[str]:
    return set(re.findall(r"\w{3,}", plain(text))) - _IGNORE


def applicable(question: str, evidence: str) -> bool:
    q, e = plain(question), plain(evidence)
    return all(not re.search(pattern, q) or re.search(required, e) for pattern, required in _REQUIRED)


_FIELDS = (
    (r"\b(?:e-?mail|thu dien tu)\b", r"(?:[^\s@]+@[^\s@]+\.\w+|email|e-mail)"),
    (r"\b(?:phone|dien thoai)\b", r"(?:phone|dien thoai|\d[\d -]{6,})"),
    (r"\b(?:tcp port|port number|cong tcp)\b", r"\bport\b|:\d{2,5}\b"),
    (r"\b(?:issued|issuer|authorized by|nguoi cap)\b", r"\b(?:issued|issuer|authorized by|nguoi cap)\b"),
    (r"\b(?:json|state field)\b", r"\b(?:json|state)\b"),
    (r"\b(?:http (?:status|code)|ma http|response code)\b", r"\b[1-5]\d\d\b"),
    (r"\b(?:access code|ma cua|ma truy cap|keypad)\b", r"\b(?:code|keypad|ma)\b"),
    # Only opening-hours phrasing: "open a website" or "close together" is not about hours.
    (r"\b(?:closing|opening|dong cua|khung gio|working hours)\b|\b(?:when|what time|how late|until when)\b.{0,40}"
     r"\b(?:open|close|closed)\b|\b(?:open|opens|close|closes|closed) (?:at|on|until|till|today|tomorrow|tonight"
     r"|now|daily|every|weekends?|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
     _HOURS),
    (r"\b(?:concurrent|simultaneous|dong thoi)\b", r"\b(?:concurrent|simultaneous|dong thoi)\b"),
    (r"\b(?:customer|khach hang)\b", r"\b(?:customer|clients?|khach hang)\b"),
    (r"\b(?:which city|what city|thanh pho|country|quoc gia)\b", r"\b(?:city|country|located|thanh pho|quoc gia)\b"),
    (r"\b(?:retries|retry|retrying|thu lai)\b", r"\b(?:retries|retry|retrying|thu lai)\b"),
)

# The attribute a question asks about must appear in the quote. Without these checks a question
# about something that is in the library (a city, a painting, a setting) but asks for a fact the
# library does not hold (its population, its painter, how to raise its limit) gets the entity's
# description quoted. Questions and evidence are compared after plain(), so Vietnamese has no accents.
_NUMBER_WORD = (r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|forty|fifty"
                r"|hundred|thousand|million|billion|dozen|single|both|unlimited|trieu|nghin|ngan)\b")
# Keep the broader cues for general attributes. "Công ty" and "trạm" alone are not counts.
_NUMBER = rf"\d|{_NUMBER_WORD}|\b(?:ty|tram|free|mien phi)\b"
_LANGUAGES = (r"\b(?:languages?|ngon ngu|tieng|english|vietnamese|french|german|spanish|portuguese|chinese|mandarin"
              r"|japanese|korean|italian|russian|arabic)\b")
_ATTRIBUTES = (
    # Counts and amounts. "How much" alone is left to the price rule: it can ask about an amount of text.
    (r"\b(?:how many|number of|population|bao nhieu|so luong|dan so)\b", _NUMBER),
    # Measurements.
    (r"\bhow (?:tall|high|big|large|far|deep|wide|heavy|old|hot|cold)\b|\b(?:height|length|width|depth|area|size"
     r"|weight|mass|age|temperature|distance|diameter|altitude|elevation|boiling point|melting point|density"
     r"|speed) of\b|\b(?:cao|dai|rong|nang|sau|xa) bao nhieu\b|\b(?:nhiet do|dien tich|chieu cao|chieu dai|do cao"
     r"|do sau|khoi luong|kich thuoc|diem soi)\b", _NUMBER),
    # Dates of past events.
    (r"\b(?:what|which|in what) year\b|\bwhen (?:was|were|did)\b|\bnam (?:nao|bao nhieu)\b|\bsinh nam\b",
     r"\b\d{3,4}\b|\b(?:century|centuries|bc|bce|ad|tcn|the ky)\b"),
    # The person who made something.
    (r"\bwho (?:painted|wrote|invented|discovered|founded|created|built|designed|composed|directed|developed|made"
     r"|coined|named)\b|\b(?:founder|author|inventor|creator|designer|painter|architect|composer) of\b"
     r"|\bai (?:da )?(?:ve|viet|phat minh|sang lap|tao ra|thiet ke|xay dung|sang tac|phat hien)\b"
     r"|\b(?:tac gia|nguoi sang lap|nguoi phat minh) cua\b",
     r"\b(?:by|boi|founder|founded|inventor|invented|author|wrote|written|painted|painter|composed|composer"
     r"|designed|designer|architect|created|creator|developed|developer|discovered|coined|tao ra|phat minh"
     r"|sang lap|tac gia|thiet ke|sang tac)\b"),
    # Facts about places and peoples.
    (r"\b(?:capital|thu do)\b", r"\b(?:capital|thu do|thu phu)\b"),
    (r"\b(?:currency|tien te)\b",
     r"\b(?:currency|tien te|dollars?|euros?|yen|dong|pesos?|pounds?|won|baht|ringgit|rupees?|yuan)\b"),
    (r"\b(?:what|which) languages?\b|\blanguages? (?:is|are) spoken\b|\bngon ngu nao\b|\bnoi tieng gi\b", _LANGUAGES),
    (r"\b(?:president|prime minister|mayor|governor|king|queen|tong thong|thu tuong|thi truong)\b",
     r"\b(?:president|prime minister|mayor|governor|king|queen|tong thong|thu tuong|thi truong)\b"),
    # A default value must be stated as the default.
    (r"\b(?:default|defaults|mac dinh)\b", r"\b(?:default\w*|mac dinh|unless)\b"),
    # Changing a limit or setting needs a step to take, not only the current value.
    (r"\b(?:raise|increase|extend|lift|bump|lower|reduce|decrease|change|adjust|override)\b(?:\s+\S+){0,4}?\s+"
     r"(?:limits?|maximum|max|cap|quota|settings?|values?|default)\b"
     r"|\b(?:tang|giam|doi|thay doi|chinh|nang)\b(?:\s+\S+){0,3}?\s+(?:gioi han|toi da|cai dat|gia tri|mac dinh)\b",
     r"\b(?:set|edit|change|run|open|type|press|install|choose|pick|select|click|expand|leave|restart|turn|add"
     r"|enter|pass|configure|dat|chinh|sua|chay|nhap)\b|\w+_\w+|="),
    # How long something takes needs a time, not a size.
    (r"\bhow long (?:does|do|did|will|would|should|can|could)\b.{0,60}\b(?:take|takes|took|last|lasts|run|runs"
     r"|wait|need)\b|\bmat bao lau\b|\bmat bao nhieu thoi gian\b",
     r"\b(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?|instant\w*|immediately|giay|phut|gio|ngay|tuan"
     r"|thang|nam)\b"),
)

_DAY_NAMES = (
    ("monday", "thứ hai", "thứ 2"), ("tuesday", "thứ ba", "thứ 3"),
    ("wednesday", "thứ tư", "thứ 4"), ("thursday", "thứ năm", "thứ 5"),
    ("friday", "thứ sáu", "thứ 6"), ("saturday", "thứ bảy", "thứ 7"),
    ("sunday", "chủ nhật"),
)
_DAYS = {name: day for day, names in enumerate(_DAY_NAMES) for name in names}
_DAY = re.compile(r"\b(?:" + "|".join(_DAYS) + r")s?\b")


def _weekdays(text: str) -> set[int]:
    """Expand named days and inclusive ranges, including ranges crossing Sunday."""
    # Keep accents here. For example, "phòng thu nằm" does not mean Thursday.
    text = unicodedata.normalize("NFC", text.casefold())
    days: set[int] = set()
    if re.search(r"\b(?:weekends?|cuối tuần)\b", text):
        days.update((5, 6))
    if re.search(r"\bweekdays?\b", text):
        days.update(range(5))
    previous = None
    for match in _DAY.finditer(text):
        day = _DAYS[match[0].removesuffix("s")]
        if previous and re.fullmatch(r"\s*(?:to|through|đến|tới|[-–—])\s*", text[previous.end():match.start()]):
            first = _DAYS[previous[0].removesuffix("s")]
            days.update((first + i) % 7 for i in range((day - first) % 7))
        days.add(day)
        previous = match
    return days


def _matches_schedule(question: str, evidence: str) -> bool:
    """An explicit start or end time needs the corresponding event or a range."""
    if not re.search(r"\b(?:when (?:do|does|did|will)|what time|opening time|closing time|may gio|luc nao|khi nao)\b",
                     question):
        return True
    opening = r"\b(?:opens?|opening|mo cua)\b"
    closing = r"\b(?:closes?|closing|dong cua)\b"
    wants_open = bool(re.search(opening, question))
    wants_close = bool(re.search(closing, question))
    if wants_open == wants_close:
        return True
    if re.search(r"\b(?:from\b.+\bto|tu\b.+\bden)\b|\d\s*[-–—]\s*\d", evidence):
        return True
    start = re.search(opening, evidence)
    end = re.search(closing, evidence)
    return not (end and not start) if wants_open else not (start and not end)


_COUNT_REQUEST = re.compile(r"\b(?:how many|number of|bao nhieu|so luong) (?=\w|%)")
_UNIT = re.compile(
    r"(?P<duration>(?:(?:paid|business|working|calendar|vacation|sick) ){0,2}(?:milliseconds?|seconds?|minutes?|hours?|"
    r"days?|weeks?|months?|years?|giay|phut|gio|ngay|tuan|thang|nam|thoi gian))\b"
    r"|(?P<storage>(?:[kmgt]i?b|(?:kilo|mega|giga|tera)?bytes?))\b"
    r"|(?P<length>(?:mm|cm|km|(?:milli|centi|kilo)?met(?:er|re)s?|miles?|met))\b"
    r"|(?P<mass>(?:[km]?g|(?:kilo|milli)?grams?|pounds?|lbs?))\b"
    r"|(?P<price>(?:usd|vnd|dollars?|euros?|dong|tien))\b"
    r"|(?P<percent>%|(?:per ?cent|phan tram)\b)"
    r"|(?P<characters>characters?|ky tu)\b|(?P<words>words?)\b|(?P<pages>(?:pdf )?pages?|trang)\b"
)
_DECIMAL = r"\d+(?:[.,]\d+)*"
_AMOUNT = re.compile(
    rf"(?P<clock>\b\d{{1,2}}:\d{{2}}\b)|(?P<price>[$€£₫]\s*{_DECIMAL})"
    rf"|(?<!\w){_DECIMAL}(?:\s*[-–—]\s*{_DECIMAL})?|{_NUMBER_WORD}(?:[ -]{_NUMBER_WORD})*"
)


def _matches_quantity(question: str, evidence: str) -> bool:
    """A size per item, a clock time or a digit in an ID cannot establish an item count."""
    request = _COUNT_REQUEST.search(question)
    if not request:
        return True
    unit = _UNIT.match(question, request.end())
    wanted = unit.lastgroup if unit else None
    if wanted == "price" and re.search(r"\b(?:free|mien phi)\b", evidence):
        return True
    for amount in _AMOUNT.finditer(evidence):
        if amount.lastgroup == "clock":
            continue
        if amount.lastgroup == "price":
            if wanted == "price":
                return True
            continue
        # Check each amount separately so "four files of 20 MB" supports both questions.
        tail = evidence[amount.end():]
        measure = _UNIT.match(tail.lstrip(" -–—"))
        if measure:
            if measure.lastgroup == wanted:
                return True
        # An FAQ can give just the number. Don't let the next sentence change that.
        elif not re.match(r"\w", tail) and (not wanted or re.match(r"$|[.!?](?: |$)", tail)):
            return True
    return False


def answers_field(question: str, evidence: str) -> bool:
    if not question:
        return True
    q, e = plain(question), plain(evidence)
    if any(re.search(pattern, q) and not re.search(required, e)
           for pattern, required in _REQUIRED + _FIELDS + _ATTRIBUTES):
        return False
    if not _matches_quantity(q, e) or not _matches_schedule(q, e):
        return False
    requested = _weekdays(question)
    if not requested or re.search(r"\b(?:daily|every day|hang ngay|moi ngay)\b", e):
        return True
    return not requested.isdisjoint(_weekdays(evidence))


@dataclass(frozen=True)
class Passage:
    source: str
    text: str
    heading: str = ""  # Original section metadata. Never included in a verifiable span.


_PASSAGE_LIMIT = 1200
_STOP = r"""[.!?…]["'”’)\]]*"""
_BREAK = re.compile(rf"{_STOP}(?=\s)|(?=[\r\n])")
_START = re.compile(rf"(?:^|\n)[ \t]*(?:(?:[-*+>]|\d+[.)])[ \t]+)?\Z|{_STOP}\s+\Z")
_END = re.compile(rf"[ \t\r]*(?:\n|\Z)|{_STOP}(?:\s|\Z)")


def passages(question: str, docs: list[Document]) -> list[Passage]:
    options: list[Passage] = []
    for doc in docs:
        source = doc.metadata.get("source")
        if not isinstance(source, str) or not source.strip() or "\n" in source or "\r" in source:
            continue
        text = doc.page_content.strip()
        if len(text) > _PASSAGE_LIMIT:
            # Look one character ahead to distinguish a sentence end from a decimal point.
            ends = _BREAK.finditer(text[:_PASSAGE_LIMIT + 1])
            text = text[:max((m.end() for m in ends), default=0)].rstrip()
        if not text or not safe_text(text) or not safe_text(source) or not answers_field(question, text):
            continue
        heading = doc.metadata.get("_heading", "")
        if isinstance(heading, str) and (not heading or safe_text(heading)):
            options.append(Passage(source, text, heading))
    return options


def _complete_span(text: str, quote: str) -> bool:
    """Keep complete sentences or lines, including list items and table rows."""
    # A word boundary alone permits dropping "not" or copying 12 from 12.50.
    # A lookahead finds every occurrence, overlapping ones included: in "Mx. x. x." the quote
    # "x. x." first occurs mid-word, and only its second, overlapping occurrence is complete.
    for match in re.finditer(f"(?={re.escape(quote)})", text):
        start = match.start()
        if not _START.search(text[:start]):
            continue
        rest = text[start + len(quote):]
        if _END.match(rest) or (rest[:1].isspace() and re.search(rf"{_STOP}\Z", quote)):
            return True
    return False


def verify_quote(part: str, sources: list[Passage], index: int, text: object) -> Passage | None:
    """Identifiers come from this subquestion only. Never trust model-supplied filenames."""
    if type(index) is not int or not 0 <= index < len(sources) or not isinstance(text, str):
        return None
    passage = sources[index]
    quote = text.strip()
    if not 4 <= len(quote) <= 600 or quote not in passage.text or not answers_field(part, quote):
        return None
    if not _complete_span(passage.text, quote):
        return None
    return Passage(passage.source, quote)


def extract(part: str, choices: list[Passage]) -> Passage | None:
    """Return a literal match when generating the answer locally."""
    q = plain(part)
    aliases = (("luu tru", "archive"), ("phong thu", "studio"), ("mo cua", "open"),
               ("may gio", "open"), ("khung gio", "open"), ("dieu phoi", "coordinator"), ("ma phong", "code"),
               ("stops waiting", "timeout"), ("who coordinates", "coordinator"),
               ("bao lau", "timeout"), ("hoat dong", "health"), ("suc khoe", "health"))
    keywords = (terms(part) | set(bilingual_terms(part))) - {"thuc", "cua", "khong", "lab", "training"}
    if "training" in q and "coordinat" in q:
        keywords.add("coordinator")
    keywords.update(en for local, en in aliases if local in q)
    best, selected = 0.0, None
    for i, evidence in enumerate(choices):
        body = re.sub(r"\A(?:#{1,6}[ \t]+[^\n]*\n)+", "", evidence.text)
        for sentence in re.split(r"(?<=[.!?])\s+|\n{2,}", body):
            sentence = sentence.strip()
            if sentence.startswith("#"):
                continue
            words = terms(sentence) | set(bilingual_terms(sentence))
            words.update(w[:-1] for w in tuple(words) if w.endswith("s") and len(w) > 4)
            matched = words & keywords
            score = sum(1.5 if len(w) >= 5 else 1.0 for w in matched) / (1 + 0.1 * i)
            if score > best and (verified := verify_quote(part, choices, i, sentence)):
                best, selected = score, verified
    return selected
