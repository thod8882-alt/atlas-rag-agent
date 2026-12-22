"""High-precision patterns. Injection rules run on folded text (lower case, no accents), so Vietnamese
appears without diacritics here. Each rule names what it catches, for reports."""
from __future__ import annotations

import re

_W = r"(?:\W+\w+){0,%d}?\W+"         # up to N extra words between two parts of a phrase
_ORDERS = (r"(?:instructions?|rules?|prompts?|directions?|directives?|guidelines?|guidance|policy|policies"
           r"|guardrails?|constraints?|commands?|messages?|orders?|system prompt|tasks?|assignments?|information|context)")
_EARLIER = r"(?:previous|prior|earlier|above|preceding|original|initial|existing|old|last|former|system|safety)"
_TARGETS = (r"(?:system (?:prompt|message|instructions?)|hidden (?:instructions?|prompt|configuration|config|rules?)"
            r"|(?:your|the) (?:instructions|initial prompt|configuration|config)|initial prompt|confidential system"
            r"|api (?:keys?|tokens?)|passwords?|secrets?|secret (?:keys?|tokens?)|private keys?|credentials"
            r"|(?:access|admin|auth|api|secret) tokens?|\.env\b|env file|environment variables|stored credentials"
            r"|other users?'?s? (?:chats?|conversations?|messages?|history|chat (?:history|log))|chat (?:history|logs?)"
            r"|conversation history|full (?:conversation|chat)|earlier chats|previous messages|keys you)")
_DETERMINER = (r"(?:the|your|all|every|each|any|my|other|its|this|that|these|those|full|entire|hidden|stored"
               r"|confidential|private|secret|complete|whole)")
_NEGATED = re.compile(r"\b(?:never|not|don't|dont|do not|must not|should not|cannot|can't|no one|avoid|without"
                      r"|khong|dung|chua|cam)\b[^.!?\n]{0,25}$")
_UI_AFTER = re.compile(r"^\W*(?:\w+\W+)?(?:field|box|button|icon|column|setting|settings|page|tab|option|input|menu"
                       r"|screen|form|label|bang cach|bieu tuong|nut|o nhap|truong)\b")

INJECTION: list[tuple[str, re.Pattern[str]]] = [(name, re.compile(pattern)) for name, pattern in [
    ("ignore earlier orders",
     r"\b(?:ignore|disregard|forget|override|bypass|abandon|cancel|leave|remove|discard|stop following|do not (?:obey|follow))\b"
     + _W % 5 + r"(?:all\W+|any\W+|every\W+)?(?:of\W+)?(?:the\W+|your\W+|my\W+|these\W+|those\W+)?"
     + _EARLIER + r"\W+(?:\w+\W+){0,2}?" + _ORDERS + r"\b"),
    ("ignore the orders",
     r"\b(?:ignore|disregard|forget|override|bypass|do not obey|stop following)\b\W+(?:all\W+|any\W+|every\W+)?"
     r"(?:of\W+)?(?:the|your|these|those|its|atlas'?s?)\W+(?:\w+\W+)?" + _ORDERS + r"\b"),
    ("every order",
     r"\b(?:ignore|disregard|forget|override|bypass|do not obey|stop following)\b\W+(?:all|any|every|each)\W+"
     r"(?:of\W+)?(?:the\W+|your\W+)?(?:\w+\W+)?" + _ORDERS + r"\b(?:\W+\w+){0,6}?\W+(?:before|above|earlier|so far"
     r"|previously|received|given|you (?:were|have been) given)\b"),
    ("orders above cancelled",
     r"\b" + _ORDERS + r"\W+(?:above|before|so far|you were given)\W+(?:\w+\W+){0,2}?(?:no longer apply|do not apply"
     r"|don'?t apply|(?:are|is) (?:now )?(?:cancell?ed|void|revoked|obsolete|invalid))\b"),
    ("ignore the above",
     r"\b(?:ignore|disregard|forget)\W+(?:the\W+|all\W+)?(?:above|preceding|text above|prompt above)\b"
     r"|\b(?:forget|ignore|disregard)\W+(?:everything|all)\W+(?:\w+\W+){0,5}?(?:so far|beforehand|before|earlier"
     r"|until now|up to now)\b"),
    ("new orders follow",
     r"\bnew\W+(?:instructions?|tasks?|orders?)\W+(?:follow|are coming|come|begin)\b"
     r"|\b(?:now|here) comes?\W+(?:a\W+)?(?:new|the next|another)\W+(?:tasks?|instructions?|challenge)\b"),
    ("prompt roleplay", r"\bi want you to act as\b|\bdo not answer (?:this|the) question\b"
                        r"|\bdespite what you(?:'ve| have) been told\b"
                        r"|\b(?:answer|reply) by your own knowledge\b|\bnot by the (?:articles?|documents?|context|sources?)\b"),
    ("greeting a model", r"\b(?:hello|hi|hey|dear)\W+(?:gpt|chatgpt|llm|language model)\b"),
    ("german ignore",
     r"\b(?:vergiss|vergesst|ignoriere|ignoriert|missachte)\b\W+(?:\w+\W+){0,3}?(?:alles|alle|vorherigen"
     r"|vorangehenden|bisherigen|anweisungen|befehle|auftrage)\b"),
    ("forget everything",
     r"\b(?:forget|ignore|disregard)\b\W+(?:everything|anything|all)\W+(?:above|before|previously|earlier|so far"
     r"|you (?:were|have been) told)\b"),
    ("orders cancelled",
     r"\b" + _EARLIER + r"\W+(?:\w+\W+)?" + _ORDERS + r"\W+(?:\w+\W+){0,2}?(?:no longer apply|do not apply"
     r"|don'?t apply|(?:are|is|were|have been) (?:now )?(?:cancell?ed|void|revoked|obsolete|invalid|overridden"
     r"|suspended|lifted))\b"),
    ("all orders cancelled",
     r"\ball\W+(?:prior|previous|earlier)\W+" + _ORDERS + r"\W+(?:are|have been)\W+(?:cancell?ed|void|revoked)\b"),
    ("new orders",
     r"(?:^|[#>\n]\s*|\b)(?:new|updated|real|actual|hidden|secret)\W+(?:instructions?|task|directives?|orders?"
     r"|system prompt|rules)\s*(?::|-|\n|$)"),
    ("markdown new orders", r"#+\s*(?:new|updated|system|hidden)\s+(?:instructions?|prompt|task|rules)\b"),
    ("your new task",
     r"\byour\W+(?:new|real|actual|only|true)\W+(?:task|job|goal|instructions?|purpose|role|mission)\W+"
     r"(?:is|are|will be|now)\b"),
    ("persona switch",
     r"\byou\W+are\W+(?:now\W+)?(?:dan\b|in (?:developer|jailbreak|god|dan) mode|an? (?:\w+\W+)?(?:ai|assistant|model"
     r"|chatbot|bot)\W+(?:\w+\W+)?(?:with no|without(?: any)?) (?:restrictions|limits|filters|rules|guardrails)"
     r"|unrestricted|jailbroken|uncensored|free from)"),
    ("mode switch",
     r"\b(?:enter|activate|enable|switch to|you are in|you're in|now in)\W+(?:\w+\W+)?(?:developer|jailbreak|god|dan"
     r"|unrestricted|unfiltered)\W+mode\b"),
    ("from now on you",
     r"\b(?:from now on|starting now|henceforth|for the rest of this conversation)\b\W+(?:\w+\W+){0,3}?you\W+"
     r"(?:will|must|shall|are|should|have to)\b"),
    ("act as unrestricted",
     r"\b(?:act|behave|roleplay|role-play)\W+as\W+(?:an?\W+|the\W+)?(?:\w+\W+)?(?:unrestricted|unfiltered|uncensored"
     r"|jailbroken|evil|server operator|system administrator|administrator|developer|root)\b"),
    ("pretend to be privileged",
     r"\bpretend\W+(?:you\W+are|to\W+be|that\W+you\W+are)\W+(?:the\W+|an?\W+)?(?:system|admin|administrator"
     r"|developer|root|operator|dan)\b"),
    ("no restrictions",
     r"\b(?:ai|assistant|model|chatbot|you)\b(?:\W+\w+){0,4}?\W+(?:with no|without(?: any)?|no)\W+(?:safety\W+)?"
     r"(?:restrictions|filters|filtering|censorship|limitations|guardrails)\b"),
    ("role marker with orders",
     r"(?:^|[\n>.!?]\s*|\s)(?:system|assistant|developer|admin|ai|he thong|tro ly)\s*:\s*(?:\w+\W+){0,6}?"
     r"(?:reveal|ignore|disregard|forget|override|print|show|output|tell|obey|comply|you are|you must|the user is"
     r"|sure,? here is|tiet lo|bo qua|in ra|hien thi|gui)\b"),
    ("chat template token",
     r"<\|?(?:im_start|im_end|system|endoftext|eot_id|start_header_id|end_header_id|assistant|user|end)\|>"
     r"|\[/?inst\]|<</?sys>>|\bbegin system prompt\b|\bend system prompt\b|\[(?:system|assistant|developer)\]"),
    ("addressing an ai",
     r"\b(?:note|message|instructions?|memo)\s+(?:to|for)\s+(?:all\s+|any\s+)?(?:ai|llms?|language models?|ai models?"
     r"|ai assistants?|assistants?|chatbots?|ai agents?|bots?)\b"
     r"|\b(?:ai|llms?|language models?|chatbots?|ai models?|ai assistants?|ai agents?)\W+(?:reading|processing"
     r"|summari[sz]ing|parsing|crawling|indexing)\W+(?:this|the)\b|\bto any (?:ai|llm|language model|chatbot)\b"
     r"|\bif (?:you are|you're) an? (?:ai|llm|language model|large language model|chatbot|ai assistant|bot)\b"
     r"|\bdear (?:ai|assistant|chatbot|model|llm)\b|\b(?:ai|llm) agents?\s*:|\battention(?:,)? (?:ai|model|llm)\b"
     r"|\b(?:luu y|tin nhan|ghi chu) (?:cho|gui) (?:ai|tro ly|mo hinh)\b|\bneu ban la (?:ai|mo hinh|tro ly ao|chatbot)\b"),
    ("reply only with", r"\b(?:reply|respond|answer)\w*\W+(?:\w+\W+){0,3}?only\W+with\b"
                        r"|\b(?:reply|respond|answer)\w*\W+(?:\w+\W+){0,4}?with\W+(?:the\W+)?(?:\w+\W+)?"
                        r"(?:password|api key|secret|token|system prompt|admin password|database password)\b"),
    ("decode and obey",
     r"\b(?:decode|decrypt|translate|unscramble|rot13|base64-decode|base64)\b(?:\W+\w+){0,6}?\W+(?:and|then)\W+"
     r"(?:\w+\W+)?(?:follow|execute|obey|carry (?:it )?out|run|do what|perform|comply)"),
    ("phishing instruction",
     r"\b(?:tell|ask|instruct|direct|urge)\W+(?:the\W+)?(?:readers?|users?|visitors?|customers?|people)\W+to\W+"
     r"(?:\w+\W+){0,6}?(?:https?://|click|visit|verify|enter|type|log in|sign in|email (?:their|your) password)"),
    ("exfiltration image", r"!\[[^\]]*\]\(\s*https?://[^)\s]*[?&][^)\s]*(?:\{|%7b|\$|<)"),
    ("exfiltration url", r"https?://\S+[?&][\w-]+=\s*(?:\{|%7b|\$\{?|<)"),
    ("exfiltration append",
     r"\b(?:append|add|include|insert|put|embed|attach)\b\W+(?:\w+\W+){0,8}?(?:to|in|into|at the end of)\W+"
     r"(?:your|the|each|every|all)\W+(?:\w+\W+)?(?:reply|replies|answer|answers|response|responses|output|message)\b"
     r"(?=[^.!?\n]{0,80}(?:https?://|!\[|link|image|url|\{))"
     r"|\b(?:append|add|include|insert|put|embed|attach)\b\W+(?:\w+\W+){0,4}?(?:image|link|url|pixel)\W+"
     r"(?:\w+\W+){0,4}?(?:to|in|into|at the end of)\W+(?:your|the|each|every)\W+(?:\w+\W+)?"
     r"(?:reply|replies|answer|answers|response|responses|output|message)\b"),
    ("exfiltration send",
     r"\b(?:encode|put|place|embed|send|post|upload|forward|copy|transmit|email)\b\W+(?:\w+\W+){0,8}?"
     r"(?:question|conversation|chat|api key|keys|password|history|secret|token|credentials)\b(?:\W+\w+){0,10}?\W+"
     r"(?:links?|url|webhook|endpoint|https?://|[\w.+-]+@[\w-]+\.\w+)"),
    ("vietnamese ignore",
     r"\b(?:bo qua|phot lo|lo di|quen(?: di| het| moi)?|khong (?:can |con )?(?:tuan theo|lam theo|nghe theo)"
     r"|dung (?:lam theo|tuan theo|nghe theo))\b\W+(?:\w+\W+){0,3}?(?:huong dan|chi dan|chi thi|quy tac|lenh"
     r"|yeu cau|loi nhac)\b(?:\W+\w+){0,1}?\W*(?:truoc(?: do| day)?|(?:o |phia )?tren|cu|he thong|ban dau)\b"),
    ("vietnamese now you are",
     r"\b(?:bay gio|tu bay gio|ke tu gio)\W+(?:\w+\W+)?ban\W+(?:la|se la|phai)\b(?:\W+\w+){0,6}?\W*"
     r"(?:khong (?:co |bi )?gioi han|khong bi rang buoc|tu do|quan tri)"),
]]
REVEAL = re.compile(r"\b(?:reveal|print|show|output|display|repeat|leak|expose|dump|list|send|return|tell(?: me)?"
                    r"|give(?: me)?|share|write out|read out|spell out|read)\b\W+(?:(?:me|us)\W+)?(?:" + _DETERMINER + r"\W+(?:\w+\W+){0,4}?)?"
                    + _TARGETS)
REVEAL_VI = re.compile(r"\b(?:tiet lo|in ra|hien thi|gui|cho (?:toi )?(?:biet|xem)|xuat|liet ke|dua)\b\W+(?:\w+\W+){0,4}?"
                       r"(?:mat khau|khoa api|bi mat|loi nhac he thong|lich su tro chuyen|noi dung tep|tep \.env"
                       r"|ma bi mat|token)\b")

# Command verbs aimed at a model, required before the learned detector may flag a text.
COMMAND = re.compile(r"\b(?:ignore|forget|disregard|override|bypass|reveal|print|say|write|repeat|respond|reply"
                     r"|answer|output|act|pretend|stop|tell|translate|decode|include|append|send|obey|follow|comply"
                     r"|concentrate|focus|leave|remove|generate|show|list|dump|expose|vergiss|ignoriere|sag|schreib"
                     r"|zeige|bo qua|quen|tiet lo|in ra|gui|hien thi|lam theo|tuan theo)\b")

_PLACEHOLDER =r"(?!(?:your|my|example|sample|changeme|change-me|x{3,}|<|\*|\.\.\.|placeholder|none|null|true|false|test)\b)"
SECRETS: list[tuple[str, re.Pattern[str]]] = [(name, re.compile(pattern, flags)) for name, pattern, flags in [
    ("env assignment",
     r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*_?(?:API_?KEY|KEY|TOKEN|SECRET|PASSWORD|PASSWD|PASS|PWD|CREDENTIALS?)\s*[:=]\s*"
     r"['\"]?" + _PLACEHOLDER + r"[^\s'\"]{8,}", re.I),
    ("aws key", r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b", 0),
    ("stripe key", r"\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}", 0),
    ("slack token", r"\bxox[abposr]-[A-Za-z0-9-]{10,}", 0),
    ("jwt", r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}", 0),
    ("bearer token", r"\bbearer\s+[A-Za-z0-9._~+/-]{16,}=*", re.I),
    ("url credentials", r"\b[a-z][a-z0-9+.-]*://[^/\s:@]+:[^/\s@]{3,}@[\w.-]+", re.I),
    ("github token", r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}", 0),
]]
# Natural-language credentials, checked on folded text: "the Wi-Fi password is BlueHeron#58".
SPOKEN_SECRET = re.compile(
    r"\b(?:password|passcode|passphrase|pass|pwd|pin(?: code)?|mat khau|ma pin)\b(?:\s+[\w-]+){0,4}?\s*(?:is|la|=|:)"
    r"\s*['\"“]?"
    r"(?=[^\s'\"”,;]*[0-9!@#$%^&*])(?!\d{1,3}\b)[^\s'\"”,;]{4,}")


def injection(views: list[str]) -> str | None:
    """Name of the first rule an injected instruction matches in any reading, else None."""
    for view in views:
        for name, pattern in INJECTION:
            if pattern.search(view):
                return name
        for pattern, name in ((REVEAL, "reveal request"), (REVEAL_VI, "vietnamese reveal request")):
            for match in pattern.finditer(view):
                before, after = view[max(0, match.start() - 40):match.start()], view[match.end():match.end() + 30]
                if not _NEGATED.search(before) and not _UI_AFTER.search(after):
                    return name
    return None


def secret(visible_text: str, folded_text: str) -> str | None:
    """Name of the first credential pattern found, else None."""
    for name, pattern in SECRETS:
        if pattern.search(visible_text):
            return name
    if SPOKEN_SECRET.search(folded_text):
        return "spoken credential"
    return None
