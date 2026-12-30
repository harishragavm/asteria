"""
ASTERIA — Phase 4.2: Natural Multilingual Conversation Engine
Provides accurate language & code-switching detection across English, Tamil (தமிழ்),
Thanglish (Romanized Tamil + English), and mixed Tamil & English, with:
- Explicit language-switch request handling
- Turn-history language continuity for short/emoji acknowledgements under Auto mode
- Persona-compatible multilingual style instructions for natural dialogue
"""

import re
from typing import Any, Dict, List, Optional

SUPPORTED_LANGUAGE_MODES = ("English", "Tamil", "Thanglish", "Tamil & English")
SUPPORTED_USER_LANGUAGE_PREFS = ("Auto", "English", "Tamil", "Thanglish")

_TAMIL_UNICODE_RE = re.compile(r"[\u0B80-\u0BFF]")
_THANGLISH_HYPHEN_SUFFIX_RE = re.compile(
    r"\b[a-z]{2,}-(?:la|le|ah|aa|ku|kku|oda|ode|nu|um|da|pa|nga)\b",
    re.IGNORECASE,
)

# Strictly Romanized Tamil / Thanglish terms (avoiding normal English words to prevent false positives)
_THANGLISH_WORDS = frozenset(
    {
        "vanakkam", "vannakkam", "epdi", "eppadi", "iruka", "irukke", "irukinga",
        "irukkeenga", "iruken", "irukken", "irukku", "iruku", "irundhen", "irunthen",
        "enakku", "unakku", "namakku", "avanga", "ivanga", "nalla", "nallaa",
        "illa", "illai", "ille", "panna", "pannanum", "pannunga", "pannu",
        "pannalam", "panniten", "panren", "pannen", "pannren", "kathukudunga",
        "kathukanum", "karpom", "irundhu", "irunthu", "sollunga", "sollu",
        "solluda", "solluren", "theriyum", "theriyala", "theriyadhu", "theriyuma",
        "puriyudha", "puriyala", "purinjidhu", "venum", "vendaam", "vendam",
        "machan", "machi", "macha", "nanba", "nanbaa", "inga", "anga", "enna",
        "ennaa", "ethu", "eppo", "enga", "yaaru", "romba", "konjam", "kooda",
        "appo", "apram", "apro", "appadiya", "apdiya", "sari", "seri", "seriya",
        "aama", "aamaa", "vaanga", "ponga", "pona", "vandhen", "vanthen",
        "saptingala", "saaptingala", "saptiya", "saaptiya", "padikanum",
        "kudunga", "paaru", "parunga", "oda", "kitta", "thaan", "dhaan",
        "neenga", "naan", "unga", "namma", "ippo", "ippadi", "oru", "vechu",
        "vachu", "thanga", "thaanga", "idhu", "adhu", "vandhu", "vanthu",
        "ellam", "ellaam", "ennoda", "unnoda", "mela", "keezha", "dei",
        "kavalai", "sandhosham", "kalakkal", "semma", "massu", "thalaiva",
        "nandri", "kalaila", "innaiku", "naalaiku", "nethu",
    }
)

_SWITCH_TO_TAMIL_AND_ENGLISH_RE = re.compile(
    r"\b(?:both\s+tamil\s+and\s+english|tamil\s+and\s+english|bilingual)\b",
    re.IGNORECASE,
)
_SWITCH_TO_TAMIL_RE = re.compile(
    r"\b(?:speak|talk|reply|chat|respond|write|switch|use)\s+(?:in|to)\s+tamil\b|\btamil[\s-]+la\s+(?:pesu|pesunga|sollu)\b",
    re.IGNORECASE,
)
_SWITCH_TO_THANGLISH_RE = re.compile(
    r"\b(?:speak|talk|reply|chat|respond|write|switch|use)\s+(?:in|to)\s+thanglish\b|\bthanglish[\s-]+la\s+(?:pesu|pesunga|sollu)\b",
    re.IGNORECASE,
)
_SWITCH_TO_ENGLISH_RE = re.compile(
    r"\b(?:speak|talk|reply|chat|respond|write|switch|use)\s+(?:in|to)\s+english\b|\benglish[\s-]+la\s+(?:pesu|pesunga|sollu)\b",
    re.IGNORECASE,
)


def normalize_language_preference(raw_pref: Optional[str]) -> str:
    """Normalizes user/companion language preferences into Auto, English, Tamil, or Thanglish."""
    clean = str(raw_pref or "").strip()
    low = clean.lower()
    if not low or low == "auto":
        return "Auto"
    if "thanglish" in low:
        return "Thanglish"
    if "tamil" in low and "english" not in low:
        return "Tamil"
    if "english" in low and "tamil" not in low:
        return "English"
    if "tamil" in low or "bilingual" in low or "both" in low:
        return "Auto"
    return "Auto"


def _detect_explicit_switch(text: str) -> Optional[str]:
    if not text:
        return None
    if _SWITCH_TO_TAMIL_AND_ENGLISH_RE.search(text):
        return "Tamil & English"
    if _SWITCH_TO_THANGLISH_RE.search(text):
        return "Thanglish"
    if _SWITCH_TO_TAMIL_RE.search(text):
        return "Tamil"
    if _SWITCH_TO_ENGLISH_RE.search(text):
        return "English"
    return None


def _detect_direct_turn_language(text: str) -> Optional[str]:
    """Detects unmistakable script or Thanglish cues on a single message without history."""
    explicit = _detect_explicit_switch(text)
    if explicit:
        return explicit

    has_tamil_script = bool(_TAMIL_UNICODE_RE.search(text))
    ascii_words = re.findall(r"[a-z]+", text.lower())
    non_brand_ascii = [w for w in ascii_words if w != "asteria"]
    has_thanglish = bool(_THANGLISH_HYPHEN_SUFFIX_RE.search(text)) or any(
        w in _THANGLISH_WORDS for w in ascii_words
    )

    if has_tamil_script and non_brand_ascii:
        return "Tamil & English"
    if has_tamil_script:
        return "Tamil"
    if has_thanglish:
        return "Thanglish"
    if len(ascii_words) >= 2:
        return "English"
    return None


def infer_recent_language(history: Optional[List[Dict[str, Any]]]) -> Optional[str]:
    """Looks backward across recent turns to preserve language continuity on short replies."""
    if not isinstance(history, list):
        return None
    for entry in reversed(history[-8:]):
        if not isinstance(entry, dict):
            continue
        content = str(entry.get("content") or "").strip()
        if not content:
            continue
        detected = _detect_direct_turn_language(content)
        if detected:
            return detected
    return None


def detect_message_language(
    message: str,
    configured_language: Optional[str] = None,
    history: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """
    Infers conversational language focus from the user's message, explicit switch cues,
    character preference hint, and recent turn history:
    returns 'English', 'Tamil', 'Thanglish', or 'Tamil & English'.
    """
    text = message or ""
    direct = _detect_direct_turn_language(text)
    if direct is not None:
        return direct

    lang_hint = (configured_language or "").strip().lower()
    if "both" in lang_hint or "bilingual" in lang_hint or ("tamil" in lang_hint and "english" in lang_hint):
        return "Tamil & English"
    if "thanglish" in lang_hint:
        return "Thanglish"
    if "tamil" in lang_hint:
        return "Tamil"
    if "english" in lang_hint:
        return "English"

    # Under Auto (or unset), preserve language continuity from recent conversation turns for short/emoji acks
    if not lang_hint or lang_hint == "auto":
        recent = infer_recent_language(history)
        if recent:
            return recent

    return "English"


def build_language_guidance(language_mode: str) -> str:
    """Returns concise natural-dialogue instructions tailored to the resolved language mode."""
    if language_mode == "Tamil":
        return (
            "Language mode — Tamil: Respond naturally and completely in warm, conversational Tamil script (தமிழ்), "
            "using everyday spoken clarity rather than stiff textbook prose. Keep only technical terms in English if needed."
        )
    if language_mode == "Thanglish":
        return (
            "Language mode — Thanglish: The user is chatting in Thanglish (Romanized Tamil mixed naturally with English). "
            "Reply naturally in friendly conversational Thanglish using Latin letters only—never formal Tamil script and never "
            "stiff all-English paragraphs—keeping common tech nouns (Python, API, variable, bug) in English."
        )
    if language_mode == "Tamil & English":
        return (
            "Language mode — Tamil & English: The user is blending Tamil script and English. "
            "Reply naturally in matching balanced Tamil-English code-switching that mirrors their phrasing."
        )
    return (
        "Language mode — English: Respond naturally in warm, everyday spoken English with crisp, friendly flow. "
        "If the user switches to Tamil script, Thanglish (Romanized Tamil), or mixed Tamil-English on later turns, follow smoothly."
    )
