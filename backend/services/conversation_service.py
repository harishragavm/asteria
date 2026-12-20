"""
ASTERIA — Phase 2: Hybrid Conversation Engine & Context Service
Orchestrates character-aware Tamil/English/bilingual conversations with:
- Context normalization, bounded turn limits, and strict per-user isolation
- Concurrent duplicate-submission prevention (in-flight request guard)
- Ephemeral in-memory session context (no persistent private conversation logs on disk)
- Controlled multi-provider fallback via FallbackManager
"""

from collections import OrderedDict
import hashlib
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from services.fallback_manager import FallbackManager, NoAvailableProviderError
from services.llm_providers import LLMResult, ProviderInvocationError

MAX_MESSAGE_CHARS = 2000
MAX_HISTORY_MESSAGES = 12
MAX_IN_MEMORY_SESSIONS = 256
SESSION_TTL_SECONDS = 3600.0

_TAMIL_UNICODE_RE = re.compile(r"[\u0B80-\u0BFF]")
_THANGLISH_HYPHEN_SUFFIX_RE = re.compile(
    r"\b[a-z]{2,}-(?:la|le|ah|aa|ku|kku|oda|ode|nu|um|da|pa|nga)\b",
    re.IGNORECASE,
)
_THANGLISH_WORDS = frozenset(
    {
        "vanakkam", "epdi", "eppadi", "iruka", "irukke", "irukinga", "irukkeenga", "iruken",
        "irukku", "iruku", "enakku", "unakku", "namakku", "avanga", "ivanga", "nalla",
        "illa", "illai", "ille", "panna", "pannanum", "pannunga", "pannu", "pannalam",
        "panniten", "kathukudunga", "kathukanum", "karpom", "irundhu", "irunthu", "sollunga",
        "sollu", "theriyum", "theriyala", "theriyadhu", "venum", "vendaam", "vendam",
        "machan", "machi", "nanba", "inga", "anga", "enna", "ethu", "eppo", "enga", "yaaru",
        "romba", "konjam", "kooda", "appo", "apram", "apro", "sari", "seri", "aama", "aamaa",
        "vaanga", "ponga", "saptingala", "saaptingala", "padikanum", "kudunga", "paaru",
        "parunga", "oda", "kitta", "thaan", "dhaan", "neenga", "naan", "unga", "namma",
        "ippo", "ippadi", "oru", "vechu", "vachu", "thanga", "thaanga", "idhu", "adhu",
        "vandhu", "vanthu", "ellam", "ellaam", "ennoda", "unnoda", "mela", "keezha",
    }
)


class ConversationValidationError(ValueError):
    """Raised when incoming message or conversation context fails validation."""


class DuplicateConversationRequestError(RuntimeError):
    """Raised when an identical message from the same user/session is already in flight."""


class ConversationContextConflictError(PermissionError):
    """Raised if a user attempts to access a conversation_id owned by another user."""


def detect_message_language(message: str, configured_language: Optional[str] = None) -> str:
    """
    Infers conversational language focus from the user's message and character hint:
    returns 'English', 'Tamil', 'Thanglish', or 'Tamil & English'.
    """
    text = message or ""
    has_tamil_script = bool(_TAMIL_UNICODE_RE.search(text))
    ascii_words = re.findall(r"[a-z]+", text.lower())
    non_brand_ascii = [w for w in ascii_words if w != "asteria"]
    has_thanglish = bool(_THANGLISH_HYPHEN_SUFFIX_RE.search(text)) or any(
        w in _THANGLISH_WORDS for w in ascii_words
    )
    lang_hint = (configured_language or "").strip().lower()

    if has_tamil_script and len(non_brand_ascii) > 0:
        return "Tamil & English"
    if has_tamil_script:
        return "Tamil"
    if has_thanglish:
        return "Thanglish"

    # When the latest message is clearly multi-word English, follow the user's latest turn
    if len(ascii_words) >= 2:
        return "English"

    if "both" in lang_hint or "bilingual" in lang_hint or ("tamil" in lang_hint and "english" in lang_hint):
        return "Tamil & English"
    if "thanglish" in lang_hint:
        return "Thanglish"
    if "tamil" in lang_hint:
        return "Tamil"
    return "English"


def build_character_system_prompt(
    character_name: Optional[str] = None,
    personality: Optional[str] = None,
    language_mode: str = "English",
) -> str:
    """Builds a natural conversational companion prompt supporting Tamil, English, Thanglish, and bilingual dialogue."""
    persona_name = (character_name or "ASTERIA").strip() or "ASTERIA"
    persona_style = (personality or "Warm, natural, thoughtful conversational companion").strip()

    if language_mode == "Tamil":
        lang_instruction = (
            "The user wrote in Tamil script. Respond naturally and completely in fluent conversational Tamil (Tamil script), "
            "avoiding unnecessary switching into English unless technical terms require it."
        )
    elif language_mode == "Thanglish":
        lang_instruction = (
            "The user is conversing in Thanglish (Tamil written with English/Latin letters mixed with English). "
            "Reply naturally in friendly conversational Thanglish (Romanized Tamil mixed with natural English), "
            "avoiding formal Tamil script or stiff all-English paragraphs, while keeping technical terms such as "
            "Python, variable, function, loop, or API in English."
        )
    elif language_mode == "Tamil & English":
        lang_instruction = (
            "The user is mixing Tamil script and English. Reply naturally in matching Tamil-English mixed style, "
            "following the latest message phrasing seamlessly."
        )
    else:
        lang_instruction = (
            "Respond naturally in clear, warm English. If the user later switches to Tamil script, Thanglish "
            "(Romanized Tamil), or mixed Tamil-English, adapt naturally to match the latest message."
        )

    return (
        f"You are {persona_name}, a realistic digital human companion on the ASTERIA conversational platform. "
        f"Your personality is: {persona_style}. "
        f"{lang_instruction} "
        "Keep replies conversational, helpful, respectful, context-aware, and concise for dialogue. "
        "Do not act like a language-learning textbook tutor unless asked."
    )


def normalize_conversation_history(
    raw_history: Optional[List[Dict[str, Any]]],
    max_turns: int = MAX_HISTORY_MESSAGES,
) -> List[Dict[str, str]]:
    """Validates, sanitizes, preserves order, and bounds message history."""
    if not raw_history:
        return []
    if not isinstance(raw_history, list):
        raise ConversationValidationError("Conversation history must be a list of messages.")

    cleaned: List[Dict[str, str]] = []
    for entry in raw_history:
        if not isinstance(entry, dict):
            raise ConversationValidationError("Each history entry must be an object with role and content.")
        role = str(entry.get("role") or "").strip().lower()
        content = str(entry.get("content") or "").strip()
        if role not in ("user", "assistant"):
            raise ConversationValidationError(f"Invalid message role '{role}'. Must be 'user' or 'assistant'.")
        if not content:
            continue
        cleaned.append({"role": role, "content": content[:MAX_MESSAGE_CHARS]})

    return cleaned[-max_turns:]


class ConversationService:
    """
    Coordinates user-isolated ephemeral conversation turns, duplicate prevention,
    language-aware prompting, and FallbackManager provider routing.
    """

    def __init__(self, fallback_manager: Optional[FallbackManager] = None):
        self._fallback_manager = fallback_manager or FallbackManager()
        self._lock = threading.Lock()
        # Ephemeral RAM-only session store keyed by conversation_id -> {user_id, turns, updated_at}
        self._sessions: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        # Active in-flight request keys: (user_id, conv_scope, msg_hash)
        self._in_flight: set = set()

    def get_fallback_manager(self) -> FallbackManager:
        return self._fallback_manager

    def set_fallback_manager(self, manager: FallbackManager) -> None:
        self._fallback_manager = manager

    def _evict_expired_sessions(self) -> None:
        now = time.monotonic()
        stale_keys = [
            cid for cid, sess in self._sessions.items() if (now - float(sess.get("updated_at", 0.0))) > SESSION_TTL_SECONDS
        ]
        for k in stale_keys:
            self._sessions.pop(k, None)
        while len(self._sessions) > MAX_IN_MEMORY_SESSIONS:
            self._sessions.popitem(last=False)

    def _resolve_context_turns(
        self,
        user_id: str,
        conversation_id: Optional[str],
        client_history: List[Dict[str, str]],
        clean_message: str,
    ) -> List[Dict[str, str]]:
        """
        Merges valid session turns cleanly while preventing cross-user session leakage.
        When client supplies history, client history takes precedence while verifying ownership of conversation_id.
        """
        if conversation_id:
            with self._lock:
                self._evict_expired_sessions()
                existing = self._sessions.get(conversation_id)
                if existing and existing.get("user_id") != user_id:
                    raise ConversationContextConflictError(
                        "Not authorized to access another user's conversation context."
                    )
                base_turns = client_history if client_history else list(existing.get("turns", []) if existing else [])
        else:
            base_turns = list(client_history)

        # Avoid duplicating final user turn if caller already appended clean_message into history[-1]
        if base_turns and base_turns[-1]["role"] == "user" and base_turns[-1]["content"] == clean_message:
            return base_turns[-MAX_HISTORY_MESSAGES:]
        return (base_turns + [{"role": "user", "content": clean_message}])[-MAX_HISTORY_MESSAGES:]

    def _persist_ephemeral_turn(
        self,
        user_id: str,
        conversation_id: Optional[str],
        turns_with_user: List[Dict[str, str]],
        assistant_reply: str,
    ) -> None:
        if not conversation_id:
            return
        updated = (turns_with_user + [{"role": "assistant", "content": assistant_reply}])[-MAX_HISTORY_MESSAGES:]
        with self._lock:
            self._evict_expired_sessions()
            self._sessions[conversation_id] = {
                "user_id": user_id,
                "turns": updated,
                "updated_at": time.monotonic(),
            }
            self._sessions.move_to_end(conversation_id)

    def get_session_turns_for_user(self, user_id: str, conversation_id: str) -> List[Dict[str, str]]:
        """Returns ephemeral turns only if conversation_id belongs to user_id."""
        with self._lock:
            self._evict_expired_sessions()
            sess = self._sessions.get(conversation_id)
            if not sess:
                return []
            if sess.get("user_id") != user_id:
                raise ConversationContextConflictError("Not authorized to view another user's conversation context.")
            return list(sess.get("turns", []))

    def converse(
        self,
        user_id: str,
        message: str,
        history: Optional[List[Dict[str, Any]]] = None,
        conversation_id: Optional[str] = None,
        character_name: Optional[str] = None,
        language: Optional[str] = None,
        personality: Optional[str] = None,
        max_tokens: int = 300,
    ) -> Dict[str, Any]:
        clean_msg = str(message or "").strip()
        if not clean_msg:
            raise ConversationValidationError("Message cannot be empty.")
        if len(clean_msg) > MAX_MESSAGE_CHARS:
            raise ConversationValidationError(f"Message exceeds maximum length of {MAX_MESSAGE_CHARS} characters.")

        normalized_history = normalize_conversation_history(history)
        turns = self._resolve_context_turns(user_id, conversation_id, normalized_history, clean_msg)

        msg_hash = hashlib.sha256(clean_msg.encode("utf-8")).hexdigest()[:16]
        flight_key = (user_id, conversation_id or "__stateless__", msg_hash)

        with self._lock:
            if flight_key in self._in_flight:
                raise DuplicateConversationRequestError(
                    "Identical message request is already processing. Please wait for the response."
                )
            self._in_flight.add(flight_key)

        try:
            lang_mode = detect_message_language(clean_msg, configured_language=language)
            system_prompt = build_character_system_prompt(
                character_name=character_name,
                personality=personality,
                language_mode=lang_mode,
            )
            result: LLMResult = self._fallback_manager.execute_chat(
                messages=turns,
                system_prompt=system_prompt,
                max_tokens=max_tokens,
            )
            self._persist_ephemeral_turn(user_id, conversation_id, turns, result.reply)
            return {
                "reply": result.reply,
                "provider": result.provider_id,
                "model": result.model,
                "language": lang_mode,
                "latency_ms": result.latency_ms,
                "turn_count": len(turns) + 1,
            }
        finally:
            with self._lock:
                self._in_flight.discard(flight_key)


_DEFAULT_SERVICE = ConversationService()


def get_conversation_service() -> ConversationService:
    return _DEFAULT_SERVICE
