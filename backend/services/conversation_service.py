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
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

from services.fallback_manager import FallbackManager, NoAvailableProviderError
from services.llm_providers import LLMResult, ProviderCancelledError, ProviderInvocationError
from services.memory_service import (
    get_memory_fact_items,
    get_recent_messages,
    record_conversation_turn,
)
from services.multilingual_engine import detect_message_language
from services.personality_engine import (
    StreamingMoodParser,
    build_companion_system_prompt,
    parse_reply_and_expression,
)

MAX_MESSAGE_CHARS = 2000
MAX_HISTORY_MESSAGES = 12
DEFAULT_MAX_TOKENS = 520
MAX_IN_MEMORY_SESSIONS = 256
SESSION_TTL_SECONDS = 3600.0


class ConversationValidationError(ValueError):
    """Raised when incoming message or conversation context fails validation."""


class DuplicateConversationRequestError(RuntimeError):
    """Raised when an identical message from the same user/session is already in flight."""


class ConversationContextConflictError(PermissionError):
    """Raised if a user attempts to access a conversation_id owned by another user."""


def build_character_system_prompt(
    character_name: Optional[str] = None,
    personality: Optional[str] = None,
    language_mode: str = "English",
    template_id: Optional[str] = None,
    companion_category: Optional[str] = None,
    user_name: Optional[str] = None,
    memory_facts: Optional[List[str]] = None,
    memory_items: Optional[List[Dict[str, Any]]] = None,
    current_message: Optional[str] = None,
    two_character_mode: bool = False,
) -> str:
    """Builds a natural conversational companion prompt via PersonalityEngine."""
    return build_companion_system_prompt(
        character_name=character_name,
        personality=personality,
        language_mode=language_mode,
        template_id=template_id,
        companion_category=companion_category,
        user_name=user_name,
        memory_facts=memory_facts,
        memory_items=memory_items,
        current_message=current_message,
        two_character_mode=two_character_mode,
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
        character_id: Optional[str] = None,
        memory_owner_id: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        """
        Merges valid session turns cleanly while preventing cross-user and cross-companion leakage.
        When client supplies history, client history takes precedence while verifying ownership of conversation_id.
        """
        memory_scope_id = memory_owner_id or character_id

        def _safe_recent_turns() -> List[Dict[str, str]]:
            if not memory_scope_id:
                return []
            try:
                persisted = get_recent_messages(user_id, memory_scope_id, limit=MAX_HISTORY_MESSAGES)
                return [{"role": m["role"], "content": m["content"]} for m in persisted]
            except Exception as exc:
                print("Memory history retrieval skipped:", type(exc).__name__)
                return []

        if conversation_id:
            with self._lock:
                self._evict_expired_sessions()
                existing = self._sessions.get(conversation_id)
                if existing and existing.get("user_id") != user_id:
                    raise ConversationContextConflictError(
                        "Not authorized to access another user's conversation context."
                    )
                same_companion = bool(existing and existing.get("character_id") == memory_scope_id)
                stored_turns = list(existing.get("turns", [])) if (existing and same_companion) else []
                if client_history:
                    base_turns = client_history
                elif stored_turns:
                    base_turns = stored_turns
                else:
                    base_turns = _safe_recent_turns()
        else:
            if client_history:
                base_turns = list(client_history)
            else:
                base_turns = _safe_recent_turns()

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
        character_id: Optional[str] = None,
        memory_owner_id: Optional[str] = None,
    ) -> None:
        if not conversation_id:
            return
        memory_scope_id = memory_owner_id or character_id
        updated = (turns_with_user + [{"role": "assistant", "content": assistant_reply}])[-MAX_HISTORY_MESSAGES:]
        with self._lock:
            self._evict_expired_sessions()
            self._sessions[conversation_id] = {
                "user_id": user_id,
                "character_id": memory_scope_id,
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

    def clear_character_session(self, user_id: str, character_id: str) -> None:
        """Clears cached RAM conversation sessions belonging to one user's companion or memory scope."""
        if not user_id or not character_id:
            return
        with self._lock:
            to_drop = [
                cid
                for cid, sess in self._sessions.items()
                if sess.get("user_id") == user_id and sess.get("character_id") == character_id
            ]
            for cid in to_drop:
                self._sessions.pop(cid, None)

    def _build_turn_prompt_and_language(
        self,
        user_id: str,
        clean_msg: str,
        turns: List[Dict[str, str]],
        language: Optional[str],
        character_id: Optional[str],
        character_name: Optional[str],
        personality: Optional[str],
        template_id: Optional[str],
        companion_category: Optional[str],
        user_name: Optional[str],
        two_character_mode: bool = False,
        memory_owner_id: Optional[str] = None,
    ) -> Tuple[str, str]:
        """Shared language-detection, tiered memory retrieval, and prompt construction for normal & streaming chat."""
        lang_mode = detect_message_language(
            clean_msg,
            configured_language=language,
            history=turns[:-1],
        )
        memory_scope_id = memory_owner_id or character_id
        memory_items: List[Dict[str, Any]] = []
        if memory_scope_id:
            try:
                memory_items = get_memory_fact_items(user_id, memory_scope_id)
            except Exception as exc:
                print("Memory fact retrieval skipped:", type(exc).__name__)
                memory_items = []
        system_prompt = build_character_system_prompt(
            character_name=character_name,
            personality=personality,
            language_mode=lang_mode,
            template_id=template_id,
            companion_category=companion_category,
            user_name=user_name,
            memory_items=memory_items,
            current_message=clean_msg,
            two_character_mode=two_character_mode,
        )
        return lang_mode, system_prompt

    def converse(
        self,
        user_id: str,
        message: str,
        history: Optional[List[Dict[str, Any]]] = None,
        conversation_id: Optional[str] = None,
        character_name: Optional[str] = None,
        language: Optional[str] = None,
        personality: Optional[str] = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        character_id: Optional[str] = None,
        template_id: Optional[str] = None,
        companion_category: Optional[str] = None,
        user_name: Optional[str] = None,
        two_character_mode: bool = False,
        memory_owner_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        clean_msg = str(message or "").strip()
        if not clean_msg:
            raise ConversationValidationError("Message cannot be empty.")
        if len(clean_msg) > MAX_MESSAGE_CHARS:
            raise ConversationValidationError(f"Message exceeds maximum length of {MAX_MESSAGE_CHARS} characters.")

        memory_scope_id = memory_owner_id or character_id
        normalized_history = normalize_conversation_history(history)
        turns = self._resolve_context_turns(
            user_id,
            conversation_id,
            normalized_history,
            clean_msg,
            character_id=character_id,
            memory_owner_id=memory_scope_id,
        )

        msg_hash = hashlib.sha256(clean_msg.encode("utf-8")).hexdigest()[:16]
        flight_key = (user_id, conversation_id or "__stateless__", msg_hash)

        with self._lock:
            if flight_key in self._in_flight:
                raise DuplicateConversationRequestError(
                    "Identical message request is already processing. Please wait for the response."
                )
            self._in_flight.add(flight_key)

        try:
            lang_mode, system_prompt = self._build_turn_prompt_and_language(
                user_id=user_id,
                clean_msg=clean_msg,
                turns=turns,
                language=language,
                character_id=character_id,
                character_name=character_name,
                personality=personality,
                template_id=template_id,
                companion_category=companion_category,
                user_name=user_name,
                two_character_mode=two_character_mode,
                memory_owner_id=memory_scope_id,
            )
            result: LLMResult = self._fallback_manager.execute_chat(
                messages=turns,
                system_prompt=system_prompt,
                max_tokens=max_tokens,
            )
            clean_reply, expression = parse_reply_and_expression(result.reply)
            diag = self._fallback_manager.get_last_diagnostics()
            self._persist_ephemeral_turn(
                user_id,
                conversation_id,
                turns,
                clean_reply,
                character_id=character_id,
                memory_owner_id=memory_scope_id,
            )
            if memory_scope_id:
                try:
                    record_conversation_turn(
                        user_id=user_id,
                        character_id=memory_scope_id,
                        user_message=clean_msg,
                        assistant_reply=clean_reply,
                        language=lang_mode,
                        expression=expression,
                    )
                except Exception as exc:
                    print("Memory persistence skipped:", type(exc).__name__)
            return {
                "reply": clean_reply,
                "provider": result.provider_id,
                "model": result.model,
                "language": lang_mode,
                "expression": expression,
                "animation_state": expression,
                "latency_ms": result.latency_ms,
                "turn_count": len(turns) + 1,
                "streamed": False,
                "fallback_used": bool(diag.get("fallback_used", False)),
                "fallback_reason": diag.get("fallback_reason"),
            }
        finally:
            with self._lock:
                self._in_flight.discard(flight_key)

    def converse_stream(
        self,
        user_id: str,
        message: str,
        history: Optional[List[Dict[str, Any]]] = None,
        conversation_id: Optional[str] = None,
        character_name: Optional[str] = None,
        language: Optional[str] = None,
        personality: Optional[str] = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        character_id: Optional[str] = None,
        template_id: Optional[str] = None,
        companion_category: Optional[str] = None,
        user_name: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
        two_character_mode: bool = False,
        memory_owner_id: Optional[str] = None,
    ) -> Iterator[Dict[str, Any]]:
        """
        Streams an incrementally filtered companion reply through FallbackManager while
        preserving in-flight duplicate guards, cross-chunk mood stripping, and atomic memory writes.
        """
        clean_msg = str(message or "").strip()
        if not clean_msg:
            raise ConversationValidationError("Message cannot be empty.")
        if len(clean_msg) > MAX_MESSAGE_CHARS:
            raise ConversationValidationError(f"Message exceeds maximum length of {MAX_MESSAGE_CHARS} characters.")

        memory_scope_id = memory_owner_id or character_id
        normalized_history = normalize_conversation_history(history)
        turns = self._resolve_context_turns(
            user_id,
            conversation_id,
            normalized_history,
            clean_msg,
            character_id=character_id,
            memory_owner_id=memory_scope_id,
        )

        msg_hash = hashlib.sha256(clean_msg.encode("utf-8")).hexdigest()[:16]
        flight_key = (user_id, conversation_id or "__stateless__", msg_hash)

        with self._lock:
            if flight_key in self._in_flight:
                raise DuplicateConversationRequestError(
                    "Identical message request is already processing. Please wait for the response."
                )
            self._in_flight.add(flight_key)

        try:
            lang_mode, system_prompt = self._build_turn_prompt_and_language(
                user_id=user_id,
                clean_msg=clean_msg,
                turns=turns,
                language=language,
                character_id=character_id,
                character_name=character_name,
                personality=personality,
                template_id=template_id,
                companion_category=companion_category,
                user_name=user_name,
                two_character_mode=two_character_mode,
                memory_owner_id=memory_scope_id,
            )

            yield {
                "type": "start",
                "conversation_id": conversation_id,
                "language": lang_mode,
                "turn_count": len(turns) + 1,
            }

            mood_parser = StreamingMoodParser()
            final_meta: Optional[Dict[str, Any]] = None

            for evt in self._fallback_manager.execute_chat_stream(
                messages=turns,
                system_prompt=system_prompt,
                max_tokens=max_tokens,
                cancel_event=cancel_event,
            ):
                if cancel_event is not None and cancel_event.is_set():
                    raise ProviderCancelledError("Client cancelled stream.")

                if evt.get("type") == "chunk":
                    visible_delta = mood_parser.feed(str(evt.get("text") or ""))
                    if visible_delta:
                        yield {
                            "type": "delta",
                            "text": visible_delta,
                            "provider": evt.get("provider"),
                            "model": evt.get("model"),
                        }
                elif evt.get("type") == "complete":
                    final_meta = evt

            trailing_delta, clean_reply, expression = mood_parser.finalize()
            if trailing_delta:
                yield {
                    "type": "delta",
                    "text": trailing_delta,
                    "provider": final_meta.get("provider") if final_meta else None,
                    "model": final_meta.get("model") if final_meta else None,
                }

            if not clean_reply:
                raise ProviderInvocationError(
                    "AI provider returned an empty response.",
                    failure_kind="service_unavailable",
                    provider_id=str((final_meta or {}).get("provider") or "unknown"),
                )

            self._persist_ephemeral_turn(
                user_id,
                conversation_id,
                turns,
                clean_reply,
                character_id=character_id,
                memory_owner_id=memory_scope_id,
            )
            if memory_scope_id:
                try:
                    record_conversation_turn(
                        user_id=user_id,
                        character_id=memory_scope_id,
                        user_message=clean_msg,
                        assistant_reply=clean_reply,
                        language=lang_mode,
                        expression=expression,
                    )
                except Exception as exc:
                    print("Streaming memory persistence skipped:", type(exc).__name__)

            meta = final_meta or {}
            yield {
                "type": "done",
                "reply": clean_reply,
                "provider": meta.get("provider"),
                "model": meta.get("model"),
                "language": lang_mode,
                "expression": expression,
                "animation_state": expression,
                "latency_ms": meta.get("latency_ms", 0),
                "turn_count": len(turns) + 1,
                "streamed": True,
                "fallback_used": bool(meta.get("fallback_used", False)),
                "fallback_reason": meta.get("fallback_reason"),
            }
        finally:
            with self._lock:
                self._in_flight.discard(flight_key)


_DEFAULT_SERVICE = ConversationService()


def get_conversation_service() -> ConversationService:
    return _DEFAULT_SERVICE
