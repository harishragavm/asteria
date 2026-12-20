"""
ASTERIA — Conversational AI Service Adapter
Delegates chat requests to Phase 2 ConversationService while preserving
the legacy get_ai_response(message, history) interface.
"""

from typing import Any, Dict, List, Optional

from services.conversation_service import get_conversation_service


def get_ai_response(
    message: str,
    history: Optional[List[Dict[str, Any]]] = None,
    user_id: str = "legacy_adapter",
    conversation_id: Optional[str] = None,
    character_name: Optional[str] = None,
    language: Optional[str] = None,
    personality: Optional[str] = None,
) -> str:
    """Backward-compatible wrapper invoking the modular Hybrid Conversation Engine."""
    res = get_conversation_service().converse(
        user_id=user_id,
        message=message,
        history=history,
        conversation_id=conversation_id,
        character_name=character_name,
        language=language,
        personality=personality,
    )
    return res["reply"]
