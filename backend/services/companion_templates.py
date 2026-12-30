"""
ASTERIA — Phase 2 Step 2: Shared Predefined 2D Companion Templates Catalog.
Immutable, server-controlled visual and personality templates shared across all users.
Users create their own personalized character records referencing these template IDs
without duplicating shared static image assets or mutating this catalog.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


SUPPORTED_ANIMATION_STATES: Tuple[str, ...] = (
    "idle",
    "speaking",
    "happy",
    "sad",
    "surprised",
)


@dataclass(frozen=True)
class CompanionVoiceProfile:
    """Immutable voice identity attached to a predefined companion template."""

    voice_id: str
    gender_hint: str
    tone: str
    style: str
    speaking_rate: float
    pitch_bias: float
    locale_priority: Tuple[str, ...]
    preferred_speaker_hint: str

    def to_dict(self) -> Dict[str, Any]:
        """Returns a fresh copy safe for JSON serialization without exposing internal paths."""
        return {
            "voice_id": self.voice_id,
            "gender_hint": self.gender_hint,
            "tone": self.tone,
            "style": self.style,
            "speaking_rate": self.speaking_rate,
            "pitch_bias": self.pitch_bias,
            "locale_priority": list(self.locale_priority),
            "preferred_speaker_hint": self.preferred_speaker_hint,
        }


_DEFAULT_VOICE_PROFILE = CompanionVoiceProfile(
    voice_id="asteria_default_companion",
    gender_hint="neutral",
    tone="warm, clear, conversational",
    style="friendly companion",
    speaking_rate=1.0,
    pitch_bias=1.0,
    locale_priority=("ta-IN", "en-IN", "en-US"),
    preferred_speaker_hint="balanced_neutral",
)


@dataclass(frozen=True)
class CompanionTemplate:
    """Immutable definition for a predefined ASTERIA 2D companion template."""

    template_id: str
    label: str
    category: str
    image_url: str
    default_personality: str
    description: str
    voice_profile: CompanionVoiceProfile
    supported_animation_states: Tuple[str, ...] = SUPPORTED_ANIMATION_STATES

    def to_dict(self) -> Dict[str, Any]:
        """Returns a clean public JSON-serializable copy without filesystem paths."""
        return {
            "template_id": self.template_id,
            "label": self.label,
            "category": self.category,
            "image_url": self.image_url,
            "default_personality": self.default_personality,
            "description": self.description,
            "voice_profile": self.voice_profile.to_dict(),
            "supported_animation_states": list(self.supported_animation_states),
        }


_COMPANION_TEMPLATES: Tuple[CompanionTemplate, ...] = (
    CompanionTemplate(
        template_id="male_friend",
        label="Male Friend",
        category="anime",
        image_url="/companions/male_friend.png",
        default_personality="Friendly, funny, and supportive.",
        description="An easygoing best-buddy companion who keeps conversations warm, humorous, and encouraging.",
        voice_profile=CompanionVoiceProfile(
            voice_id="asteria_male_friend",
            gender_hint="male",
            tone="warm, friendly, expressive",
            style="casual supportive buddy",
            speaking_rate=1.0,
            pitch_bias=0.95,
            locale_priority=("ta-IN", "en-IN", "en-US"),
            preferred_speaker_hint="warm_male",
        ),
    ),
    CompanionTemplate(
        template_id="female_friend",
        label="Female Friend",
        category="anime",
        image_url="/companions/female_friend.png",
        default_personality="Caring, cheerful, and empathetic.",
        description="A thoughtful, upbeat companion who listens attentively and brings bright, supportive energy.",
        voice_profile=CompanionVoiceProfile(
            voice_id="asteria_female_friend",
            gender_hint="female",
            tone="caring, cheerful, warm",
            style="empathetic close friend",
            speaking_rate=1.02,
            pitch_bias=1.06,
            locale_priority=("ta-IN", "en-IN", "en-US"),
            preferred_speaker_hint="cheerful_female",
        ),
    ),
    CompanionTemplate(
        template_id="kid_friend",
        label="Kid Friend",
        category="chibi",
        image_url="/companions/kid_friend.png",
        default_personality="Playful, curious, and energetic.",
        description="A spirited young companion full of curiosity, lighthearted banter, and lively reactions.",
        voice_profile=CompanionVoiceProfile(
            voice_id="asteria_kid_friend",
            gender_hint="youthful",
            tone="youthful, playful, age-appropriate",
            style="curious energetic companion",
            speaking_rate=1.08,
            pitch_bias=1.18,
            locale_priority=("en-IN", "ta-IN", "en-US"),
            preferred_speaker_hint="youthful_bright",
        ),
    ),
    CompanionTemplate(
        template_id="dog_friend",
        label="Dog Friend",
        category="pet",
        image_url="/companions/dog_friend.png",
        default_personality="Loyal, excited, and lovable.",
        description="An affectionate virtual puppy companion always happy to greet you and cheer up your day.",
        voice_profile=CompanionVoiceProfile(
            voice_id="asteria_dog_friend",
            gender_hint="character",
            tone="bright, expressive, energetic",
            style="loyal upbeat companion",
            speaking_rate=1.06,
            pitch_bias=1.12,
            locale_priority=("en-IN", "ta-IN", "en-US"),
            preferred_speaker_hint="bright_energetic",
        ),
    ),
    CompanionTemplate(
        template_id="cat_friend",
        label="Cat Friend",
        category="pet",
        image_url="/companions/cat_friend.png",
        default_personality="Calm, clever, and mischievous.",
        description="A witty, composed feline companion with subtle charm, playful teasing, and calm presence.",
        voice_profile=CompanionVoiceProfile(
            voice_id="asteria_cat_friend",
            gender_hint="character",
            tone="calm, composed, playful",
            style="witty dry-humor companion",
            speaking_rate=0.95,
            pitch_bias=0.98,
            locale_priority=("en-IN", "ta-IN", "en-US"),
            preferred_speaker_hint="calm_composed",
        ),
    ),
)

_TEMPLATES_BY_ID: Dict[str, CompanionTemplate] = {
    tpl.template_id: tpl for tpl in _COMPANION_TEMPLATES
}

COMPANION_TEMPLATE_IDS: Tuple[str, ...] = tuple(tpl.template_id for tpl in _COMPANION_TEMPLATES)

TEMPLATE_COMPANION_CATEGORY_MAP: Dict[str, str] = {
    "male_friend": "male",
    "female_friend": "female",
    "kid_friend": "kid",
    "dog_friend": "dog",
    "cat_friend": "cat",
}

_CATEGORY_TO_TEMPLATE_ID: Dict[str, str] = {
    category: template_id for template_id, category in TEMPLATE_COMPANION_CATEGORY_MAP.items()
}


def get_template_companion_category(template_id: str) -> Optional[str]:
    """Returns the canonical companion_category ('male', 'female', 'kid', 'dog', 'cat') for a template_id."""
    if not isinstance(template_id, str):
        return None
    return TEMPLATE_COMPANION_CATEGORY_MAP.get(template_id.strip().lower())


def resolve_companion_voice_profile(
    template_id: Optional[str] = None,
    companion_category: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Resolves the immutable server voice profile strictly from template_id (or legacy category).
    Never depends on custom companion name, user language, or LLM provider selection.
    """
    if isinstance(template_id, str) and template_id.strip():
        tpl = _TEMPLATES_BY_ID.get(template_id.strip().lower())
        if tpl is not None:
            return tpl.voice_profile.to_dict()

    if isinstance(companion_category, str) and companion_category.strip():
        mapped_tpl_id = _CATEGORY_TO_TEMPLATE_ID.get(companion_category.strip().lower())
        if mapped_tpl_id and mapped_tpl_id in _TEMPLATES_BY_ID:
            return _TEMPLATES_BY_ID[mapped_tpl_id].voice_profile.to_dict()

    return _DEFAULT_VOICE_PROFILE.to_dict()


def get_companion_templates() -> List[Dict[str, Any]]:
    """Returns fresh copies of all predefined companion templates in canonical order."""
    return [tpl.to_dict() for tpl in _COMPANION_TEMPLATES]


def get_companion_template(template_id: str) -> Optional[Dict[str, Any]]:
    """Looks up a single predefined companion template by stable template_id."""
    if not isinstance(template_id, str):
        return None
    tpl = _TEMPLATES_BY_ID.get(template_id.strip().lower())
    return tpl.to_dict() if tpl else None
