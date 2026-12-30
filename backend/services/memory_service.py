"""
ASTERIA — Phase 4.3 & Step 2B.2: Tiered Intelligent Companion Memory Service
Stores user-and-companion-isolated conversation history and structured companion memory
in SQLite (backend/storage/asteria.db by default), with:
- Idempotent ALTER TABLE schema migration preserving all legacy rows & IDs
- Conservative pre-persistence sensitive information filtering (never logs rejected content)
- Dual memory tiers: durable 'long_term' facts & TTL-expiring 'short_term' context (48h..7d)
- Canonical semantic keys supporting clean updates, corrections, and targeted negations
- Per-(user_id, character_id) bounded lock pool so unrelated companion writes stay concurrent
"""

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from services import storage_service
from services.config import is_postgres_configured
from services.database import pg_connection, pg_transaction

MAX_STORED_MESSAGES_PER_COMPANION = 40
MAX_HYDRATED_HISTORY_MESSAGES = 12
MAX_FACTS_PER_COMPANION = 12
MAX_MESSAGE_CHARS = 2000
MAX_FACT_CHARS = 160

SHORT_TERM_DEFAULT_TTL_SECONDS = 48 * 3600
SHORT_TERM_EXTENDED_TTL_SECONDS = 5 * 24 * 3600
SHORT_TERM_MAX_TTL_SECONDS = 7 * 24 * 3600

VALID_TIERS = frozenset({"long_term", "short_term"})
VALID_CATEGORIES = frozenset(
    {"identity", "preference", "study_work", "goal_activity", "communication", "temporary_context"}
)
VALID_SOURCES = frozenset({"extracted", "user_edited"})
VALID_MEMORY_OWNER_TYPES = frozenset({"saved_companion", "two_character"})
TWO_CHARACTER_MEMORY_OWNER_TYPE = "two_character"
SAVED_COMPANION_MEMORY_OWNER_TYPE = "saved_companion"
TWO_CHARACTER_MEMORY_PREFIX = "__two_character__:"


def resolve_memory_owner_type(
    scope_id: Optional[str],
    memory_owner_type: Optional[str] = None,
) -> str:
    """Derives canonical memory_owner_type while preserving backward compatibility."""
    if isinstance(scope_id, str) and scope_id.strip().lower().startswith("__two_character__"):
        return TWO_CHARACTER_MEMORY_OWNER_TYPE
    if isinstance(memory_owner_type, str) and memory_owner_type in VALID_MEMORY_OWNER_TYPES:
        return memory_owner_type
    return SAVED_COMPANION_MEMORY_OWNER_TYPE

# Optional explicit override path (used by isolated memory tests); otherwise tracks storage_service dir.
DB_PATH: Optional[Path] = None

_INIT_LOCK = threading.Lock()
_INITIALIZED_PATHS: set = set()

_SCOPE_POOL_LOCK = threading.Lock()
_SCOPE_LOCKS: "OrderedDict[Tuple[str, str], threading.RLock]" = OrderedDict()
_MAX_SCOPE_LOCKS = 512

# ------------------------------------------------------------------------------
# Sensitive Information Blocklist Rules (Conservative Defense-in-Depth)
# ------------------------------------------------------------------------------
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_LONG_DIGITS_RE = re.compile(r"(?<!\d)(?:\+?\d[\d\s().-]{5,}\d|\d{7,})(?!\d)")
_URL_RE = re.compile(r"(?:https?://|www\.)", re.IGNORECASE)
_STREET_ADDR_RE = re.compile(
    r"(?:\b(?:street|st\.?|road|rd\.?|avenue|ave\.?|lane|ln\.?|nagar|colony|apartments?|apt\.?|flat\s*no|door\s*no|house\s*no|plot\s*no|pin\s*code|pincode|zip\s*code|postal\s*code|sector\s+\d+|phase\s+\d+)\b|(?:^|\s)(?:no\.?\s*\d{1,4}|\#\s*\d{1,4})\b)",
    re.IGNORECASE,
)
_FINANCIAL_ID_SECRET_RE = re.compile(
    r"\b(?:aadhaar|aadhar|pan\s*card|pan\s*no|pan\s*number|passport|ssn|social\s*security|bank\s*account|account\s*no|account\s*number|ifsc|iban|swift\s*code|credit\s*card|debit\s*card|card\s*number|cvv|upi|gpay|phonepe|paytm|salary|income|net\s*worth|tax\s*id|password|passcode|otp|one[\s-]time\s*password|pin\s*number|api[\s_-]*key|secret\s*key|bearer\s*token)\b",
    re.IGNORECASE,
)
_MEDICAL_RE = re.compile(
    r"\b(?:depression|depressed|bipolar|schizophren\w*|adhd|autism|autistic|ptsd|ocd|anxiety\s*disorder|panic\s*attack|therapy|therapist|psychiatrist|counseling|counselling|diagnos\w*|prescription|medication|medicine|tablet|insulin|diabetes|diabetic|asthma|cancer|tumor|surgery|hospitalized|suicid\w*|self[\s-]*harm|medical\s*condition|blood\s*pressure|hypertension)\b",
    re.IGNORECASE,
)
_RELIGION_POLITICS_RE = re.compile(
    r"\b(?:hindu|hinduism|muslim|islam|islamic|christian|christianity|catholic|protestant|sikh|buddhist|jewish|atheist|caste|religion|religious|bjp|congress|dmk|aiadmk|tvk|pmk|bjd|aap|democrat|republican|communist|marxist|socialist|vote\s*for|voted\s*for|political\s*party|election\s*candidate)\b",
    re.IGNORECASE,
)
_INFERRED_PSYCH_TRAIT_RE = re.compile(
    r"\b(?:introvert|extrovert|neurotic|narcissist|toxic\s*person|mentally\s*ill|unstable\s*person|insecure\s*person|emotionally\s*broken|lazy\s*person)\b",
    re.IGNORECASE,
)

# ------------------------------------------------------------------------------
# Extraction & Correction Patterns
# ------------------------------------------------------------------------------
_STOP_CALLING_NAME_RE = re.compile(
    r"\b(?:stop\s+calling\s+me|don'?t\s+call\s+me|do\s+not\s+call\s+me)\b",
    re.IGNORECASE,
)
_NAME_FACT_RE = re.compile(
    r"\b(?:call me|my name is|i'?m called)\s+([A-Za-z][A-Za-z\s'-]{1,28}?)(?=[.,!?\n]|$|\s+(?:and|but|so)\b)",
    re.IGNORECASE,
)
_COMM_PREF_RE = re.compile(
    r"\b(?:(?:always\s+)?(?:speak|talk|reply|respond|chat)\s+(?:to\s+me\s+)?in\s+(tamil|english|thanglish)|(?:tamil|english|thanglish)[\s-]+la\s+(?:pesu|pesunga|sollu)|keep\s+replies\s+(short|brief|concise))\b",
    re.IGNORECASE,
)
_FAVORITE_SLOT_RE = re.compile(
    r"\b(?:actually[,\s]+)?my\s+favou?rite\s+(sport|game|food|dish|drink|beverage|colo[u]?r|movie|film|music|song|subject|language|book|hobby|animal|season)\s+is\s+([^,!?\n]{2,50}?)(?=\.(?:\s|$)|[,!?\n]|$|\s+(?:and|but|so|because|though)\b)",
    re.IGNORECASE,
)
_NEGATION_PREF_RE = re.compile(
    r"\b(?:i\s+(?:don'?t|do\s+not)\s+like|i\s+no\s+longer\s+like|i\s+stopped\s+liking|i\s+hate|i\s+dislike)\s+([^,!?\n]{2,50}?)(?:\s+anymore)?(?=\.(?:\s|$)|[,!?\n]|$)",
    re.IGNORECASE,
)
_TAMIL_NEGATION_PREF_RE = re.compile(
    r"\benakku\s+([a-zA-Z0-9\s'-]{2,40}?)\s+(?:romba\s+)?(?:pidikkadhu|pidikadhu|pidikkala|pidikala|venam|vendaam)\b",
    re.IGNORECASE,
)
_LIKE_PREF_RE = re.compile(
    r"\b(?:i\s+(?:really\s+)?(?:love|like|enjoy))\s+([^,!?\n]{2,50}?)(?=\.(?:\s|$)|[,!?\n]|$|\s+(?:and|but|because)\b)",
    re.IGNORECASE,
)
_TAMIL_LIKE_FACT_RE = re.compile(
    r"\benakku\s+([a-zA-Z0-9\s'-]{2,40}?)\s+(?:romba\s+)?pidikkum\b",
    re.IGNORECASE,
)
_STUDY_WORK_RE = re.compile(
    r"\b(?:i\s+(study|am\s+studying|work\s+as|am\s+working\s+as|am\s+learning|am\s+from|live\s+in))\s+([^,!?\n]{2,55}?)(?=\.(?:\s|$)|[,!?\n]|$|\s+(?:and|but|right\s+now)\b)",
    re.IGNORECASE,
)
_GOAL_RE = re.compile(
    r"\b(?:my\s+goal\s+is\s+(?:to\s+)?|i\s+(?:am\s+preparing\s+for|want\s+to\s+(?:become|learn|improve|build))\s+)([^,!?\n]{3,60}?)(?=\.(?:\s|$)|[,!?\n]|$)",
    re.IGNORECASE,
)

# Short-term completion / temporary context patterns
_ASSIGNMENT_DONE_RE = re.compile(
    r"\b(?:assignment\s+(?:mudichiten|mudinjidhu|done|finished|submitted|completed)|(?:finished|submitted|completed)\s+(?:my|the)\s+assignment)\b",
    re.IGNORECASE,
)
_ASSIGNMENT_ACTIVE_RE = re.compile(
    r"\b(?:assignment\s+(?:submit\s+pannanum|iruku|pending|due|work)|(?:have|working\s+on|doing)\s+(?:an?\s+|my\s+)?assignment(?:\s+[^.!?\n]{0,35})?)\b",
    re.IGNORECASE,
)
_EXAM_DONE_RE = re.compile(
    r"\b(?:exams?\s+(?:mudinjidhu|mudichiten|over|done|finished)|finished\s+(?:my|the)\s+exams?)\b",
    re.IGNORECASE,
)
_EXAM_ACTIVE_RE = re.compile(
    r"\b(?:(?:upcoming|tomorrow|next\s+week)\s+exams?|exams?\s+(?:tomorrow|next\s+week|iruku|varudhu)|preparing\s+for\s+(?:my|the)\s+(?:exams?|tests?))\b",
    re.IGNORECASE,
)
_TEMP_STATE_RE = re.compile(
    r"\b(?:(?:innaiku\s+|today\s+|romba\s+|feeling\s+|i\s+am\s+|i'?m\s+)?(?:college\s+la\s+(?:romba\s+)?)?(?:tired(?:\s+ah\s+iruku)?|exhausted|sleepy|stressed\s+with\s+work|busy\s+today|heavy\s+workload))\b",
    re.IGNORECASE,
)
_TEMP_CLEAR_STATE_RE = re.compile(
    r"\b(?:feeling\s+(?:better|refreshed|energetic)\s+now|rested\s+well)\b",
    re.IGNORECASE,
)

_DISALLOWED_NAME_WORDS = frozenset(
    {"not", "sure", "tired", "happy", "sad", "fine", "good", "here", "ready", "sorry", "sick", "busy"}
)
_NON_GOAL_SHORT_TEMP_WORDS = ("exam", "test", "assignment", "homework")


@dataclass(frozen=True)
class MemoryMutation:
    op: str  # "upsert" | "delete" | "delete_matching_value"
    fact_key: str
    fact_text: str = ""
    tier: str = "long_term"
    category: str = "preference"
    expires_at: Optional[float] = None


def _resolve_db_path() -> Path:
    if DB_PATH is not None:
        return Path(DB_PATH)
    if storage_service.CHARACTERS_FILE.parent.resolve() != storage_service.STORAGE_DIR.resolve():
        return storage_service.CHARACTERS_FILE.parent / "asteria_memory.db"
    return storage_service.STORAGE_DIR / "asteria.db"


def _get_scope_lock(user_id: str, character_id: str) -> threading.RLock:
    """Returns a bounded per-(user_id, character_id) RLock so unrelated companions do not block."""
    scope_key = (str(user_id), str(character_id))
    with _SCOPE_POOL_LOCK:
        lock = _SCOPE_LOCKS.get(scope_key)
        if lock is not None:
            _SCOPE_LOCKS.move_to_end(scope_key)
            return lock

        lock = threading.RLock()
        _SCOPE_LOCKS[scope_key] = lock

        if len(_SCOPE_LOCKS) > _MAX_SCOPE_LOCKS:
            for old_key in list(_SCOPE_LOCKS.keys()):
                if old_key == scope_key:
                    continue
                candidate = _SCOPE_LOCKS[old_key]
                if candidate.acquire(blocking=False):
                    candidate.release()
                    _SCOPE_LOCKS.pop(old_key, None)
                    if len(_SCOPE_LOCKS) <= _MAX_SCOPE_LOCKS:
                        break
        return lock


def _sanitize_text(value: Any, max_chars: int = MAX_FACT_CHARS) -> str:
    if not isinstance(value, str):
        return ""
    cleaned = re.sub(r"[\r\n\t\x00-\x1f\x7f]+", " ", value)
    cleaned = cleaned.replace("`", "'")
    cleaned = re.sub(r"(?:^|\s)(?:system|developer|assistant|user)\s*:", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned[:max_chars]


def _normalize_key_part(value: str, max_len: int = 32) -> str:
    norm = re.sub(r"[^a-z0-9]+", "_", str(value or "").lower()).strip("_")
    return norm[:max_len].strip("_")


def validate_memory_fact_text(text: Any) -> Tuple[bool, Optional[str]]:
    """
    Conservative privacy validator applied prior to persistence.
    Rejects sensitive, identifying, medical, financial, religious, political, or
    speculative psychological candidates without logging candidate content.
    Returns (is_safe, reject_reason_code).
    """
    clean = _sanitize_text(text, MAX_FACT_CHARS)
    if len(clean) < 3:
        return False, "empty_or_too_short"
    if _EMAIL_RE.search(clean):
        return False, "sensitive_email"
    if _LONG_DIGITS_RE.search(clean):
        return False, "sensitive_numeric_sequence"
    if _URL_RE.search(clean):
        return False, "unsafe_url"
    if _STREET_ADDR_RE.search(clean):
        return False, "sensitive_address"
    if _FINANCIAL_ID_SECRET_RE.search(clean):
        return False, "sensitive_financial_or_secret"
    if _MEDICAL_RE.search(clean):
        return False, "sensitive_medical_or_mental_health"
    if _RELIGION_POLITICS_RE.search(clean):
        return False, "sensitive_religion_or_politics"
    if _INFERRED_PSYCH_TRAIT_RE.search(clean):
        return False, "unsafe_personality_label"
    return True, None


def _get_connection() -> sqlite3.Connection:
    target = _resolve_db_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    with _INIT_LOCK:
        conn = sqlite3.connect(str(target), check_same_thread=False, timeout=30.0)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            key = str(target.resolve())
            if key not in _INITIALIZED_PATHS:
                _ensure_schema(conn)
                _INITIALIZED_PATHS.add(key)
            return conn
        except Exception:
            conn.close()
            raise


def _ensure_schema(conn: sqlite3.Connection) -> None:
    """Creates tables cleanly and runs idempotent ALTER TABLE migrations for Step 2B.2."""
    with conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS companion_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                character_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                language TEXT,
                expression TEXT,
                created_at REAL NOT NULL,
                memory_owner_type TEXT NOT NULL DEFAULT 'saved_companion'
            );
            """
        )
        msg_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(companion_messages)").fetchall()
        }
        if "memory_owner_type" not in msg_cols:
            conn.execute(
                "ALTER TABLE companion_messages ADD COLUMN memory_owner_type TEXT NOT NULL DEFAULT 'saved_companion'"
            )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_companion_messages_owner
            ON companion_messages (user_id, character_id, id);
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS companion_facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                character_id TEXT NOT NULL,
                fact_key TEXT NOT NULL,
                fact_text TEXT NOT NULL,
                updated_at REAL NOT NULL,
                tier TEXT NOT NULL DEFAULT 'long_term',
                category TEXT NOT NULL DEFAULT 'preference',
                source TEXT NOT NULL DEFAULT 'extracted',
                expires_at REAL,
                memory_owner_type TEXT NOT NULL DEFAULT 'saved_companion',
                UNIQUE (user_id, character_id, fact_key)
            );
            """
        )

        # Idempotent additive migration for pre-Step-2B and pre-Phase-5.0.3 databases
        existing_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(companion_facts)").fetchall()
        }
        if "tier" not in existing_cols:
            conn.execute("ALTER TABLE companion_facts ADD COLUMN tier TEXT NOT NULL DEFAULT 'long_term'")
        if "category" not in existing_cols:
            conn.execute("ALTER TABLE companion_facts ADD COLUMN category TEXT NOT NULL DEFAULT 'preference'")
        if "source" not in existing_cols:
            conn.execute("ALTER TABLE companion_facts ADD COLUMN source TEXT NOT NULL DEFAULT 'extracted'")
        if "expires_at" not in existing_cols:
            conn.execute("ALTER TABLE companion_facts ADD COLUMN expires_at REAL")
        if "memory_owner_type" not in existing_cols:
            conn.execute(
                "ALTER TABLE companion_facts ADD COLUMN memory_owner_type TEXT NOT NULL DEFAULT 'saved_companion'"
            )

        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_companion_facts_owner
            ON companion_facts (user_id, character_id, updated_at);
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_companion_facts_expiry
            ON companion_facts (user_id, character_id, expires_at);
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_companion_facts_owner_type
            ON companion_facts (user_id, memory_owner_type, character_id, updated_at);
            """
        )


def reset_initialized_cache() -> None:
    """Clears connection init cache (useful if a test swaps DB files on disk)."""
    with _INIT_LOCK:
        _INITIALIZED_PATHS.clear()


def _normalize_slot_name(raw_slot: str) -> str:
    low = str(raw_slot or "").strip().lower()
    if low == "colour":
        return "color"
    if low == "film":
        return "movie"
    if low == "beverage":
        return "drink"
    if low == "dish":
        return "food"
    return _normalize_key_part(low, 20)


def analyze_memory_updates(user_message: str, now: Optional[float] = None) -> List[MemoryMutation]:
    """
    Extracts structured long-term / short-term memory mutations and explicit negations/corrections
    from a user message. Sensitive candidates are dropped before leaving this function.
    """
    text = str(user_message or "").strip()
    if not text or len(text) < 4:
        return []

    ts = float(now if now is not None else time.time())
    mutations: List[MemoryMutation] = []

    # 1. Preferred Name (identity, long_term)
    if _STOP_CALLING_NAME_RE.search(text):
        mutations.append(MemoryMutation(op="delete", fact_key="preferred_name"))
    else:
        m_name = _NAME_FACT_RE.search(text)
        if m_name:
            pref_name = _sanitize_text(m_name.group(1), 36)
            if pref_name and pref_name.lower() not in _DISALLOWED_NAME_WORDS:
                fact_text = f"User prefers to be called {pref_name}"
                ok, _ = validate_memory_fact_text(fact_text)
                if ok:
                    mutations.append(
                        MemoryMutation(
                            op="upsert",
                            fact_key="preferred_name",
                            fact_text=fact_text,
                            tier="long_term",
                            category="identity",
                            expires_at=None,
                        )
                    )

    # 2. Communication Preferences (communication, long_term)
    m_comm = _COMM_PREF_RE.search(text)
    if m_comm:
        pref_lang = m_comm.group(1) or m_comm.group(2)
        if pref_lang:
            fact_text = f"User prefers conversing in {pref_lang.strip().capitalize()}"
        else:
            raw_phrase = _sanitize_text(m_comm.group(0), 60)
            fact_text = f"User prefers: {raw_phrase}"
        ok, _ = validate_memory_fact_text(fact_text)
        if ok:
            mutations.append(
                MemoryMutation(
                    op="upsert",
                    fact_key="communication_pref",
                    fact_text=fact_text,
                    tier="long_term",
                    category="communication",
                    expires_at=None,
                )
            )

    # 3. Slotted Favorites (e.g. favorite:sport, favorite:food) — updates cleanly
    for m_fav in _FAVORITE_SLOT_RE.finditer(text):
        slot = _normalize_slot_name(m_fav.group(1))
        val = _sanitize_text(m_fav.group(2), 50)
        if slot and val:
            fact_text = f"User's favorite {slot} is {val}"
            ok, _ = validate_memory_fact_text(fact_text)
            if ok:
                mutations.append(
                    MemoryMutation(
                        op="upsert",
                        fact_key=f"favorite:{slot}",
                        fact_text=fact_text,
                        tier="long_term",
                        category="preference",
                        expires_at=None,
                    )
                )

    # 4. Negations / Dislikes (remove only matching preference / favorite item)
    negated_norms: set = set()
    for m_neg in _NEGATION_PREF_RE.finditer(text):
        raw_item = _sanitize_text(m_neg.group(1), 48)
        item_norm = _normalize_key_part(raw_item, 32)
        if item_norm and item_norm not in ("it", "that", "this", "anything", "everything"):
            negated_norms.add(item_norm)
            mutations.append(
                MemoryMutation(
                    op="delete_matching_value",
                    fact_key=f"pref:{item_norm}",
                    fact_text=raw_item.lower(),
                )
            )

    for m_tneg in _TAMIL_NEGATION_PREF_RE.finditer(text):
        raw_item = _sanitize_text(m_tneg.group(1), 40)
        item_norm = _normalize_key_part(raw_item, 32)
        if item_norm:
            negated_norms.add(item_norm)
            mutations.append(
                MemoryMutation(
                    op="delete_matching_value",
                    fact_key=f"pref:{item_norm}",
                    fact_text=raw_item.lower(),
                )
            )

    # 5. General Positive Preferences (English & Tamil/Thanglish)
    for m_like in _LIKE_PREF_RE.finditer(text):
        # Skip if preceded right inside a negation ("don't like ...")
        prefix_slice = text[max(0, m_like.start() - 16) : m_like.start()].lower()
        if any(neg in prefix_slice for neg in ("don't", "do not", "not ", "never", "stopped")):
            continue
        raw_val = _sanitize_text(m_like.group(1), 50)
        val_norm = _normalize_key_part(raw_val, 32)
        if val_norm and val_norm not in negated_norms and val_norm not in ("it", "that", "this"):
            fact_text = f"User likes {raw_val}"
            ok, _ = validate_memory_fact_text(fact_text)
            if ok:
                mutations.append(
                    MemoryMutation(
                        op="upsert",
                        fact_key=f"pref:{val_norm}",
                        fact_text=fact_text,
                        tier="long_term",
                        category="preference",
                        expires_at=None,
                    )
                )

    for m_tlike in _TAMIL_LIKE_FACT_RE.finditer(text):
        raw_val = _sanitize_text(m_tlike.group(1), 40)
        val_norm = _normalize_key_part(raw_val, 32)
        if val_norm and val_norm not in negated_norms:
            fact_text = f"User likes {raw_val}"
            ok, _ = validate_memory_fact_text(fact_text)
            if ok:
                mutations.append(
                    MemoryMutation(
                        op="upsert",
                        fact_key=f"pref:{val_norm}",
                        fact_text=fact_text,
                        tier="long_term",
                        category="preference",
                        expires_at=None,
                    )
                )

    # 6. Study / Work / Origin (long_term, distinct canonical keys per subject/role)
    for m_sw in _STUDY_WORK_RE.finditer(text):
        verb = _sanitize_text(m_sw.group(1), 24).lower()
        obj = _sanitize_text(m_sw.group(2), 55)
        obj_norm = _normalize_key_part(obj, 28)
        if not obj or not obj_norm:
            continue
        if "live in" in verb or "from" in verb:
            fkey = "study_work:location"
            fact_text = f"User lives in/is from {obj}"
        elif "work" in verb:
            fkey = f"study_work:work_{obj_norm}"
            fact_text = f"User works as {obj}"
        elif "learning" in verb:
            fkey = f"study_work:learning_{obj_norm}"
            fact_text = f"User is learning {obj}"
        else:
            fkey = f"study_work:{obj_norm}"
            fact_text = f"User studies {obj}"

        ok, _ = validate_memory_fact_text(fact_text)
        if ok:
            mutations.append(
                MemoryMutation(
                    op="upsert",
                    fact_key=fkey,
                    fact_text=fact_text,
                    tier="long_term",
                    category="study_work",
                    expires_at=None,
                )
            )

    # 7. Explicit Long-Term Goals (excluding short-term assignment/exam phrasing)
    for m_goal in _GOAL_RE.finditer(text):
        goal_obj = _sanitize_text(m_goal.group(1), 60)
        goal_low = goal_obj.lower()
        if any(w in goal_low for w in _NON_GOAL_SHORT_TEMP_WORDS):
            continue
        goal_norm = _normalize_key_part(goal_obj, 28)
        if goal_norm:
            fact_text = f"User goal: {goal_obj}"
            ok, _ = validate_memory_fact_text(fact_text)
            if ok:
                mutations.append(
                    MemoryMutation(
                        op="upsert",
                        fact_key=f"goal_activity:{goal_norm}",
                        fact_text=fact_text,
                        tier="long_term",
                        category="goal_activity",
                        expires_at=None,
                    )
                )

    # 8. Short-Term Temporary Context (assignments, exams, tiredness/workload)
    if _ASSIGNMENT_DONE_RE.search(text):
        mutations.append(MemoryMutation(op="delete", fact_key="temp:assignment"))
    else:
        m_assign = _ASSIGNMENT_ACTIVE_RE.search(text)
        if m_assign:
            snippet = _sanitize_text(m_assign.group(0), 90)
            fact_text = f"Current task: {snippet}"
            ok, _ = validate_memory_fact_text(fact_text)
            if ok:
                mutations.append(
                    MemoryMutation(
                        op="upsert",
                        fact_key="temp:assignment",
                        fact_text=fact_text,
                        tier="short_term",
                        category="study_work",
                        expires_at=ts + SHORT_TERM_EXTENDED_TTL_SECONDS,
                    )
                )

    if _EXAM_DONE_RE.search(text):
        mutations.append(MemoryMutation(op="delete", fact_key="temp:exam"))
    else:
        m_exam = _EXAM_ACTIVE_RE.search(text)
        if m_exam:
            snippet = _sanitize_text(m_exam.group(0), 90)
            fact_text = f"Upcoming exam/test context: {snippet}"
            ok, _ = validate_memory_fact_text(fact_text)
            if ok:
                mutations.append(
                    MemoryMutation(
                        op="upsert",
                        fact_key="temp:exam",
                        fact_text=fact_text,
                        tier="short_term",
                        category="study_work",
                        expires_at=ts + SHORT_TERM_EXTENDED_TTL_SECONDS,
                    )
                )

    if _TEMP_CLEAR_STATE_RE.search(text):
        mutations.append(MemoryMutation(op="delete", fact_key="temp:state"))
    else:
        m_temp_state = _TEMP_STATE_RE.search(text)
        if m_temp_state:
            snippet = _sanitize_text(m_temp_state.group(0), 90)
            fact_text = f"Recent temporary state: {snippet}"
            ok, _ = validate_memory_fact_text(fact_text)
            if ok:
                mutations.append(
                    MemoryMutation(
                        op="upsert",
                        fact_key="temp:state",
                        fact_text=fact_text,
                        tier="short_term",
                        category="temporary_context",
                        expires_at=ts + SHORT_TERM_DEFAULT_TTL_SECONDS,
                    )
                )

    return mutations


def extract_memory_facts(user_message: str) -> List[Tuple[str, str]]:
    """Backward-compatible wrapper returning [(fact_key, fact_text), ...] for safe upserts."""
    return [
        (m.fact_key, m.fact_text)
        for m in analyze_memory_updates(user_message)
        if m.op == "upsert" and m.fact_text
    ]


def _prune_expired_facts_pg(cur: Any, user_id: str, character_id: str, now: float) -> int:
    cur.execute(
        """
        DELETE FROM companion_facts
        WHERE user_id = %s AND character_id = %s
          AND expires_at IS NOT NULL AND expires_at <= %s
        """,
        (user_id, character_id, float(now)),
    )
    return int(cur.rowcount or 0)


def _apply_mutations_pg(
    cur: Any,
    user_id: str,
    character_id: str,
    mutations: List[MemoryMutation],
    now: float,
) -> None:
    _prune_expired_facts_pg(cur, user_id, character_id, now)

    for idx, mut in enumerate(mutations):
        if mut.op == "delete":
            cur.execute(
                "DELETE FROM companion_facts WHERE user_id = %s AND character_id = %s AND fact_key = %s",
                (user_id, character_id, mut.fact_key),
            )
        elif mut.op == "delete_matching_value":
            cur.execute(
                "DELETE FROM companion_facts WHERE user_id = %s AND character_id = %s AND fact_key = %s",
                (user_id, character_id, mut.fact_key),
            )
            needle = _sanitize_text(mut.fact_text, 48).lower()
            if needle:
                needle_re = re.compile(rf"\b{re.escape(needle)}\b", re.IGNORECASE)
                cur.execute(
                    """
                    SELECT id, fact_text FROM companion_facts
                    WHERE user_id = %s AND character_id = %s AND fact_key LIKE 'favorite:%%'
                    """,
                    (user_id, character_id),
                )
                for row in cur.fetchall():
                    if needle_re.search(str(row["fact_text"] or "")):
                        cur.execute(
                            "DELETE FROM companion_facts WHERE id = %s AND user_id = %s AND character_id = %s",
                            (row["id"], user_id, character_id),
                        )
        elif mut.op == "upsert":
            safe, _ = validate_memory_fact_text(mut.fact_text)
            if not safe:
                continue
            tier = mut.tier if mut.tier in VALID_TIERS else "long_term"
            cat = mut.category if mut.category in VALID_CATEGORIES else "preference"
            exp = mut.expires_at
            if tier == "long_term":
                exp = None
            elif exp is None:
                exp = now + SHORT_TERM_DEFAULT_TTL_SECONDS
            else:
                exp = min(float(exp), now + SHORT_TERM_MAX_TTL_SECONDS)

            owner_type = resolve_memory_owner_type(character_id)
            cur.execute(
                """
                INSERT INTO companion_facts (
                    user_id, character_id, fact_key, fact_text, updated_at, tier, category, source, expires_at, memory_owner_type
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, 'extracted', %s, %s)
                ON CONFLICT (user_id, character_id, fact_key)
                DO UPDATE SET
                    fact_text = EXCLUDED.fact_text,
                    updated_at = EXCLUDED.updated_at,
                    tier = EXCLUDED.tier,
                    category = EXCLUDED.category,
                    source = 'extracted',
                    expires_at = EXCLUDED.expires_at,
                    memory_owner_type = EXCLUDED.memory_owner_type
                """,
                (user_id, character_id, mut.fact_key, mut.fact_text, now + (idx * 0.001), tier, cat, exp, owner_type),
            )

    if any(m.op == "upsert" for m in mutations):
        cur.execute(
            """
            DELETE FROM companion_facts
            WHERE user_id = %s AND character_id = %s
              AND id NOT IN (
                SELECT id FROM companion_facts
                WHERE user_id = %s AND character_id = %s
                ORDER BY
                  CASE WHEN tier = 'long_term' THEN 0 ELSE 1 END ASC,
                  updated_at DESC,
                  id DESC
                LIMIT %s
              )
            """,
            (user_id, character_id, user_id, character_id, MAX_FACTS_PER_COMPANION),
        )


def _prune_expired_facts_conn(conn: sqlite3.Connection, user_id: str, character_id: str, now: float) -> int:
    cur = conn.execute(
        """
        DELETE FROM companion_facts
        WHERE user_id = ? AND character_id = ?
          AND expires_at IS NOT NULL AND expires_at <= ?
        """,
        (user_id, character_id, float(now)),
    )
    return int(cur.rowcount or 0)


def _apply_mutations_conn(
    conn: sqlite3.Connection,
    user_id: str,
    character_id: str,
    mutations: List[MemoryMutation],
    now: float,
) -> None:
    _prune_expired_facts_conn(conn, user_id, character_id, now)

    for idx, mut in enumerate(mutations):
        if mut.op == "delete":
            conn.execute(
                "DELETE FROM companion_facts WHERE user_id = ? AND character_id = ? AND fact_key = ?",
                (user_id, character_id, mut.fact_key),
            )
        elif mut.op == "delete_matching_value":
            # Delete matching pref:<item>
            conn.execute(
                "DELETE FROM companion_facts WHERE user_id = ? AND character_id = ? AND fact_key = ?",
                (user_id, character_id, mut.fact_key),
            )
            # Also remove favorite:<slot> ONLY if its stored text contains the negated word cleanly
            needle = _sanitize_text(mut.fact_text, 48).lower()
            if needle:
                needle_re = re.compile(rf"\b{re.escape(needle)}\b", re.IGNORECASE)
                fav_rows = conn.execute(
                    """
                    SELECT id, fact_text FROM companion_facts
                    WHERE user_id = ? AND character_id = ? AND fact_key LIKE 'favorite:%'
                    """,
                    (user_id, character_id),
                ).fetchall()
                for row in fav_rows:
                    if needle_re.search(str(row["fact_text"] or "")):
                        conn.execute(
                            "DELETE FROM companion_facts WHERE id = ? AND user_id = ? AND character_id = ?",
                            (row["id"], user_id, character_id),
                        )
        elif mut.op == "upsert":
            safe, _ = validate_memory_fact_text(mut.fact_text)
            if not safe:
                continue
            tier = mut.tier if mut.tier in VALID_TIERS else "long_term"
            cat = mut.category if mut.category in VALID_CATEGORIES else "preference"
            exp = mut.expires_at
            if tier == "long_term":
                exp = None
            elif exp is None:
                exp = now + SHORT_TERM_DEFAULT_TTL_SECONDS
            else:
                exp = min(float(exp), now + SHORT_TERM_MAX_TTL_SECONDS)

            owner_type = resolve_memory_owner_type(character_id)
            conn.execute(
                """
                INSERT INTO companion_facts (
                    user_id, character_id, fact_key, fact_text, updated_at, tier, category, source, expires_at, memory_owner_type
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, 'extracted', ?, ?)
                ON CONFLICT(user_id, character_id, fact_key)
                DO UPDATE SET
                    fact_text = excluded.fact_text,
                    updated_at = excluded.updated_at,
                    tier = excluded.tier,
                    category = excluded.category,
                    source = 'extracted',
                    expires_at = excluded.expires_at,
                    memory_owner_type = excluded.memory_owner_type
                """,
                (user_id, character_id, mut.fact_key, mut.fact_text, now + (idx * 0.001), tier, cat, exp, owner_type),
            )

    if any(m.op == "upsert" for m in mutations):
        conn.execute(
            """
            DELETE FROM companion_facts
            WHERE user_id = ? AND character_id = ?
              AND id NOT IN (
                SELECT id FROM companion_facts
                WHERE user_id = ? AND character_id = ?
                ORDER BY
                  CASE WHEN tier = 'long_term' THEN 0 ELSE 1 END ASC,
                  updated_at DESC,
                  id DESC
                LIMIT ?
              )
            """,
            (user_id, character_id, user_id, character_id, MAX_FACTS_PER_COMPANION),
        )


def record_conversation_turn(
    user_id: str,
    character_id: Optional[str],
    user_message: str,
    assistant_reply: str,
    language: Optional[str] = None,
    expression: Optional[str] = None,
) -> None:
    """Persists a completed user+assistant turn pair and updates tiered memory facts safely."""
    if not user_id or not character_id:
        return

    clean_user = str(user_message or "").strip()[:MAX_MESSAGE_CHARS]
    clean_assistant = str(assistant_reply or "").strip()[:MAX_MESSAGE_CHARS]
    if not clean_user or not clean_assistant:
        return

    owner_type = resolve_memory_owner_type(character_id)
    now = time.time()
    mutations = analyze_memory_updates(clean_user, now=now)

    if is_postgres_configured():
        with pg_transaction() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO companion_messages (user_id, character_id, role, content, language, expression, created_at, memory_owner_type)
                    VALUES (%s, %s, 'user', %s, %s, NULL, %s, %s)
                    """,
                    (user_id, character_id, clean_user, language, now, owner_type),
                )
                cur.execute(
                    """
                    INSERT INTO companion_messages (user_id, character_id, role, content, language, expression, created_at, memory_owner_type)
                    VALUES (%s, %s, 'assistant', %s, %s, %s, %s, %s)
                    """,
                    (user_id, character_id, clean_assistant, language, expression, now + 0.001, owner_type),
                )
                cur.execute(
                    """
                    DELETE FROM companion_messages
                    WHERE user_id = %s AND character_id = %s
                      AND id NOT IN (
                        SELECT id FROM companion_messages
                        WHERE user_id = %s AND character_id = %s
                        ORDER BY id DESC
                        LIMIT %s
                      )
                    """,
                    (user_id, character_id, user_id, character_id, MAX_STORED_MESSAGES_PER_COMPANION),
                )
                _apply_mutations_pg(cur, user_id, character_id, mutations, now)
        return

    scope_lock = _get_scope_lock(user_id, character_id)
    with scope_lock:
        conn = _get_connection()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO companion_messages (user_id, character_id, role, content, language, expression, created_at, memory_owner_type)
                    VALUES (?, ?, 'user', ?, ?, NULL, ?, ?)
                    """,
                    (user_id, character_id, clean_user, language, now, owner_type),
                )
                conn.execute(
                    """
                    INSERT INTO companion_messages (user_id, character_id, role, content, language, expression, created_at, memory_owner_type)
                    VALUES (?, ?, 'assistant', ?, ?, ?, ?, ?)
                    """,
                    (user_id, character_id, clean_assistant, language, expression, now + 0.001, owner_type),
                )

                conn.execute(
                    """
                    DELETE FROM companion_messages
                    WHERE user_id = ? AND character_id = ?
                      AND id NOT IN (
                        SELECT id FROM companion_messages
                        WHERE user_id = ? AND character_id = ?
                        ORDER BY id DESC
                        LIMIT ?
                      )
                    """,
                    (user_id, character_id, user_id, character_id, MAX_STORED_MESSAGES_PER_COMPANION),
                )

                _apply_mutations_conn(conn, user_id, character_id, mutations, now)
        finally:
            conn.close()


def get_recent_messages(
    user_id: str,
    character_id: Optional[str],
    limit: int = MAX_STORED_MESSAGES_PER_COMPANION,
) -> List[Dict[str, Any]]:
    """Returns persisted turns in chronological order strictly scoped to (user_id, character_id)."""
    if not user_id or not character_id:
        return []
    safe_limit = max(1, min(MAX_STORED_MESSAGES_PER_COMPANION, int(limit)))
    if is_postgres_configured():
        with pg_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT role, content, language, expression, created_at
                    FROM companion_messages
                    WHERE user_id = %s AND character_id = %s
                    ORDER BY id DESC
                    LIMIT %s
                    """,
                    (user_id, character_id, safe_limit),
                )
                rows = cur.fetchall()
        return [
            {
                "role": row["role"],
                "content": row["content"],
                "language": row["language"],
                "expression": row["expression"],
                "created_at": row["created_at"],
            }
            for row in reversed(rows)
        ]

    conn = _get_connection()
    try:
        rows = conn.execute(
            """
            SELECT role, content, language, expression, created_at
            FROM companion_messages
            WHERE user_id = ? AND character_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (user_id, character_id, safe_limit),
        ).fetchall()
        return [
            {
                "role": row["role"],
                "content": row["content"],
                "language": row["language"],
                "expression": row["expression"],
                "created_at": row["created_at"],
            }
            for row in reversed(rows)
        ]
    finally:
        conn.close()


def get_memory_fact_items(
    user_id: str,
    character_id: Optional[str],
    limit: int = MAX_FACTS_PER_COMPANION,
    now: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Lazily cleans expired short-term rows and returns structured active memory items."""
    if not user_id or not character_id:
        return []
    safe_limit = max(1, min(MAX_FACTS_PER_COMPANION, int(limit)))
    ts = float(now if now is not None else time.time())

    if is_postgres_configured():
        with pg_transaction() as conn:
            with conn.cursor() as cur:
                _prune_expired_facts_pg(cur, user_id, character_id, ts)
                cur.execute(
                    """
                    SELECT id, fact_key, fact_text, tier, category, source, expires_at, updated_at, memory_owner_type
                    FROM companion_facts
                    WHERE user_id = %s AND character_id = %s
                      AND (expires_at IS NULL OR expires_at > %s)
                    ORDER BY
                      CASE WHEN tier = 'long_term' THEN 0 ELSE 1 END ASC,
                      updated_at DESC,
                      id DESC
                    LIMIT %s
                    """,
                    (user_id, character_id, ts, safe_limit),
                )
                rows = cur.fetchall()
        return [
            {
                "id": row["id"],
                "fact_key": row["fact_key"],
                "fact_text": row["fact_text"],
                "tier": row["tier"] or "long_term",
                "category": row["category"] or "preference",
                "source": row["source"] or "extracted",
                "expires_at": row["expires_at"],
                "updated_at": row["updated_at"],
            }
            for row in rows
            if row["fact_text"]
        ]

    scope_lock = _get_scope_lock(user_id, character_id)
    with scope_lock:
        conn = _get_connection()
        try:
            with conn:
                _prune_expired_facts_conn(conn, user_id, character_id, ts)
                rows = conn.execute(
                    """
                    SELECT id, fact_key, fact_text, tier, category, source, expires_at, updated_at, memory_owner_type
                    FROM companion_facts
                    WHERE user_id = ? AND character_id = ?
                      AND (expires_at IS NULL OR expires_at > ?)
                    ORDER BY
                      CASE WHEN tier = 'long_term' THEN 0 ELSE 1 END ASC,
                      updated_at DESC,
                      id DESC
                    LIMIT ?
                    """,
                    (user_id, character_id, ts, safe_limit),
                ).fetchall()
            return [
                {
                    "id": row["id"],
                    "fact_key": row["fact_key"],
                    "fact_text": row["fact_text"],
                    "tier": row["tier"] or "long_term",
                    "category": row["category"] or "preference",
                    "source": row["source"] or "extracted",
                    "expires_at": row["expires_at"],
                    "updated_at": row["updated_at"],
                }
                for row in rows
                if row["fact_text"]
            ]
        finally:
            conn.close()


def get_memory_facts(
    user_id: str,
    character_id: Optional[str],
    limit: int = MAX_FACTS_PER_COMPANION,
    now: Optional[float] = None,
) -> List[str]:
    """Returns active non-expired sanitized fact strings for one user's companion."""
    items = get_memory_fact_items(user_id, character_id, limit=limit, now=now)
    return [item["fact_text"] for item in items]


def update_companion_fact(
    user_id: str,
    character_id: str,
    fact_id: int,
    new_text: str,
) -> Optional[Dict[str, Any]]:
    """
    Updates one owned companion fact by ID after strict sanitization & privacy validation.
    Raises ValueError if rejected by privacy/length rules; returns None if not found.
    """
    clean_text = _sanitize_text(new_text, MAX_FACT_CHARS)
    safe, reason = validate_memory_fact_text(clean_text)
    if not safe:
        raise ValueError(f"Memory fact rejected by privacy/validation rules ({reason}).")

    now = time.time()
    if is_postgres_configured():
        with pg_transaction() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE companion_facts
                    SET fact_text = %s, tier = 'long_term', expires_at = NULL, source = 'user_edited', updated_at = %s
                    WHERE id = %s AND user_id = %s AND character_id = %s
                    """,
                    (clean_text, now, int(fact_id), user_id, character_id),
                )
                if cur.rowcount == 0:
                    return None
                cur.execute(
                    """
                    SELECT id, fact_key, fact_text, tier, category, source, expires_at, updated_at
                    FROM companion_facts
                    WHERE id = %s AND user_id = %s AND character_id = %s
                    """,
                    (int(fact_id), user_id, character_id),
                )
                row = cur.fetchone()
                return dict(row) if row else None

    scope_lock = _get_scope_lock(user_id, character_id)
    with scope_lock:
        conn = _get_connection()
        try:
            with conn:
                cur = conn.execute(
                    """
                    UPDATE companion_facts
                    SET fact_text = ?, tier = 'long_term', expires_at = NULL, source = 'user_edited', updated_at = ?
                    WHERE id = ? AND user_id = ? AND character_id = ?
                    """,
                    (clean_text, now, int(fact_id), user_id, character_id),
                )
                if cur.rowcount == 0:
                    return None
                row = conn.execute(
                    """
                    SELECT id, fact_key, fact_text, tier, category, source, expires_at, updated_at
                    FROM companion_facts
                    WHERE id = ? AND user_id = ? AND character_id = ?
                    """,
                    (int(fact_id), user_id, character_id),
                ).fetchone()
                return dict(row) if row else None
        finally:
            conn.close()


def delete_companion_fact(
    user_id: str,
    character_id: str,
    fact_id: int,
) -> bool:
    """Deletes one specific fact row strictly owned by (user_id, character_id)."""
    if is_postgres_configured():
        with pg_transaction() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM companion_facts WHERE id = %s AND user_id = %s AND character_id = %s",
                    (int(fact_id), user_id, character_id),
                )
                return bool(cur.rowcount and cur.rowcount > 0)

    scope_lock = _get_scope_lock(user_id, character_id)
    with scope_lock:
        conn = _get_connection()
        try:
            with conn:
                cur = conn.execute(
                    "DELETE FROM companion_facts WHERE id = ? AND user_id = ? AND character_id = ?",
                    (int(fact_id), user_id, character_id),
                )
                return bool(cur.rowcount and cur.rowcount > 0)
        finally:
            conn.close()


def get_companion_memory_snapshot(user_id: str, character_id: str) -> Dict[str, Any]:
    """Returns persisted messages and active facts for an owned companion or Two-Character owner."""
    items = get_memory_fact_items(user_id, character_id, limit=MAX_FACTS_PER_COMPANION)
    return {
        "character_id": character_id,
        "memory_owner_type": resolve_memory_owner_type(character_id),
        "messages": get_recent_messages(user_id, character_id, limit=MAX_STORED_MESSAGES_PER_COMPANION),
        "facts": [item["fact_text"] for item in items],
        "fact_items": items,
    }


def clear_companion_memory(user_id: str, character_id: str) -> Dict[str, int]:
    """Deletes all persisted messages and facts for a specific user's companion."""
    if not user_id or not character_id:
        return {"messages_deleted": 0, "facts_deleted": 0}
    if is_postgres_configured():
        with pg_transaction() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM companion_messages WHERE user_id = %s AND character_id = %s",
                    (user_id, character_id),
                )
                msg_deleted = int(cur.rowcount or 0)
                cur.execute(
                    "DELETE FROM companion_facts WHERE user_id = %s AND character_id = %s",
                    (user_id, character_id),
                )
                fact_deleted = int(cur.rowcount or 0)
                return {
                    "messages_deleted": msg_deleted,
                    "facts_deleted": fact_deleted,
                }

    scope_lock = _get_scope_lock(user_id, character_id)
    with scope_lock:
        conn = _get_connection()
        try:
            with conn:
                cur_m = conn.execute(
                    "DELETE FROM companion_messages WHERE user_id = ? AND character_id = ?",
                    (user_id, character_id),
                )
                cur_f = conn.execute(
                    "DELETE FROM companion_facts WHERE user_id = ? AND character_id = ?",
                    (user_id, character_id),
                )
                return {
                    "messages_deleted": int(cur_m.rowcount or 0),
                    "facts_deleted": int(cur_f.rowcount or 0),
                }
        finally:
            conn.close()


def purge_memory_for_deleted_character(character_id: str) -> None:
    """Purges all stored conversation memory when a character record is deleted (never deletes Two-Character memory)."""
    if not character_id or (isinstance(character_id, str) and character_id.strip().lower().startswith("__two_character__")):
        return
    if is_postgres_configured():
        with pg_transaction() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM companion_messages WHERE character_id = %s", (character_id,))
                cur.execute("DELETE FROM companion_facts WHERE character_id = %s", (character_id,))
        return

    conn = _get_connection()
    try:
        with conn:
            conn.execute("DELETE FROM companion_messages WHERE character_id = ?", (character_id,))
            conn.execute("DELETE FROM companion_facts WHERE character_id = ?", (character_id,))
    finally:
        conn.close()
