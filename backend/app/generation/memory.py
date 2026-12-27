import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional

FOLLOW_UP_PREFIXES = re.compile(
    r"^(?:what about|how about|and\s+(?:what|how|for|after|if|the)|"
    r"what if|is it|are they|does it|do they|can i|also\b|same for|"
    r"more details|tell me more|for (?:senior|luxe|metal|neo|self-employed|salaried))",
    re.IGNORECASE,
)

PRONOUN_RE = re.compile(r"\b(?:it|its|that|this|those|these|they|them|their|same)\b", re.IGNORECASE)


@dataclass
class ConversationTurn:
    role: str  # "user" or "assistant"
    content: str
    standalone_query: str = ""
    timestamp: float = field(default_factory=time.time)


class ConversationMemory:
    """In-memory TTL session store for multi-turn follow-up resolution."""

    def __init__(self, max_turns: int = 6, ttl_seconds: int = 3600) -> None:
        self.max_turns = max_turns
        self.ttl_seconds = ttl_seconds
        self._sessions: Dict[str, List[ConversationTurn]] = {}
        self._last_seen: Dict[str, float] = {}
        self._lock = threading.Lock()

    def _prune_expired(self, now: float) -> None:
        expired = [
            sid for sid, seen in self._last_seen.items() if now - seen > self.ttl_seconds
        ]
        for sid in expired:
            self._sessions.pop(sid, None)
            self._last_seen.pop(sid, None)

    def ensure_session_id(self, conversation_id: Optional[str]) -> str:
        return conversation_id.strip() if conversation_id and conversation_id.strip() else str(uuid.uuid4())

    def get_history(self, conversation_id: str) -> List[ConversationTurn]:
        now = time.time()
        with self._lock:
            self._prune_expired(now)
            return list(self._sessions.get(conversation_id, []))

    def add_exchange(
        self,
        conversation_id: str,
        user_question: str,
        standalone_query: str,
        assistant_answer: str,
    ) -> None:
        now = time.time()
        with self._lock:
            self._prune_expired(now)
            turns = self._sessions.setdefault(conversation_id, [])
            turns.append(
                ConversationTurn(
                    role="user",
                    content=user_question,
                    standalone_query=standalone_query,
                    timestamp=now,
                )
            )
            turns.append(
                ConversationTurn(
                    role="assistant",
                    content=assistant_answer,
                    timestamp=now,
                )
            )
            max_messages = self.max_turns * 2
            if len(turns) > max_messages:
                self._sessions[conversation_id] = turns[-max_messages:]
            self._last_seen[conversation_id] = now

    def clear_session(self, conversation_id: str) -> bool:
        with self._lock:
            existed = conversation_id in self._sessions
            self._sessions.pop(conversation_id, None)
            self._last_seen.pop(conversation_id, None)
            return existed


def is_likely_follow_up(question: str) -> bool:
    """Detect short or referential follow-up questions that benefit from prior turn context."""
    cleaned = question.strip()
    words = cleaned.split()
    if FOLLOW_UP_PREFIXES.match(cleaned):
        return True
    if len(words) <= 6 and PRONOUN_RE.search(cleaned):
        return True
    if len(words) <= 4 and cleaned.endswith("?"):
        return True
    return False


def build_standalone_query(question: str, history: List[ConversationTurn]) -> str:
    """Resolve follow-up context deterministically using the previous user turn."""
    cleaned = question.strip()
    if not history or not is_likely_follow_up(cleaned):
        return cleaned

    last_user_turns = [t for t in history if t.role == "user"]
    if not last_user_turns:
        return cleaned

    previous = last_user_turns[-1].standalone_query or last_user_turns[-1].content
    # Keep the rewrite compact so embedding similarity stays focused on the new intent.
    previous_trimmed = previous.strip()
    if len(previous_trimmed) > 220:
        previous_trimmed = previous_trimmed[:220]
    return f"{cleaned} (Context: {previous_trimmed})"
