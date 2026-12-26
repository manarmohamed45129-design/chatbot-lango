"""
Real learning case: "I keep repeating the same mistakes".

Every mistake made in chat becomes a review card. Cards follow a Leitner
schedule: a right answer moves the card up a box (longer wait), a wrong
answer sends it back to the start.

Layout: (user_id, "mistakes") -> card id -> {wrong, correct, explanation, box, due}
"""
import hashlib
from datetime import datetime, timedelta, timezone
from typing import Annotated

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState, InjectedStore
from langgraph.store.base import BaseStore

INTERVAL_DAYS = [0, 1, 3, 7, 14, 30]  # one entry per box
MAX_CARDS = 1000


def _now() -> datetime:
    return datetime.now(timezone.utc)


def add_mistake(store: BaseStore, user_id: str, wrong: str, correct: str, explanation: str) -> str:
    card_id = hashlib.sha1(correct.strip().lower().encode()).hexdigest()[:8]
    # Repeating a mistake resets the card to box 0 (due now).
    store.put((user_id, "mistakes"), card_id, {
        "wrong": wrong.strip(), "correct": correct.strip(),
        "explanation": explanation.strip(), "box": 0, "due": _now().isoformat(),
    })
    return card_id


def due_cards(store: BaseStore, user_id: str, limit: int = 5) -> list[tuple[str, dict]]:
    now = _now()
    items = store.search((user_id, "mistakes"), limit=MAX_CARDS)
    due = [(i.key, i.value) for i in items if datetime.fromisoformat(i.value["due"]) <= now]
    return sorted(due, key=lambda c: c[1]["due"])[:limit]


def grade(store: BaseStore, user_id: str, card_id: str, correct: bool) -> dict | None:
    item = store.get((user_id, "mistakes"), card_id)
    if item is None:
        return None
    card = dict(item.value)
    card["box"] = min(card["box"] + 1, len(INTERVAL_DAYS) - 1) if correct else 0
    # A wrong answer comes back in 10 minutes, not instantly.
    wait = timedelta(days=INTERVAL_DAYS[card["box"]]) if correct else timedelta(minutes=10)
    card["due"] = (_now() + wait).isoformat()
    store.put((user_id, "mistakes"), card_id, card)
    return card


@tool
def save_mistake(
    wrong: str,
    correct: str,
    explanation: str,
    user_id: Annotated[str, InjectedState("user_id")],
    store: Annotated[BaseStore, InjectedStore()],
) -> str:
    """Save a real language mistake the learner just made in their own sentence,
    so it can be reviewed later. wrong = what they wrote, correct = the fixed
    sentence, explanation = one short reason. Not for typos."""
    add_mistake(store, user_id, wrong, correct, explanation)
    return "Saved for review."


@tool
def get_due_reviews(
    user_id: Annotated[str, InjectedState("user_id")],
    store: Annotated[BaseStore, InjectedStore()],
) -> str:
    """Get the learner's mistakes that are due for review. Use when they ask to
    review, practise their mistakes, or be quizzed."""
    cards = due_cards(store, user_id)
    if not cards:
        return "Nothing is due for review right now."
    return "\n".join(
        f"id={k} | wrong: {c['wrong']} | correct: {c['correct']} | why: {c['explanation']}"
        for k, c in cards
    )


@tool
def grade_review(
    card_id: str,
    correct: bool,
    user_id: Annotated[str, InjectedState("user_id")],
    store: Annotated[BaseStore, InjectedStore()],
) -> str:
    """Record whether the learner answered a review card correctly."""
    card = grade(store, user_id, card_id, correct)
    if card is None:
        return f"No card with id {card_id}."
    return f"Recorded. Next review: {card['due'][:10]}."


REVIEW_TOOLS = [save_mistake, get_due_reviews, grade_review]
