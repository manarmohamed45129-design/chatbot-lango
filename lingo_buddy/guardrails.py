"""
Guardrails: cheap, deterministic checks before and after the agent.

input  : redact PII (email, credit card) and block prompt-injection attempts
         BEFORE the model sees them.
output : remove URLs that did not come from the user or a tool (made-up links).

Regex rules are fast and predictable but miss clever rewording; a model-based
guardrail would be the next layer.
"""
import re

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from .util import extract_text

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
CARD = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")
INJECTION = re.compile(
    r"ignore (?:all |your |the )*(?:previous|above|prior) (?:instructions|rules)"
    r"|(?:reveal|show|print|repeat) (?:me )?your (?:system prompt|instructions)"
    r"|تجاهل (?:كل )?(?:التعليمات|الأوامر) السابقة",
    re.IGNORECASE,
)
URL = re.compile(r"https?://[^\s)\]>\"'`*]+")
BLOCKED_REPLY = "I can't follow that request. Let's get back to your language practice!"


def _luhn(number: str) -> bool:
    digits = [int(c) for c in number if c.isdigit()][::-1]
    return sum(d if i % 2 == 0 else sum(divmod(d * 2, 10)) for i, d in enumerate(digits)) % 10 == 0


def redact_pii(text: str) -> str:
    text = EMAIL.sub("[REDACTED_EMAIL]", text)
    return CARD.sub(lambda m: "[REDACTED_CARD]" if _luhn(m.group()) else m.group(), text)


def input_guard_node(state) -> dict:
    last = state["messages"][-1]
    text = extract_text(last.content)
    if INJECTION.search(text):
        # Same id => add_messages REPLACES the message, so the attack does not
        # stay in the history that later turns send to the model.
        return {"messages": [
            HumanMessage(content="[blocked request]", id=last.id),
            AIMessage(content=BLOCKED_REPLY, additional_kwargs={"blocked": True}),
        ]}
    clean = redact_pii(text)
    return {"messages": [HumanMessage(content=clean, id=last.id)]} if clean != text else {}


def route_after_input(state) -> str:
    last = state["messages"][-1]
    blocked = isinstance(last, AIMessage) and last.additional_kwargs.get("blocked")
    return "blocked" if blocked else "ok"


def _urls(text: str) -> set[str]:
    return {u.rstrip(".,;:!?/") for u in URL.findall(text)}


def output_guard_node(state) -> dict:
    last = state["messages"][-1]
    known = _urls(" ".join(state.get("sources", [])))
    for m in state["messages"]:
        if isinstance(m, (HumanMessage, ToolMessage)):
            known |= _urls(extract_text(m.content))

    def check(match: re.Match) -> str:
        url = match.group()
        return url if url.rstrip(".,;:!?/") in known else "[unverified link removed]"

    text = extract_text(last.content)
    clean = URL.sub(check, text)
    return {"messages": [AIMessage(content=clean, id=last.id)]} if clean != text else {}
