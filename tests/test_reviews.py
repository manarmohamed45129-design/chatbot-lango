from langchain_core.messages import AIMessage

from lingo_buddy.graph import build_graph
from lingo_buddy.reviews import add_mistake, due_cards, grade


def test_schedule(fresh_store):
    cid = add_mistake(fresh_store, "alice", "I goed", "I went", "irregular verb")
    assert [k for k, _ in due_cards(fresh_store, "alice")] == [cid]
    assert grade(fresh_store, "alice", cid, True)["box"] == 1
    assert due_cards(fresh_store, "alice") == []
    assert grade(fresh_store, "alice", cid, False)["box"] == 0
    assert grade(fresh_store, "alice", "nope", True) is None


def test_model_saves_mistake_through_graph(fake_llm, fresh_store):
    args = {"wrong": "I goed", "correct": "I went", "explanation": "irregular verb"}
    llm = fake_llm(
        AIMessage(content="", tool_calls=[{"name": "save_mistake", "args": args, "id": "1"}]),
        AIMessage(content="Say: I went."),
    )
    graph = build_graph(llm, store=fresh_store)
    graph.invoke(
        {"messages": [("user", "I goed home")], "user_id": "alice", "sources": []},
        config={"configurable": {"thread_id": "t"}},
    )
    assert len(due_cards(fresh_store, "alice")) == 1
    assert due_cards(fresh_store, "bob") == []
