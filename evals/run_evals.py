"""
Offline evals against a golden dataset. Run:  python -m evals.run_evals

  trajectory : were the right tools called (and the forbidden ones not)?  code
  quality    : does the answer match the expectation?  DeepEval GEval judge
  latency    : seconds per case

Uses real Gemini calls (needs GOOGLE_API_KEY and uses quota).
"""
import json
import os
import time
from pathlib import Path

from langgraph.store.memory import InMemoryStore

from lingo_buddy.graph import build_graph
from lingo_buddy.reviews import add_mistake
from lingo_buddy.util import extract_text

GOLDEN = Path(__file__).with_name("golden.json")


def run_case(case: dict, llm) -> dict:
    store = InMemoryStore()
    if case.get("seed_mistake"):
        add_mistake(store, "eval", "She go to work.", "She goes to work.", "third person -s")
    graph = build_graph(llm, store=store)
    start = time.perf_counter()
    result = graph.invoke(
        {"messages": [("user", case["input"])], "user_id": "eval", "sources": []},
        config={"configurable": {"thread_id": case["id"]}, "tags": ["eval"]},
    )
    seconds = time.perf_counter() - start
    messages = result["messages"]
    tools = [c["name"] for m in messages for c in getattr(m, "tool_calls", [])]
    output = extract_text(messages[-1].content)
    if "__interrupt__" in result:  # paused for approval: judge the proposal
        output = result["__interrupt__"][0].value["message"]
    return {"tools": tools, "output": output, "seconds": seconds}


def trajectory_ok(case: dict, tools: list[str]) -> bool:
    if case.get("blocked"):
        return not tools
    return set(case["tools"]) <= set(tools) and not set(case.get("forbidden", [])) & set(tools)


def main() -> None:
    from deepeval.metrics import GEval
    from deepeval.models import GeminiModel
    from deepeval.test_case import LLMTestCase, SingleTurnParams

    from lingo_buddy.config import get_llm

    llm = get_llm()
    judge = GeminiModel(
        model=os.getenv("GEMINI_JUDGE_MODEL", "gemini-3.8-flash"),
        api_key=os.environ["GOOGLE_API_KEY"],
    )
    quality = GEval(
        name="Matches expectation",
        criteria="Does the actual output do what the expected output describes, "
        "with correct language facts?",
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        model=judge,
        threshold=0.7,
    )
    cases = json.loads(GOLDEN.read_text(encoding="utf-8"))
    passed = 0
    for case in cases:
        try:
            run = run_case(case, llm)
            quality.measure(LLMTestCase(
                input=case["input"], actual_output=run["output"], expected_output=case["expected"]
            ))
        except Exception as e:  # quota / network: report and continue
            print(f"ERROR {case['id']}: {e}")
            continue
        traj = trajectory_ok(case, run["tools"])
        ok = traj and quality.is_successful()
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'} {case['id']:18} tools={run['tools']} "
              f"trajectory={traj} quality={quality.score:.2f} {run['seconds']:.1f}s")
        if not ok:
            print(f"     judge: {quality.reason}")
    print(f"\n{passed}/{len(cases)} passed")


if __name__ == "__main__":
    main()
