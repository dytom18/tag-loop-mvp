"""Local, bounded orchestration for ambiguous records. No database writes."""
from dataclasses import dataclass
from functools import lru_cache
import logging
import os
from typing import Callable, TypedDict


@dataclass(frozen=True)
class Tools:
    # Bound to one request. No records, clients or model weights on the compiled graph.
    choose: Callable[[list[str]], tuple[str, str]]
    similar: Callable[[], tuple[str, bool]]
    expand: Callable[[], str]
    classify: Callable[[], tuple[str, bool]]


class State(TypedDict):
    available: list[str]
    missing: bool
    has_rule: bool
    has_cases: bool
    conflict: bool
    steps: list[dict]
    choice: str
    by: str


def _select(state, tools):
    options = state["available"]
    if state["steps"]:
        # A second tool is deterministic, never another unbounded planner call.
        choice, by = ("classify" if "classify" in options else options[0]), "系统"
    else:
        choice, by = tools.choose(options.copy())
    if choice not in options:
        raise ValueError("调查工具超出允许范围")
    return {"choice": choice, "by": by, "available": [t for t in options if t != choice]}


def _step(state, detail):
    return [*state["steps"], {"tool": state["choice"], "by": state["by"], "detail": detail}]


def _similar(state, tools):
    detail, found = tools.similar()
    return {"has_cases": found, "steps": _step(state, detail)}


def _expand(state, tools):
    return {"steps": _step(state, tools.expand())}


def _classify(state, tools):
    detail, conflict = tools.classify()
    return {"conflict": state["conflict"] or conflict, "steps": _step(state, detail)}


_ACTIONS = {"similar": _similar, "expand": _expand, "classify": _classify}


def _next(state):
    # Verification before the graph counts as the first of three investigation steps.
    if (len(state["steps"]) >= 2 or not state["available"]
            or (state["missing"] and state["has_cases"])
            or (state["choice"] == "classify" and state["has_rule"] and not state["conflict"])):
        return "done"
    return "select"


@lru_cache(maxsize=1)
def _compile():
    # Lazy imports keep the existing offline runtime usable without the dev dependency.
    from langgraph.graph import START, END, StateGraph
    from langgraph.runtime import Runtime

    def node(action):
        def run(state: State, runtime: Runtime[Tools]):
            return action(state, runtime.context)
        return run

    graph = StateGraph(State, context_schema=Tools)
    graph.add_node("select", node(_select))
    graph.add_edge(START, "select")
    for name, action in _ACTIONS.items():
        graph.add_node(name, node(action))
        graph.add_conditional_edges(name, _next, {"select": "select", "done": END})
    graph.add_conditional_edges("select", lambda state: state["choice"], list(_ACTIONS))
    return graph.compile()


def run_investigation(tools: Tools, *, missing, has_rule, has_cases, conflict):
    options = ["similar", "expand"] if missing or has_rule else ["expand", "similar"]
    if not missing:
        options.append("classify")
    state = State(available=options, missing=missing, has_rule=has_rule, has_cases=has_cases,
                  conflict=conflict, steps=[], choice="", by="")
    if os.getenv("TAGLOOP_LANGGRAPH", "1") != "0":
        try:
            from langsmith import tracing_context
            workflow = _compile()
        except ImportError:
            logging.getLogger(__name__).warning("LangGraph unavailable, using local routing")
        else:
            # Don't export traces, even when a developer has enabled LangSmith globally.
            with tracing_context(enabled=False):
                result = workflow.invoke(state, context=tools, config={"recursion_limit": 6})
            return result["steps"], result["conflict"], "langgraph"

    # Do not retry a partially executed graph. Both routes share the same checks.
    for _ in range(2):
        state.update(_select(state, tools))
        state.update(_ACTIONS[state["choice"]](state, tools))
        if _next(state) == "done":
            break
    return state["steps"], state["conflict"], "python"
