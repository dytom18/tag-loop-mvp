"""The graph can route a request but cannot invent a tool, grade, or approval."""
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from src.investigation_graph import Tools, run_investigation


def run(first, *, missing=False, found=False, mismatch=False, name="CRM"):
    def choose(options):
        return first, name

    tools = Tools(choose, lambda: (name, found), lambda: name, lambda: (name, mismatch))
    return run_investigation(tools, missing=missing, has_rule=True, has_cases=False, conflict=False)


class InvestigationGraphTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, TAGLOOP_LANGGRAPH="1"))

    def test_graph_selects_only_allowed_tools_and_stops_when_ready(self):
        steps, conflict, engine = run("classify")
        self.assertEqual(engine, "langgraph")
        self.assertFalse(conflict)
        self.assertEqual([s["tool"] for s in steps], ["classify"])
        with self.assertRaises(ValueError):
            run("classify", missing=True)
        with self.assertRaises(ValueError):
            run("publish")

    def test_same_limits_and_outcomes_when_disabled_or_missing(self):
        for tool, kwargs, expected in [
            ("similar", {"missing": True, "found": True}, ["similar"]),
            ("expand", {"missing": True}, ["expand", "similar"]),
            ("classify", {"mismatch": True}, ["classify", "similar"]),
            ("similar", {}, ["similar", "classify"]),
        ]:
            graph = run(tool, **kwargs)
            self.assertEqual([step["tool"] for step in graph[0]], expected)
            with patch.dict(os.environ, TAGLOOP_LANGGRAPH="0"):
                local = run(tool, **kwargs)
            with patch("src.investigation_graph._compile", side_effect=ImportError):
                unavailable = run(tool, **kwargs)
            self.assertEqual(graph[:2], local[:2])
            self.assertEqual(unavailable, local)
            self.assertEqual(local[2], "python")

    def test_concurrent_records_do_not_share_tools(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = {name: pool.submit(run, "similar", name=name) for name in ("CRM", "人事", "财务", "零售")}
            for name, job in jobs.items():
                steps, _, engine = job.result()
                self.assertEqual(engine, "langgraph")
                self.assertEqual([step["detail"] for step in steps], [name, name])
