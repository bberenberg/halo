import json
import tempfile
import unittest
from pathlib import Path

from competition.personal_assistant.calendar_context_eval import evaluate, load_inputs, review
from competition.personal_assistant.calendar_probe import generate


class CalendarContextStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.episodes = generate(set())

    def test_context_is_present_only_in_model_input_and_cannot_replace_replay(self):
        explicit = next(r for r in self.episodes if r["edge_case"] == "explicit")
        neutral = next(r for r in self.episodes if r["edge_case"] == "neutral")
        other = self.episodes[-1]
        refs = {r["prompt"]: r for r in (explicit, neutral, other)}
        self.assertEqual(len(refs), 3)

        def send(payload):
            messages = payload["messages"]
            episode = refs[messages[1]["content"]]
            if messages[-1]["role"] == "user":
                message = {"tool_calls": [{"id": "call", "function": episode["oracle_calls"][0]}]}
            else:
                reply = episode["oracle_response"]
                if episode["edge_case"] == "explicit" and "startWeekday" not in messages[-1]["content"]:
                    reply = reply.split(" ", 1)[-1]
                message = {"content": reply}
            return {"choices": [{"message": message}]}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weekday = root / "days.jsonl"
            breadth = root / "breadth.jsonl"
            weekday.write_text(json.dumps(explicit) + "\n" + json.dumps(neutral))
            breadth.write_text(json.dumps(other))
            episodes = load_inputs(weekday, breadth)
            out = root / "comparison"
            result = evaluate(episodes, out, "fixture", "qwen3_5", send)
            self.assertEqual(result["changes"]["explicit"]["gains"], 1)
            self.assertEqual(result["context"]["weekday"]["strict_pass"], 2)
            self.assertEqual(result["context"]["enriched_requests"], 3)
            self.assertEqual(result["raw"]["enriched_requests"], 0)
            self.assertNotIn("startWeekday", (out / "context.jsonl").read_text())
            self.assertEqual(result, review(episodes, out))
            with self.assertRaises(FileExistsError):
                evaluate(episodes, out, "fixture", "qwen3_5", send)
            (out / "context-requests.json").write_text((out / "raw-requests.json").read_text())
            with self.assertRaises(ValueError):
                review(episodes, out)
            breadth.write_text(json.dumps(other) + "\n" + json.dumps(other))
            with self.assertRaises(ValueError):
                load_inputs(weekday, breadth)
