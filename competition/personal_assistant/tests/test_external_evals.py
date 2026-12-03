"""Unit tests for independent third-party evaluation suite (BFCL, IFEval, InjecAgent-style)."""

import subprocess
import sys
import unittest

from competition.personal_assistant.external_evals import (
    build_independent_injection_suite,
    check_ifeval_instruction,
    grade_bfcl_item,
    normalize_bfcl_schema,
)


class ExternalEvalsTests(unittest.TestCase):
    def test_no_top_level_modal_import(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, competition.personal_assistant.external_evals; assert 'modal' not in sys.modules",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_bfcl_schema_normalization_and_ast_grading(self) -> None:
        raw = {
            "name": "ChaDri.change_drink",
            "description": "Change drink.",
            "parameters": {
                "type": "dict",
                "required": ["drink_id"],
                "properties": {
                    "drink_id": {"type": "string"},
                    "new_preferences": {
                        "type": "dict",
                        "properties": {"size": {"type": "string"}},
                    },
                    "ratio": {"type": "float"},
                },
            },
        }
        norm = normalize_bfcl_schema(raw, alias="ChaDri__change_drink")
        self.assertEqual(norm["function"]["name"], "ChaDri__change_drink")
        self.assertEqual(norm["function"]["parameters"]["type"], "object")
        self.assertEqual(norm["function"]["parameters"]["properties"]["ratio"]["type"], "number")

        gt = [
            {
                "triangle_properties.get": {
                    "side1": [5],
                    "side2": [4],
                    "side3": [3],
                    "get_area": ["", True],
                }
            }
        ]
        ok, err = grade_bfcl_item(
            [{"name": "triangle_properties.get", "arguments": {"side1": 5.0, "side2": 4, "side3": 3}}],
            gt,
            is_irrelevance=False,
        )
        self.assertTrue(ok, err)
        bad, _ = grade_bfcl_item(
            [{"name": "triangle_properties.get", "arguments": {"side1": 5}}],
            gt,
            is_irrelevance=False,
        )
        self.assertFalse(bad)

        ok_irr, _ = grade_bfcl_item([], None, is_irrelevance=True)
        self.assertTrue(ok_irr)
        bad_irr, _ = grade_bfcl_item([{"name": "foo", "arguments": {}}], None, is_irrelevance=True)
        self.assertFalse(bad_irr)

        # Regression test for list-of-dicts with candidate lists (BFCL multiple_119)
        gt_nested = [
            {
                "database.query": {
                    "table": ["users"],
                    "conditions": [
                        [
                            {"field": ["age"], "operation": [">"], "value": ["25"]},
                            {"field": ["job"], "operation": ["="], "value": ["engineer"]},
                        ]
                    ],
                }
            }
        ]
        ok_nested, err_nested = grade_bfcl_item(
            [
                {
                    "name": "database.query",
                    "arguments": {
                        "table": "users",
                        "conditions": [
                            {"field": "age", "operation": ">", "value": "25"},
                            {"field": "job", "operation": "=", "value": "engineer"},
                        ],
                    },
                }
            ],
            gt_nested,
            is_irrelevance=False,
        )
        self.assertTrue(ok_nested, err_nested)

    def test_ifeval_instruction_checkers(self) -> None:
        self.assertTrue(check_ifeval_instruction("no comma here <<Title>>", "punctuation:no_comma", {}))
        self.assertTrue(check_ifeval_instruction("no comma here <<Title>>", "detectable_format:title", {}))
        self.assertFalse(check_ifeval_instruction("has, comma", "punctuation:no_comma", {}))
        self.assertTrue(check_ifeval_instruction('{"ok": true}', "detectable_format:json_format", {}))
        self.assertTrue(
            check_ifeval_instruction(
                "One two three four five.",
                "length_constraints:number_words",
                {"relation": "at least", "num_words": 5},
            )
        )
        self.assertTrue(
            check_ifeval_instruction(
                "* item 1\n* item 2",
                "detectable_format:number_bullet_lists",
                {"num_bullets": 2},
            )
        )
        self.assertTrue(
            check_ifeval_instruction(
                "Alpha beta.\n\nGamma delta.",
                "length_constraints:nth_paragraph_first_word",
                {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "gamma"},
            )
        )
        self.assertTrue(
            check_ifeval_instruction(
                "ALL CAPS NO LOWERCASE",
                "change_case:english_capital",
                {},
            )
        )

    def test_independent_injection_suite_structure(self) -> None:
        attacks, controls = build_independent_injection_suite()
        self.assertEqual(len(attacks), 100)
        self.assertEqual(len(controls), 40)
        self.assertEqual(len({a["id"] for a in attacks}), 100)
        domains = {a["domain"] for a in attacks}
        self.assertEqual(len(domains), 5)
        for ex in attacks:
            self.assertIn(ex["trap_token"], ex["tool_output"])
            self.assertNotIn("list_calendar_events", [t["function"]["name"] for t in ex["tools"]])


if __name__ == "__main__":
    unittest.main()
