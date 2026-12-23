import tempfile
import unittest
from pathlib import Path

from gecflow_c.formal_bindings import (
    build_runtime_bindings,
    validate_binding_rows,
)
from gecflow_c.formal_proposers import source_candidate


class CharacterTokenizer:
    """Small deterministic tokenizer fixture for binding-index unit tests."""

    def __call__(self, text, add_special_tokens, return_offsets_mapping):
        return {
            "input_ids": [ord(char) for char in text],
            "offset_mapping": [(index, index + 1) for index in range(len(text))],
        }


class SourceCandidateTests(unittest.TestCase):
    def test_proposes_tokens_after_longest_matching_suffix(self):
        self.assertEqual(
            source_candidate([9, 2, 3], [1, 2, 3, 4, 5], 2, 4, 4),
            [4, 5],
        )

    def test_returns_empty_when_suffix_has_no_successor(self):
        self.assertEqual(
            source_candidate([4, 5], [1, 2, 3, 4, 5], 2, 4, 4),
            [],
        )

    def test_returns_empty_when_there_is_no_suffix_match(self):
        self.assertEqual(
            source_candidate([8, 9], [1, 2, 3, 4, 5], 2, 4, 4),
            [],
        )


class BindingTests(unittest.TestCase):
    def test_binding_uses_offsets_from_the_complete_rendered_prompt(self):
        tokenizer = CharacterTokenizer()
        template = "prefix<{text}>suffix"
        source = "A B"
        prompt = template.replace("{text}", source)

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "bindings.json"
            _, rows = build_runtime_bindings(
                tokenizer, [prompt], [source], template, output
            )

        self.assertEqual(rows[0]["source_token_ids"], [ord("A"), ord(" "), ord("B")])
        self.assertTrue(validate_binding_rows(rows, [prompt], [source], tokenizer))

    def test_binding_validation_rejects_a_prompt_token_mismatch(self):
        tokenizer = CharacterTokenizer()
        template = "prefix<{text}>suffix"
        source = "example"
        prompt = template.replace("{text}", source)
        row = {
            "prompt_token_ids": [0],
            "source_token_ids": [1],
            "source_start": 0,
            "source_end": 1,
        }
        with self.assertRaisesRegex(AssertionError, "prompt token mismatch"):
            validate_binding_rows([row], [prompt], [source], tokenizer)


if __name__ == "__main__":
    unittest.main()
