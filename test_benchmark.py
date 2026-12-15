import io
import unittest
from unittest.mock import patch

from benchmark import complete
from evaluate import grade, load_suite


class CompletionTests(unittest.TestCase):
    def test_first_token_and_final_timings(self):
        stream = io.BytesIO(
            b'data: {"tokens": [], "stop": false}\n\n'
            b'data: {"tokens": [123], "stop": false}\n\n'
            b'data: {"stop": true, "timings": {"prompt_n": 14, "predicted_n": 128,'
            b' "predicted_per_second": 70.5}}\n\n'
        )
        with patch("benchmark.LOCAL_HTTP.open", return_value=stream), patch(
            "benchmark.time.perf_counter", side_effect=[1.0, 1.0625]
        ):
            result = complete("http://127.0.0.1:1234")
        self.assertEqual(result, {
            "first_token_ms": 62.5, "prompt_tokens": 14, "generated_tokens": 128,
            "tokens_per_second": 70.5,
        })

    def test_incomplete_stream_fails(self):
        stream = io.BytesIO(b'data: {"tokens": [123], "stop": false}\n\n')
        with patch("benchmark.LOCAL_HTTP.open", return_value=stream):
            with self.assertRaisesRegex(RuntimeError, "token count and timings"):
                complete("http://127.0.0.1:1234")


class EvaluationTests(unittest.TestCase):
    def test_grading_preserves_case_and_internal_spacing(self):
        self.assertTrue(grade("  mie\u0301rcoles\n", "miércoles"))
        self.assertFalse(grade("A| b", "A|b"))
        self.assertFalse(grade("a|b", "A|b"))

    def test_duplicate_task_ids_fail_at_setup(self):
        task = '{"id":"repeat","prompt":"Answer X","answer":"X"}'
        with self.assertRaisesRegex(ValueError, "IDs must be unique"):
            load_suite(f'{{"title":"Example","tasks":[{task},{task}]}}'.encode())
