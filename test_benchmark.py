import hashlib
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from benchmark import complete, read_buffers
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


class BufferTests(unittest.TestCase):
    def test_model_buffers_on_same_device_are_added(self):
        log = """Vulkan0 model buffer size = 250.25 MiB
Vulkan0 model buffer size = 149.75 MiB
CPU_Mapped model buffer size = 712.50 MiB
CPU_Mapped model buffer size = 287.50 MiB
Vulkan0 KV buffer size = 42.00 MiB
Vulkan_Host compute buffer size = 7.00 MiB"""
        self.assertEqual(read_buffers(log, "Vulkan0"), (
            {"model": 400, "KV": 42}, {"CPU_Mapped": 1000},
        ))


class PublishedDeviceTests(unittest.TestCase):
    def test_device_manifests_match_their_benchmark_reports(self):
        docs = Path(__file__).parent / "docs"
        suite_bytes = (docs / "data/tasks.json").read_bytes()
        suite_hash = hashlib.sha256(suite_bytes).hexdigest()
        tasks = json.loads(suite_bytes)["tasks"]
        task_ids = {task["id"] for task in tasks}
        devices = json.loads((docs / "data/devices.json").read_text())
        self.assertTrue(devices)
        self.assertEqual(len({device["id"] for device in devices}), len(devices))
        seen_reports = set()
        for device in devices:
            entries = json.loads((docs / device["models"]).read_text())
            self.assertTrue(entries, device["id"])
            for entry in entries:
                with self.subTest(device=device["id"], result=entry["result"]):
                    report_path = (docs / entry["result"]).resolve()
                    self.assertNotIn(report_path, seen_reports)
                    seen_reports.add(report_path)
                    report = json.loads(report_path.read_text())
                    self.assertEqual(report["gpu"], device["gpu"])
                    self.assertEqual(report["suite"]["sha256"], suite_hash)
                    run = next(run for run in report["results"] if run.get("reserved_context_tokens") == 8192)
                    self.assertEqual(len(run["runs"]), 5)
                    self.assertEqual(len(run["quality"]), len(task_ids))
                    self.assertEqual({item["id"] for item in run["quality"]}, task_ids)
