"""Score a fixed set of short, exact-answer chat tasks."""

import json
from unicodedata import normalize
from urllib.request import Request

CHAT_SETTINGS = {
    "temperature": 0, "seed": 42, "max_tokens": 96, "cache_prompt": False,
    "chat_template_kwargs": {"enable_thinking": False},
}
SYSTEM_PROMPT = "Return only the requested answer. No explanation, quotes, or markdown unless required."


def load_suite(data):
    suite = json.loads(data)
    if not isinstance(suite, dict) or not isinstance(suite.get("title"), str):
        raise ValueError("Suite must contain a title and a nonempty task list")
    tasks = suite.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("Suite must contain a title and a nonempty task list")
    for task in tasks:
        if not isinstance(task, dict) or not all(
            isinstance(task.get(field), str) and task[field].strip()
            for field in ("id", "prompt", "answer")
        ):
            raise ValueError("Each task needs a nonempty id, prompt, and answer")
    if len({task["id"] for task in tasks}) != len(tasks):
        raise ValueError("Suite task IDs must be unique")
    return suite


def grade(answer, expected):
    return normalize("NFC", answer.strip()) == normalize("NFC", expected)


def evaluate(http, url, suite):
    results = []
    for task in suite["tasks"]:
        body = {
            **CHAT_SETTINGS,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": task["prompt"]},
            ],
        }
        request = Request(
            url + "/v1/chat/completions", json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        with http.open(request, timeout=180) as response:
            choice = json.load(response)["choices"][0]
        answer = choice["message"].get("content") or ""
        results.append({
            "id": task["id"], "answer": answer,
            "correct": grade(answer, task["answer"]), "finish_reason": choice["finish_reason"],
        })
    return results
