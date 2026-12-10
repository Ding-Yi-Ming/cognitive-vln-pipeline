"""Shared API budget ledger for visual GPT mapping and review."""
import fcntl
import json
import os
from pathlib import Path
from ..io import append_jsonl

DEFAULT_GPT_MODEL = "gpt-6.1-terra"


class TeacherError(RuntimeError):
    pass

class Teacher:
    def __init__(self, mode, cfg, root, replay=None):
        self.mode, self.cfg, self.root = mode, cfg, Path(root)
        self.cache = Path(replay) if replay else self.root / "teacher_cache"
        self.model = cfg.get("model") or os.getenv("MAP_LLM_MODEL") or os.getenv("OPENAI_MODEL")
        if mode == "gpt" and not self.model:
            self.model = cfg.get("default_model") or DEFAULT_GPT_MODEL
        self.configured_model = self.model
        self.inbox = os.getenv("MAP_LLM_INTERACTIVE_DIR") if mode == "gpt" else None
        if self.inbox:
            self.model = "codex-interactive"
        self.base = os.getenv("MAP_LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        self.key = os.getenv("MAP_LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.ledger = self.root / "teacher_calls.jsonl"
        self.calls = 0
        self.cache_hits = 0
        self.fallbacks = 0
        self.results = []
        if mode == "gpt" and (not self.model or not (self.key or self.inbox) or cfg["max_calls_total"] <= 0):
            raise TeacherError("GPT requires a model, an API key and an explicitly positive call budget")
        if mode == "replay" and not self.cache.is_dir():
            raise TeacherError("replay requires an existing cache directory (--replay-cache)")


    def reserve(self, request_hash, model=None):
        with self.ledger.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            attempts = sum(json.loads(line)["event"] == "attempt" for line in self.ledger.open()) if self.ledger.exists() else 0
            if attempts >= self.cfg["max_calls_total"]:
                raise TeacherError("GPT request budget exhausted")
            ident = attempts + 1
            append_jsonl(self.ledger, {"event": "attempt", "request": request_hash, "id": ident,
                                       "model": model or self.model, "output_token_limit": self.cfg["max_output_tokens"]})
            self.calls += 1
            return ident
