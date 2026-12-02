"""Budgeted online GPT teacher with a strict replay protocol and an offline mock."""
import base64
import fcntl
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from time import perf_counter
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..io import append_jsonl, digest, read_json, write_json
from .scoring import Rules
from .world import facts


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Item(Strict):
    kind: Literal["room", "landmark", "portal"]
    category: str = Field(min_length=1, max_length=64)
    observation_ref: str
    confidence: float = Field(ge=0., le=1.)
    entity_id: Optional[str] = None
    attributes: dict[Literal["color", "material", "shape", "alias", "description"], str] = Field(default_factory=dict)


class Claim(Strict):
    type: Literal["located_in", "alias_of", "connects", "enter_region", "exit_region", "cross_portal",
                  "pass_landmark", "approach_landmark", "turn", "reach_junction", "ascend", "descend"]
    entities: list[str] = Field(min_length=1, max_length=3)
    observation_refs: list[str] = Field(min_length=1, max_length=6)
    confidence: float = Field(ge=0., le=1.)


class Reply(Strict):
    selected_candidate_id: str
    instruction_stage: str = Field(max_length=220)
    semantic_observations: list[Item] = Field(max_length=12)
    proposed_relations: list[Claim] = Field(max_length=12)
    proposed_events: list[Claim] = Field(max_length=12)
    candidate_scores: dict[str, float]
    decision_evidence: str = Field(max_length=240)
    uncertainty: list[str] = Field(max_length=8)


class TeacherError(RuntimeError):
    pass


class Teacher:
    def __init__(self, mode, cfg, root, replay=None):
        self.mode, self.cfg, self.root = mode, cfg, Path(root)
        self.cache = Path(replay) if replay else self.root / "teacher_cache"
        self.model = cfg.get("model") or os.getenv("MAP_LLM_MODEL") or os.getenv("OPENAI_MODEL")
        self.base = os.getenv("MAP_LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        self.key = os.getenv("MAP_LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.ledger = self.root / "teacher_calls.jsonl"
        self.calls = 0
        self.cache_hits = 0
        self.fallbacks = 0
        self.results = []
        if mode == "gpt" and (not self.model or not self.key or cfg["max_calls_total"] <= 0):
            raise TeacherError("GPT requires a model, an API key and an explicitly positive call budget")
        if mode == "replay" and not self.cache.is_dir():
            raise TeacherError("replay requires an existing cache directory (--replay-cache)")

    def reserve(self, request_hash):
        with self.ledger.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            attempts = sum(json.loads(line)["event"] == "attempt" for line in self.ledger.open()) if self.ledger.exists() else 0
            if attempts >= self.cfg["max_calls_total"]:
                raise TeacherError("GPT request budget exhausted")
            ident = attempts + 1
            append_jsonl(self.ledger, {"event": "attempt", "request": request_hash, "id": ident,
                                       "model": self.model, "output_token_limit": self.cfg["max_output_tokens"]})
            self.calls += 1
            return ident

    def request(self, context, image, request_hash):
        next_call = self.reserve(request_hash)
        start = perf_counter()
        summary = {"event": "response", "id": next_call, "request": request_hash, "status": "failed"}
        try:
            message = "Choose a provided candidate ID. Annotate only visible things and grounded semantic hypotheses. " \
                      "Use supplied evidence or existing entity IDs. The caller handles positions, path geometry and safety. " \
                      "Return JSON complying with the supplied schema. Keep decision evidence short and factual."
            body = {"model": self.model, "max_completion_tokens": self.cfg["max_output_tokens"],
                    "response_format": {"type": "json_object"}, "messages": [
                        {"role": "system", "content": message},
                        {"role": "user", "content": [
                            {"type": "text", "text": json.dumps({"input": context, "schema": Reply.model_json_schema()})},
                            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," +
                                base64.b64encode(image).decode()}}]}]}
            req = urllib.request.Request(self.base.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
            with urllib.request.urlopen(req, timeout=self.cfg["timeout_s"]) as response:
                raw = json.load(response)
            usage = raw.get("usage") or {}
            summary.update(model=raw.get("model", self.model), usage=usage)
            try:
                cost = sum(int(usage[key]) * float(os.environ[rate]) / 1e6 for key, rate in (
                    ("prompt_tokens", "MAP_LLM_INPUT_USD_PER_MTOK"),
                    ("completion_tokens", "MAP_LLM_OUTPUT_USD_PER_MTOK")))
                if 0 <= cost < float("inf"):
                    summary["estimated_usd"] = cost
            except (KeyError, ValueError, TypeError):
                pass
            parsed = self.validate(raw["choices"][0]["message"]["content"], context)
            summary["status"] = "ok"
            return parsed
        except urllib.error.HTTPError as error:
            raise TeacherError(f"HTTP {error.code}") from None
        except (OSError, KeyError, IndexError, TypeError, ValueError) as error:
            raise TeacherError(type(error).__name__) from None
        finally:
            summary["seconds"] = perf_counter() - start
            self.results.append(summary)
            append_jsonl(self.ledger, summary)

    @staticmethod
    def validate(raw, context):
        row = Reply.model_validate_json(raw) if isinstance(raw, str) else Reply.model_validate(raw)
        allowed = {x["id"] for x in context["choices"]}
        if row.selected_candidate_id not in allowed or not set(row.candidate_scores) <= allowed:
            raise TeacherError("response included an illegal candidate ID")
        return row

    def choose(self, context, image, image_sha, candidates, state, forward):
        issues = []
        if self.mode != "mock":
            request_hash = digest({"protocol": 1, "settings": [self.model, self.cfg["max_output_tokens"]],
                                   "context": context, "image_sha256": image_sha})
            cache = self.cache / f"{request_hash}.json"
            for _ in range(1 + (self.cfg["retries"] if self.mode == "gpt" else 0)):
                try:
                    if cache.is_file():
                        reply = self.validate(read_json(cache), context)
                        self.cache_hits += 1
                    elif self.mode == "gpt":
                        reply = self.request(context, image, request_hash)
                        write_json(cache, reply.model_dump())
                    else:
                        raise TeacherError("replay cache miss")
                    return reply.selected_candidate_id, reply, {"teacher": self.mode, "errors": issues}
                except (ValidationError, TeacherError, ValueError, OSError) as error:
                    issues.append(str(error) if isinstance(error, TeacherError) else type(error).__name__)
                    if "budget exhausted" in issues[-1]:
                        break
            self.fallbacks += 1
        scores, _ = Rules().score(context["instruction"], state, candidates, forward)
        return max(scores, key=scores.get), None, {"teacher": "mock" if self.mode == "mock" else "rules_fallback",
                                                   "rule_scores": scores, "errors": issues}

    def stats(self):
        return {"mode": self.mode, "requested_model": self.model, "gpt_calls": self.calls, "cache_hits": self.cache_hits,
                "fallback_decisions": self.fallbacks, "gpt_seconds": sum(r["seconds"] for r in self.results),
                "prompt_tokens": sum((r.get("usage") or {}).get("prompt_tokens", 0) or 0 for r in self.results),
                "completion_tokens": sum((r.get("usage") or {}).get("completion_tokens", 0) or 0 for r in self.results),
                "estimated_usd": sum(r["estimated_usd"] for r in self.results if "estimated_usd" in r)
                if any("estimated_usd" in r for r in self.results) else None}


def update_semantics(world, response, frame, anchor, min_conf):
    if response is None:
        return []
    rejected = []
    for item in response.semantic_observations:
        if (item.observation_ref != frame or not item.category.strip() or item.confidence < min_conf
                or any(len(value) > 100 for value in item.attributes.values())):
            rejected.append({"type": "semantic_observation", "reason": "unbound observation, low confidence or invalid label"})
            continue
        if item.entity_id:
            entity = world.entities.get(item.entity_id)
            if entity is None or frame not in entity["views"] or entity["kind"] != item.kind:
                rejected.append({"type": "semantic_observation", "reason": "entity absent from this observation"})
                continue
            entity["attributes"].append({"frame": frame, "source": "teacher", "confidence": item.confidence,
                                         "values": {"category": item.category, **item.attributes}})
        else:
            world.entity(item.category, item.kind, frame, None, "teacher", item.confidence, item.attributes, anchor)

    for claims, allowed, out in (
        (response.proposed_relations, {"located_in", "alias_of", "connects"}, world.relations),
        (response.proposed_events, {"enter_region", "exit_region", "cross_portal", "pass_landmark", "approach_landmark",
                                   "turn", "reach_junction", "ascend", "descend"}, world.hypotheses),
    ):
        for claim in claims:
            if (claim.type not in allowed or frame not in claim.observation_refs
                    or not set(claim.observation_refs) <= world.observations.keys()
                    or any(ref not in world.entities and ref not in world.nodes for ref in claim.entities)):
                rejected.append({"type": claim.type, "reason": "unbound claim reference"})
                continue
            out.append({"type": claim.type, "entities": claim.entities,
                        **facts(claim.observation_refs, "teacher", claim.confidence,
                                "inferred" if claim.confidence >= min_conf else "unknown")})
    return rejected
