"""One small LLM interface plus a Gemini adapter (REST via urllib, no dependencies).

Messages are provider-neutral dicts:
  {"role": "user", "text": str, "images": [(mime, bytes), ...]}
  {"role": "assistant", "turn": Turn}                       # the Turn returned by complete()
  {"role": "tool", "results": [(ToolCall, text, [(mime, bytes), ...]), ...]}
Tools are {"name", "description", "parameters": <JSON schema object>}.

The API key is read from the environment or the repo's git-ignored .env. It is only ever held in memory and
sent in the x-goog-api-key header: it is never printed, logged or written.
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"

# USD per 1M tokens (input, output incl. thinking), standard paid tier, from ai.google.dev/gemini-api/docs/pricing
# on 2026-12-12. The pricing page also says Gemini 4 input is billed at 1.25x the tier base rate: estimate_cost
# leaves it out by default (list price); the run caps use INPUT_MULT so the estimate errs high.
PRICES = {
    "gemini-4-argon": (4.0, 20.0),  # deprecated, routes to carbon from 2026-12-15
    "gemini-4-carbon": (4.0, 20.0),
    "gemini-4-hydrogen": (1.5, 7.5),
    "gemini-4-neon": (3.0, 15.0),
}


INPUT_MULT = 1.25


def estimate_cost(model: str, input_tokens: int, output_tokens: int, input_mult: float = 1.0) -> float | None:
    """USD estimate, or None for a model with no known price."""
    if model not in PRICES:
        return None
    pin, pout = PRICES[model]
    return round((input_tokens * pin * input_mult + output_tokens * pout) / 1e6, 4)


class ProviderError(RuntimeError):
    pass


@dataclass
class ToolCall:
    name: str
    args: dict
    id: str | None = None


@dataclass
class Turn:
    text: str = ""
    calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0  # includes thinking tokens, as billed
    stop_reason: str = ""
    raw: Any = None  # provider-native content, echoed back verbatim on the next request


class Provider(Protocol):
    model: str

    def complete(self, system: str, messages: list[dict], tools: list[dict] | None = None, *,
                 max_output_tokens: int = 16384, json_output: bool = False, deadline: float | None = None) -> Turn: ...


def load_key(env_file: Path = ENV_FILE) -> str:
    key = os.environ.get("GEMINI_API_KEY")
    if not key and env_file.exists():
        for line in env_file.read_text().splitlines():
            name, _, value = line.strip().partition("=")
            if name == "GEMINI_API_KEY":
                key = value.strip().strip("'\"")
    if not key:
        raise ProviderError("GEMINI_API_KEY is not set (environment or .env)")
    return key


def _inline(mime: str, data: bytes) -> dict:
    return {"inlineData": {"mimeType": mime, "data": base64.b64encode(data).decode()}}


class Gemini:
    def __init__(self, model: str, api_key: str | None = None, *, thinking_level: str | None = None,
                 timeout: float = 600, retries: int = 3):
        self.model = model
        self._key = api_key or load_key()
        self.thinking_level = thinking_level
        self.timeout, self.retries = timeout, retries

    # -- message conversion -------------------------------------------------
    def _contents(self, messages: list[dict]) -> list[dict]:
        out = []
        for m in messages:
            if m["role"] == "user":
                parts = [{"text": m["text"]}] if m.get("text") else []
                parts += [_inline(*img) for img in m.get("images", [])]
                out.append({"role": "user", "parts": parts})
            elif m["role"] == "assistant":
                out.append(m["turn"].raw)  # verbatim, so thought signatures survive
            else:  # tool results: all function responses first, then any images
                parts, extra = [], []
                for call, text, images in m["results"]:
                    fr = {"name": call.name, "response": {"result": text}}
                    if call.id:
                        fr["id"] = call.id
                    parts.append({"functionResponse": fr})
                    extra += [{"text": f"(image from {call.name})"}] * bool(images) + [_inline(*i) for i in images]
                out.append({"role": "user", "parts": parts + extra})
        return out

    def _post(self, body: dict, deadline: float | None = None) -> dict:
        """POST with retries. With a deadline (time.time() value) each attempt's timeout is capped to the time
        left (at least 60 s) and no retry is started past it."""
        req = urllib.request.Request(
            f"{BASE_URL}/models/{self.model}:generateContent",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "x-goog-api-key": self._key},
        )
        last = ""
        for attempt in range(self.retries + 1):
            timeout = self.timeout if deadline is None else max(60, min(self.timeout, deadline - time.time()))
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}: {e.read().decode(errors='replace')[:1500]}"
                if e.code not in (429, 500, 502, 503, 504) or "limit: 0" in last:
                    break
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                last = f"network error: {e}"
            if deadline is not None and time.time() + 2 * 2**attempt >= deadline:
                last += " (wall-clock deadline reached, not retrying)"
                break
            time.sleep(2 * 2**attempt)
        raise ProviderError(f"{self.model}: {last.replace(self._key, '***')}")

    def complete(self, system, messages, tools=None, *, max_output_tokens=16384, json_output=False,
                 deadline=None) -> Turn:
        gen: dict = {"maxOutputTokens": max_output_tokens}
        if json_output:
            gen["responseMimeType"] = "application/json"
        if self.thinking_level:
            gen["thinkingConfig"] = {"thinkingLevel": self.thinking_level}
        body = {"systemInstruction": {"parts": [{"text": system}]}, "contents": self._contents(messages),
                "generationConfig": gen}
        if tools:
            body["tools"] = [{"functionDeclarations": tools}]
        data = self._post(body, deadline)
        cand = (data.get("candidates") or [{}])[0]
        content = cand.get("content") or {"role": "model", "parts": []}
        content.setdefault("role", "model")
        content.setdefault("parts", [])
        text, calls = [], []
        for p in content["parts"]:
            if p.get("thought"):
                continue
            if "text" in p:
                text.append(p["text"])
            if "functionCall" in p:
                fc = p["functionCall"]
                calls.append(ToolCall(fc["name"], fc.get("args") or {}, fc.get("id")))
        u = data.get("usageMetadata", {})
        out_tokens = u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)
        stop = cand.get("finishReason") or (f"blocked: {data['promptFeedback']}" if "promptFeedback" in data else "")
        return Turn("".join(text), calls, u.get("promptTokenCount", 0), out_tokens, stop, content)


def make_provider(model: str, **kw) -> Provider:
    if model.startswith("gemini-"):
        return Gemini(model, **kw)
    raise ProviderError(f"no adapter for model {model!r} yet (Gemini only in Phase 3)")
