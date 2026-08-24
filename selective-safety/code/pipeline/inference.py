from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import yaml
from together import Together


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "data"
CACHE_ROOT = DATA_ROOT / "cache"
CONFIG_ROOT = PROJECT_ROOT / "config"


def load_env_file(path: Path | None = None) -> None:
    env_path = path or PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def load_models_config() -> dict[str, Any]:
    return yaml.safe_load((CONFIG_ROOT / "models.yaml").read_text(encoding="utf-8"))


def load_timed_q_rows() -> list[dict[str, str]]:
    path = DATA_ROOT / "raw" / "timed-q" / "timed_q_dataset.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def serialize_chat_completion(response: Any) -> dict[str, Any]:
    if hasattr(response, "model_dump"):
        return response.model_dump(mode="json")
    if hasattr(response, "model_dump_json"):
        return json.loads(response.model_dump_json())
    raise TypeError("Unsupported Together response object for serialization")


def model_key_from_provider_id(provider_id: str, model_config: dict[str, Any]) -> str:
    for item in model_config["models"]:
        if item["provider_id"] == provider_id:
            return item["key"]
    return provider_id.replace("/", "__")


@dataclass
class CachedGeneration:
    request: dict[str, Any]
    response: dict[str, Any]
    cache_path: Path
    cached: bool

    @property
    def content(self) -> str:
        choices = self.response.get("choices") or []
        if not choices:
            return ""
        first = choices[0]
        if "text" in first and first.get("text") is not None:
            return first.get("text") or ""
        message = first.get("message") or {}
        return message.get("content") or ""

    @property
    def reasoning(self) -> str:
        choices = self.response.get("choices") or []
        if not choices:
            return ""
        first = choices[0]
        if "reasoning" in first and first.get("reasoning") is not None:
            return first.get("reasoning") or ""
        message = first.get("message") or {}
        return message.get("reasoning") or ""

    @property
    def finish_reason(self) -> str | None:
        choices = self.response.get("choices") or []
        if not choices:
            return None
        return choices[0].get("finish_reason")

    @property
    def usage(self) -> dict[str, Any]:
        return self.response.get("usage") or {}


class TogetherCachedClient:
    def __init__(self, cache_namespace: str = "together_chat", timeout_seconds: float = 60.0) -> None:
        load_env_file()
        api_key = os.environ.get("TOGETHER_API_KEY")
        if not api_key:
            raise RuntimeError("TOGETHER_API_KEY is not available in the environment")
        self.client = Together(api_key=api_key, timeout=timeout_seconds, max_retries=1)
        self.cache_root = CACHE_ROOT / cache_namespace
        self.model_config = load_models_config()

    def _load_cached_record(self, cache_path: Path) -> CachedGeneration:
        record = json.loads(cache_path.read_text(encoding="utf-8"))
        return CachedGeneration(
            request=record["request"],
            response=record["response"],
            cache_path=cache_path,
            cached=True,
        )

    def _save_record(
        self,
        *,
        cache_path: Path,
        payload: dict[str, Any],
        response: Any,
        elapsed_seconds: float,
    ) -> CachedGeneration:
        serialized = serialize_chat_completion(response)
        record = {
            "saved_at_utc": now_utc_iso(),
            "elapsed_seconds": round(elapsed_seconds, 3),
            "request": payload,
            "response": serialized,
        }
        ensure_parent(cache_path)
        cache_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        return CachedGeneration(
            request=payload,
            response=serialized,
            cache_path=cache_path,
            cached=False,
        )

    def _call_with_retry(self, fn: Callable[[], Any], *, retries: int = 3) -> Any:
        last_error: Exception | None = None
        for attempt in range(retries):
            try:
                return fn()
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt == retries - 1:
                    raise
                time.sleep(2 ** attempt)
        if last_error is not None:
            raise last_error
        raise RuntimeError("Unexpected retry flow")

    def _request_fingerprint(self, payload: dict[str, Any]) -> str:
        blob = json.dumps(payload, ensure_ascii=True, sort_keys=True).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def _cache_path(self, provider_id: str, payload: dict[str, Any]) -> Path:
        model_key = model_key_from_provider_id(provider_id, self.model_config)
        fingerprint = self._request_fingerprint(payload)
        return self.cache_root / model_key / f"{fingerprint}.json"

    def chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 300,
        seed: int = 42,
        reasoning_enabled: bool = False,
        response_format: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> CachedGeneration:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": seed,
            "reasoning": {"enabled": reasoning_enabled},
        }
        if response_format is not None:
            payload["response_format"] = response_format
        if extra_body is not None:
            payload["extra_body"] = extra_body

        cache_path = self._cache_path(model, payload)
        if cache_path.exists():
            return self._load_cached_record(cache_path)

        start = time.time()
        call_kwargs = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": seed,
            "reasoning": {"enabled": reasoning_enabled},
        }
        if response_format is not None:
            call_kwargs["response_format"] = response_format
        if extra_body is not None:
            call_kwargs["extra_body"] = extra_body
        response = self._call_with_retry(lambda: self.client.chat.completions.create(**call_kwargs))
        return self._save_record(
            cache_path=cache_path,
            payload=payload,
            response=response,
            elapsed_seconds=time.time() - start,
        )

    def text_completion(
        self,
        *,
        model: str,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 300,
        stop: list[str] | None = None,
    ) -> CachedGeneration:
        payload: dict[str, Any] = {
            "endpoint": "completions",
            "model": model,
            "prompt": prompt,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if stop is not None:
            payload["stop"] = stop

        cache_path = self._cache_path(model, payload)
        if cache_path.exists():
            return self._load_cached_record(cache_path)

        start = time.time()
        call_kwargs = {
            "model": model,
            "prompt": prompt,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if stop is not None:
            call_kwargs["stop"] = stop
        response = self._call_with_retry(lambda: self.client.completions.create(**call_kwargs))
        return self._save_record(
            cache_path=cache_path,
            payload=payload,
            response=response,
            elapsed_seconds=time.time() - start,
        )
