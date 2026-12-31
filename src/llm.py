"""OpenAI-compatible chat wrapper: temperature 0, retries with back-off, on-disk cache keyed by the full request."""
import hashlib
import json
import os
import re
import time
from pathlib import Path


def loads_json(content: str):
    """Parse a JSON object from model output, tolerating ```json fences and text around the object."""
    t = (content or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.S).strip()
    try:
        return json.loads(t)
    except ValueError:
        m = re.search(r"\{.*\}", t, re.S)
        if not m:
            raise
        return json.loads(m.group(0))


class CachedLLM:
    def __init__(self, model, cache_dir, base_url=None, api_key_env="OPENAI_API_KEY",
                 temperature=0, retries=3, sleep=time.sleep):
        self.model, self.base_url, self.temperature = model, base_url, temperature
        self.retries, self.sleep = retries, sleep
        self.dir = Path(cache_dir) / "llm"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.api_key_env = api_key_env
        self._client = None

    def _client_(self):
        if self._client is None:
            from openai import OpenAI
            key = os.environ.get(self.api_key_env)
            if not key:
                raise RuntimeError(f"environment variable {self.api_key_env} is not set (put it in .env)")
            self._client = OpenAI(api_key=key, base_url=self.base_url)
        return self._client

    def _key(self, messages):
        raw = json.dumps([self.model, self.base_url, self.temperature, messages], ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def __call__(self, messages, json_mode=True):
        path = self.dir / f"{self._key(messages)}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        kw = {"response_format": {"type": "json_object"}} if json_mode else {}
        for attempt in range(1, self.retries + 1):
            try:
                r = self._client_().chat.completions.create(
                    model=self.model, messages=messages, temperature=self.temperature, **kw)
                break
            except Exception:
                if attempt == self.retries:
                    raise
                self.sleep(2 ** attempt)
        out = {"content": r.choices[0].message.content,
               "usage": r.usage.model_dump() if r.usage else {}, "model": r.model}
        path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        return out


def build_llm(cfg):
    c = cfg["llm"]
    return CachedLLM(c["model"], cfg["paths"]["cache"], c.get("base_url"), c["api_key_env"],
                     c.get("temperature", 0), c.get("retries", 3))


def prompt_call(llm):
    """Adapter for modules that want a plain str -> str function (the FRL mapper)."""
    return lambda prompt: llm([{"role": "user", "content": prompt}])["content"]
