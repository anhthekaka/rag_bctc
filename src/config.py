"""Load config.yaml and .env; resolve paths relative to the config file."""
from pathlib import Path

import yaml

REQUIRED = ("paths", "embedding", "chunk_tokens", "context_tokens", "llm", "winners")


def load_config(path="config.yaml"):
    path = Path(path).resolve()
    try:                                    # .env is optional
        from dotenv import load_dotenv
        load_dotenv(path.parent / ".env")
    except ImportError:
        pass
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        raise KeyError(f"{path.name}: missing keys {missing}")
    cfg["root"] = str(path.parent)
    cfg["paths"] = {k: str(path.parent / v) for k, v in cfg["paths"].items()}
    return cfg


def require_llm_model(cfg):
    if not cfg["llm"].get("model"):
        raise SystemExit("Set llm.model in config.yaml (and the API key in .env) before running a command that calls the LLM.")
    return cfg["llm"]["model"]
