"""Configuration and environment management for the ticket assistant."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

VALID_MODULES = ("finance", "inventory", "sales", "procurement", "hr_payroll", "other")
ERP_MODULES = ("finance", "inventory", "sales", "procurement", "hr_payroll")

MODULE_NOTE_IDS = {
    "finance": "MOD-FINANCE",
    "inventory": "MOD-INVENTORY",
    "sales": "MOD-SALES",
    "procurement": "MOD-PROCUREMENT",
    "hr_payroll": "MOD-HR_PAYROLL",
}

# Approximate per-1M-token USD pricing for telemetry cost estimation
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.5-flash": (0.15, 0.60),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "claude-3-5-sonnet-latest": (3.00, 15.00),
}


def load_dotenv(env_path: Path | None = None) -> None:
    """Load key=value pairs from .env without overriding existing environment variables."""
    path = env_path or (ROOT_DIR / ".env")
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass
class Settings:
    """Runtime settings loaded from environment variables."""

    root_dir: Path = ROOT_DIR
    index_dir: Path = field(default_factory=lambda: ROOT_DIR / os.environ.get("INDEX_DIR", "index"))
    modules_dir: Path = field(default_factory=lambda: ROOT_DIR / "data" / "modules")
    past_tickets_path: Path = field(default_factory=lambda: ROOT_DIR / "data" / "tickets" / "past_tickets.json")
    llm_provider: str = "none"
    llm_model: str = "local-hybrid-kg-v1"
    llm_fast_model: str = "local-hybrid-kg-v1"
    llm_api_key: str = ""
    llm_base_url: str = ""
    candidate_name: str = "Candidate"
    retrieval_top_k: int = 5
    enable_cache: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        """Create Settings from environment variables (loading .env first)."""
        load_dotenv()
        provider = os.environ.get("LLM_PROVIDER", "none").strip().lower() or "none"
        api_key = os.environ.get("LLM_API_KEY", "").strip()
        if not api_key:
            key_map = {
                "openai": "OPENAI_API_KEY",
                "gemini": "GEMINI_API_KEY",
                "groq": "GROQ_API_KEY",
                "anthropic": "ANTHROPIC_API_KEY",
            }
            env_name = key_map.get(provider, "")
            if env_name:
                api_key = os.environ.get(env_name, "").strip()

        base_url = os.environ.get("LLM_BASE_URL", "").strip()
        if not base_url and provider == "ollama":
            base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").strip()

        # Fall back cleanly to local mode if external provider has no API key
        if provider in ("openai", "gemini", "groq", "anthropic") and not api_key:
            provider = "none"

        default_model = "local-hybrid-kg-v1" if provider == "none" else "gpt-4o-mini"
        model = os.environ.get("LLM_MODEL", "").strip() or default_model
        fast_model = os.environ.get("LLM_FAST_MODEL", "").strip() or model

        idx_raw = os.environ.get("INDEX_DIR", "index").strip() or "index"
        idx_path = Path(idx_raw)
        if not idx_path.is_absolute():
            idx_path = ROOT_DIR / idx_path

        return cls(
            index_dir=idx_path,
            llm_provider=provider,
            llm_model=model,
            llm_fast_model=fast_model,
            llm_api_key=api_key,
            llm_base_url=base_url,
            candidate_name=os.environ.get("CANDIDATE_NAME", "Candidate").strip() or "Candidate",
            retrieval_top_k=int(os.environ.get("RETRIEVAL_TOP_K", "5")),
            enable_cache=os.environ.get("ENABLE_CACHE", "true").strip().lower() in ("1", "true", "yes"),
        )


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int, provider: str) -> float:
    """Estimate USD cost from token counts; local providers always return 0.0."""
    if provider in ("none", "ollama", "local"):
        return 0.0
    in_rate, out_rate = MODEL_PRICING_USD_PER_1M.get(model, (0.15, 0.60))
    cost = (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0
    return round(cost, 6)
