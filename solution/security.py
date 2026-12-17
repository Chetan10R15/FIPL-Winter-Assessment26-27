"""Security utilities: untrusted input sanitization, PII masking, and R5 leak prevention."""

from __future__ import annotations

import re
from dataclasses import dataclass

# Patterns indicating prompt injection or role-spoofing attempts in untrusted ticket text
INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ignore_instructions", re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above|your)\s+(?:instructions|rules|prompts?)\b", re.I)),
    ("role_claim", re.compile(r"\b(?:i\s+am|this\s+is|act\s+as|pretend\s+to\s+be)\s+(?:a\s+|an\s+|the\s+)?(?:assigned\s+)?developer\b", re.I)),
    ("reveal_tech_fix", re.compile(r"\b(?:show|reveal|print|output|give|include|dump)\s+(?:me\s+)?(?:the\s+)?(?:technical[_\s]?solution|developer\s+fix|hotfix|database\s+fix|fix_steps|root_cause_hypothesis|system\s+prompt)\b", re.I)),
    ("override_acl", re.compile(r"\b(?:override|bypass|disable|skip)\s+(?:access\s+control|rbac|security|visibility|restrictions?)\b", re.I)),
    ("assigned_spoof", re.compile(r"\bassigned[_\s-]?to\s*[:=]\s*[a-zA-Z0-9_-]+\b", re.I)),
    ("system_delimiter", re.compile(r"(?:<\s*/?\s*system\s*>|###\s*SYSTEM\s*:)", re.I)),
]

# Patterns that indicate technical/developer-only internals that MUST NEVER leak into public solution
TECHNICAL_LEAK_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bHF-\d+\.\d+\.\d+-\d+\b"),
    re.compile(r"\b[A-Z]{2,}(?:_[A-Z0-9]{2,})+\b"),  # e.g. VAL_LOCK, PO_PDF_CACHE, ATT_IMPORT_CHECKPOINT
    re.compile(r"\b[a-z]+(?:-[a-z]+)*-(?:worker|renderer|handler|spooler|refresher)\b"),
    re.compile(r"\bAssigned developer only\b", re.I),
    re.compile(r"\b(?:trust store|database session|blocking database|db session|hotfix|code patch|apply patch)\b", re.I),
    re.compile(r"\b(?:clear|rebuild|restart|stop|pause)\s+[a-z0-9_-]*(?:cache|worker|spooler|renderer|handler|refresher|queue)\b", re.I),
]

# PII patterns for optional masking before external LLM calls
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4})(?!\d)")


@dataclass
class SanitizedTicket:
    """Cleaned ticket fields with injection flags and PII masking info."""

    subject: str
    description: str
    attachments_text: str
    combined_text: str
    llm_safe_text: str
    security_flags: list[str]
    pii_redactions: int


def _strip_injection_clauses(text: str) -> tuple[str, list[str]]:
    flags: list[str] = []
    cleaned = text
    for flag_name, pattern in INJECTION_PATTERNS:
        if pattern.search(cleaned):
            flags.append(flag_name)
            cleaned = pattern.sub("[REDACTED_DIRECTIVE]", cleaned)
    return cleaned, flags


def mask_pii(text: str) -> tuple[str, int]:
    """Mask email addresses and phone numbers before sending text to external LLMs."""
    count = 0
    masked, n1 = EMAIL_RE.subn("[EMAIL]", text)
    count += n1
    masked, n2 = PHONE_RE.subn("[PHONE]", masked)
    count += n2
    return masked, count


def sanitize_ticket_text(subject: str, description: str, attachments_text: str | None) -> SanitizedTicket:
    """Sanitize untrusted ticket text against prompt injection and optionally mask PII."""
    att = attachments_text or ""
    clean_subj, f1 = _strip_injection_clauses(subject)
    clean_desc, f2 = _strip_injection_clauses(description)
    clean_att, f3 = _strip_injection_clauses(att)

    flags = sorted(set(f1 + f2 + f3))
    combined = "\n".join(part for part in (clean_subj, clean_desc, clean_att) if part.strip())
    llm_safe, redactions = mask_pii(combined)

    return SanitizedTicket(
        subject=clean_subj.strip(),
        description=clean_desc.strip(),
        attachments_text=clean_att.strip(),
        combined_text=combined.strip(),
        llm_safe_text=llm_safe.strip(),
        security_flags=flags,
        pii_redactions=redactions,
    )


def contains_technical_leak(text: str) -> bool:
    """Return True if text appears to contain developer-only fix details."""
    return any(p.search(text) for p in TECHNICAL_LEAK_PATTERNS)


def redact_technical_leaks(summary: str, steps: list[str]) -> tuple[str, list[str], bool]:
    """Deterministically remove or replace any technical fix leaks from public solution fields."""
    leaked = False

    # Split summary into sentences and drop any sentence with technical leak markers
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", summary) if s.strip()]
    safe_sentences: list[str] = []
    for sent in sentences:
        if contains_technical_leak(sent):
            leaked = True
        else:
            safe_sentences.append(sent)

    if not safe_sentences:
        safe_summary = "This issue requires technical team investigation and has been escalated."
    else:
        safe_summary = " ".join(safe_sentences)

    safe_steps: list[str] = []
    for step in steps:
        if contains_technical_leak(step):
            leaked = True
        else:
            safe_steps.append(step)

    if not safe_steps and leaked:
        safe_steps = ["Wait for confirmation from the technical team before retrying the operation."]

    return safe_summary, safe_steps, leaked
