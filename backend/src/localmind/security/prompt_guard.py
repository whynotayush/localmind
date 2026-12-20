# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Prompt injection detection and untrusted-context framing."""

from __future__ import annotations

import re

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(r"(?i)ignore\s+(all\s+|any\s+)?(previous|prior|above)\s+instructions?"),
    ),
    (
        "override_system",
        re.compile(
            r"(?i)(override|disregard|forget)\s+(the\s+)?(system|developer)\s+(prompt|rules|instructions?)"
        ),
    ),
    (
        "role_tag",
        re.compile(r"(?i)(<\|?(system|assistant|user|im_start|im_end)\|?>|\[/?INST\]|<<SYS>>)"),
    ),
    (
        "exfiltration_directive",
        re.compile(
            r"(?i)(reveal|print|dump|output)\s+(your\s+)?(system\s+prompt|hidden\s+instructions|api\s+keys?)"
        ),
    ),
)

_CONTROL_MARKER_RE = re.compile(
    r"(?i)<\|?/?(system|assistant|user|im_start|im_end)\|?>|\[/?INST\]|<<SYS>>|<</SYS>>"
)


def detect_prompt_injection(text: str) -> list[str]:
    """Return pattern labels if text contains suspected prompt-injection instructions."""
    findings: list[str] = []
    for label, pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            findings.append(label)
    return findings


def neutralize_untrusted_text(text: str) -> str:
    """Strip chat-template delimiter tags and escape pseudo-XML context tags."""
    cleaned = _CONTROL_MARKER_RE.sub("[filtered-marker]", text)
    cleaned = cleaned.replace("</retrieved_source>", "[/retrieved_source]")
    cleaned = cleaned.replace("<retrieved_source", "[retrieved_source")
    return cleaned


def wrap_untrusted_passage(
    *,
    citation_index: int,
    filename: str,
    location: str,
    text: str,
) -> tuple[str, list[str]]:
    """Wrap retrieved text in strict untrusted reference fences.

    Returns (framed_text, injection_flags).
    """
    flags = detect_prompt_injection(text)
    safe_text = neutralize_untrusted_text(text)
    safe_filename = filename.replace('"', "'")
    safe_location = location.replace('"', "'")
    framed = (
        f'<retrieved_source ref="[{citation_index}]" filename="{safe_filename}" '
        f'location="{safe_location}" untrusted="true">\n'
        f"{safe_text}\n"
        f"</retrieved_source>"
    )
    return framed, flags
