from __future__ import annotations

import re
from dataclasses import dataclass

from pipeline.error_context import ErrorContext, static_error_explanation


MAX_EXPLANATION_CHARS = 240


@dataclass
class ErrorExplanation:
    message: str
    suggested_action: str
    action_type: str = "review"


def static_explanation(context: ErrorContext) -> ErrorExplanation:
    message, action = static_error_explanation(context)
    return ErrorExplanation(message=message, suggested_action=action, action_type=context.error_type)


def error_prompt(context: ErrorContext) -> str:
    return "\n".join(
        [
            f"Error type: {context.error_type}",
            f"Last action: {context.last_action}",
            f"Vignette: {context.vignette_id or 'unknown'}",
            f"Prompt: {context.prompt[:300]}",
            f"Source excerpt: {context.source_text[:500]}",
            f"Technical detail: {context.technical_detail[:500]}",
            "",
            "Explain the issue in 1-2 plain sentences and suggest one specific next action.",
            "Return two lines: Message: ... and Action: ...",
        ]
    )


def _clean_response_line(text: object, max_chars: int = MAX_EXPLANATION_CHARS) -> str:
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def _parse_explanation(text: str, fallback: ErrorExplanation) -> ErrorExplanation:
    message_match = re.search(r"(?im)^message\s*:\s*(.+)$", text)
    action_match = re.search(r"(?im)^action\s*:\s*(.+)$", text)
    if not message_match and not action_match:
        sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part.strip()]
        if sentences:
            return ErrorExplanation(
                message=_clean_response_line(sentences[0]) or fallback.message,
                suggested_action=(
                    _clean_response_line(sentences[1]) if len(sentences) > 1 else fallback.suggested_action
                )
                or fallback.suggested_action,
                action_type=fallback.action_type,
            )
        return fallback
    parsed_message = _clean_response_line(message_match.group(1)) if message_match else fallback.message
    parsed_action = _clean_response_line(action_match.group(1)) if action_match else fallback.suggested_action
    return ErrorExplanation(
        message=parsed_message or fallback.message,
        suggested_action=parsed_action or fallback.suggested_action,
        action_type=fallback.action_type,
    )


def explain_error(llm: object | None, context: ErrorContext) -> ErrorExplanation:
    fallback = static_explanation(context)
    if llm is None:
        return fallback
    try:
        complete = getattr(llm, "complete")
        output = complete(
            prompt=error_prompt(context),
            system_prompt="You explain image generation failures for Napkin Art. Be concise and practical.",
            max_tokens=120,
            temperature=0.1,
        )
        return _parse_explanation(str(output), fallback)
    except Exception:
        return fallback
