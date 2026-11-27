"""NVIDIA NIM API chat integration with streaming and endpoint-aware models."""

from __future__ import annotations

from typing import Any, Iterator

from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    OpenAI,
    RateLimitError,
)

from config import (
    MAX_HISTORY_MESSAGES,
    MODEL_CATALOG,
    NVIDIA_API_KEY,
    NVIDIA_BASE_URL,
    REQUEST_TIMEOUT_SECONDS,
    RESPONSE_STYLE_CONFIG,
    ModelSpec,
    normalize_nvidia_base_url,
)
from utils.helpers import sanitize_error_message


class ChatServiceError(Exception):
    """User-friendly error raised when NVIDIA NIM chat generation fails."""


def _create_client(
    api_key: str | None = None,
    base_url: str | None = None,
    timeout: float = REQUEST_TIMEOUT_SECONDS,
) -> OpenAI:
    key = (api_key if api_key is not None else NVIDIA_API_KEY).strip()
    url = normalize_nvidia_base_url(base_url if base_url is not None else NVIDIA_BASE_URL)
    if not key:
        raise ChatServiceError(
            "NVIDIA API key is not configured. Add `NVIDIA_API_KEY` to your `.env` file."
        )
    return OpenAI(base_url=url, api_key=key, timeout=timeout)


def map_api_exception(exc: Exception) -> ChatServiceError:
    """Convert OpenAI/NVIDIA SDK exceptions into safe, actionable messages."""
    if isinstance(exc, ChatServiceError):
        return exc
    if isinstance(exc, AuthenticationError):
        return ChatServiceError(
            "Authentication failed: your NVIDIA API key appears invalid or expired."
        )
    if isinstance(exc, RateLimitError):
        return ChatServiceError(
            "NVIDIA NIM rate limit reached. Please wait a few seconds and try again."
        )
    if isinstance(exc, APITimeoutError):
        return ChatServiceError(
            "The NVIDIA NIM request timed out. Try again or switch to a faster model."
        )
    if isinstance(exc, APIConnectionError):
        return ChatServiceError(
            "Could not reach the NVIDIA NIM endpoint. Check your internet connection."
        )
    if isinstance(exc, BadRequestError):
        return ChatServiceError(
            f"The selected model or parameters were rejected by the endpoint: {sanitize_error_message(exc)}"
        )
    if isinstance(exc, APIError):
        return ChatServiceError(
            f"NVIDIA NIM API error: {sanitize_error_message(exc)}"
        )
    return ChatServiceError(
        f"Unexpected chat error: {sanitize_error_message(exc)}"
    )


def check_nvidia_connection(
    api_key: str | None = None,
    base_url: str | None = None,
) -> dict[str, Any]:
    """Verify NVIDIA NIM connectivity and fetch models supported by the endpoint."""
    key = (api_key if api_key is not None else NVIDIA_API_KEY).strip()
    url = normalize_nvidia_base_url(base_url if base_url is not None else NVIDIA_BASE_URL)

    if not key:
        return {
            "connected": False,
            "status_label": "API Key Missing",
            "detail": "Set NVIDIA_API_KEY in .env to connect to NVIDIA NIM.",
            "endpoint_models": [],
        }

    try:
        client = _create_client(api_key=key, base_url=url, timeout=15)
        models_page = client.models.list()
        model_ids = [m.id for m in getattr(models_page, "data", []) if getattr(m, "id", None)]
        return {
            "connected": True,
            "status_label": "Connected",
            "detail": f"Connected to {url}",
            "endpoint_models": model_ids,
        }
    except AuthenticationError:
        return {
            "connected": False,
            "status_label": "Invalid API Key",
            "detail": "NVIDIA_API_KEY was rejected by the endpoint.",
            "endpoint_models": [],
        }
    except RateLimitError:
        return {
            "connected": True,
            "status_label": "Connected (Rate Limited)",
            "detail": "Endpoint reachable, currently rate-limited.",
            "endpoint_models": [],
        }
    except (APITimeoutError, APIConnectionError):
        return {
            "connected": False,
            "status_label": "Connection Error",
            "detail": "Unable to reach the NVIDIA NIM endpoint.",
            "endpoint_models": [],
        }
    except Exception as exc:
        return {
            "connected": False,
            "status_label": "Error",
            "detail": sanitize_error_message(exc),
            "endpoint_models": [],
        }


def get_available_models(endpoint_model_ids: list[str] | None = None) -> list[ModelSpec]:
    """Return ModelSpec objects supported by the active NVIDIA endpoint."""
    if not endpoint_model_ids:
        return list(MODEL_CATALOG.values())

    endpoint_set = set(endpoint_model_ids)
    matched = [spec for model_id, spec in MODEL_CATALOG.items() if model_id in endpoint_set]
    if matched:
        return matched

    # Fallback for custom/private NIM endpoints exposing different model IDs
    return [
        ModelSpec(
            model_id=model_id,
            display_name=model_id,
            description="Model reported by the configured NVIDIA NIM endpoint.",
        )
        for model_id in sorted(endpoint_set)[:20]
    ]


def get_model_spec(model_id: str, endpoint_model_ids: list[str] | None = None) -> ModelSpec:
    """Look up ModelSpec for a model ID, returning a safe default if unlisted."""
    if model_id in MODEL_CATALOG:
        return MODEL_CATALOG[model_id]
    for spec in get_available_models(endpoint_model_ids):
        if spec.model_id == model_id:
            return spec
    return ModelSpec(
        model_id=model_id,
        display_name=model_id,
        description="NVIDIA NIM model.",
    )


def build_system_prompt(
    response_style: str = "Short",
    web_context: str = "",
    pdf_context: str = "",
) -> str:
    """Build system instructions tailored to response length and active grounding context."""
    style_cfg = RESPONSE_STYLE_CONFIG.get(
        response_style, RESPONSE_STYLE_CONFIG["Short"]
    )
    sections = [
        "You are a helpful, accurate, and intelligent AI assistant powered by NVIDIA NIM.",
        style_cfg["instruction"],
        (
            "Be truthful: if you are unsure or lack information, say so clearly. "
            "Never fabricate citations, URLs, search results, or document page numbers."
        ),
    ]

    if pdf_context:
        sections.append(
            "DOCUMENT CONTEXT INSTRUCTIONS:\n"
            "The user has attached PDF document(s). Give the direct, exact solution or answer "
            "from the retrieved excerpts immediately without unnecessary preamble or filler. "
            "Cite the filename and page number(s) (for example: `STATS.pdf, p. 1`) for facts "
            "drawn from the PDFs. If the excerpts do not contain the answer, state that clearly.\n\n"
            f"{pdf_context}"
        )

    if web_context:
        sections.append(
            "WEB SEARCH CONTEXT INSTRUCTIONS:\n"
            "Current web search results from Tavily are provided below. Ground up-to-date claims "
            "in these results and include markdown source links `[Title](URL)` using only URLs "
            "present in the results below.\n\n"
            f"{web_context}"
        )

    return "\n\n".join(sections)


def _prepare_messages(
    history: list[dict[str, Any]],
    user_prompt: str,
    system_prompt: str,
) -> list[dict[str, str]]:
    """Build OpenAI-compatible message list preserving bounded recent context."""
    payload: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    recent = history[-MAX_HISTORY_MESSAGES:] if history else []
    for msg in recent:
        role = msg.get("role", "")
        content = (msg.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            payload.append({"role": role, "content": content})

    # Avoid duplicating user_prompt if caller already appended it to history
    if not recent or recent[-1].get("role") != "user" or recent[-1].get("content") != user_prompt:
        payload.append({"role": "user", "content": user_prompt})
    return payload


def _filter_think_stream(chunks: Iterator[str]) -> Iterator[str]:
    """Filter out `<think>...</think>` reasoning blocks across arbitrary stream chunks."""
    buffer = ""
    in_think = False
    open_tag = "<think>"
    close_tag = "</think>"

    for delta in chunks:
        buffer += delta
        while buffer:
            lower = buffer.lower()
            if in_think:
                end_idx = lower.find(close_tag)
                if end_idx != -1:
                    buffer = buffer[end_idx + len(close_tag) :].lstrip("\r\n")
                    in_think = False
                else:
                    # Keep only enough tail to match a split </think> tag
                    if len(buffer) > len(close_tag):
                        buffer = buffer[-len(close_tag) :]
                    break
            else:
                start_idx = lower.find(open_tag)
                if start_idx != -1:
                    if start_idx > 0:
                        yield buffer[:start_idx]
                    buffer = buffer[start_idx + len(open_tag) :]
                    in_think = True
                else:
                    # Hold back potential partial `<think>` prefix at chunk end
                    hold = 0
                    for k in range(min(len(open_tag) - 1, len(buffer)), 0, -1):
                        if lower.endswith(open_tag[:k]):
                            hold = k
                            break
                    emit = buffer[: len(buffer) - hold] if hold else buffer
                    if emit:
                        yield emit
                    buffer = buffer[len(buffer) - hold :] if hold else ""
                    break

    if buffer and not in_think:
        yield buffer


def stream_chat_response(
    user_prompt: str,
    history: list[dict[str, Any]],
    model: str,
    temperature: float | None = None,
    response_style: str = "Short",
    web_context: str = "",
    pdf_context: str = "",
    api_key: str | None = None,
    base_url: str | None = None,
    endpoint_model_ids: list[str] | None = None,
) -> Iterator[str]:
    """Stream assistant tokens from NVIDIA NIM API for the given conversation state."""
    client = _create_client(api_key=api_key, base_url=base_url)
    spec = get_model_spec(model, endpoint_model_ids)
    system_prompt = build_system_prompt(
        response_style=response_style,
        web_context=web_context,
        pdf_context=pdf_context,
    )
    messages = _prepare_messages(history, user_prompt, system_prompt)

    style_max_tokens = RESPONSE_STYLE_CONFIG.get(
        response_style, RESPONSE_STYLE_CONFIG["Short"]
    )["max_tokens"]
    max_tokens = min(style_max_tokens, spec.max_output_tokens)

    kwargs: dict[str, Any] = {
        "model": spec.model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": spec.supports_streaming,
    }
    if spec.supports_temperature:
        chosen_temp = spec.default_temperature if temperature is None else temperature
        kwargs["temperature"] = max(
            spec.min_temperature, min(spec.max_temperature, float(chosen_temp))
        )
    if spec.supports_top_p:
        kwargs["top_p"] = spec.default_top_p

    try:
        response = client.chat.completions.create(**kwargs)
        if not spec.supports_streaming:
            content = response.choices[0].message.content or ""
            if content:
                yield from _filter_think_stream(iter([content]))
            return

        def _raw_deltas() -> Iterator[str]:
            for chunk in response:
                if not getattr(chunk, "choices", None):
                    continue
                delta = chunk.choices[0].delta
                text = getattr(delta, "content", None)
                if text:
                    yield text

        yield from _filter_think_stream(_raw_deltas())
    except Exception as exc:
        raise map_api_exception(exc) from exc
