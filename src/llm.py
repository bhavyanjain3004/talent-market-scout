"""LLM initialization, retry/repair loops, tool binding, and Groq fallback."""

import os
from collections.abc import Sequence
from typing import Any, TypeVar

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

DEFAULT_PRIMARY_MODEL = "gemini-3.1-flash-lite-preview"
DEFAULT_FALLBACK_MODEL = "llama-3.3-70b-versatile"


def get_primary_llm(temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    """Create the primary Gemini chat model from environment configuration."""
    model_name = os.getenv("LLM_MODEL", DEFAULT_PRIMARY_MODEL)
    return ChatGoogleGenerativeAI(
        model=model_name,
        temperature=temperature,
        google_api_key=os.getenv("GOOGLE_API_KEY"),
    )


def get_fallback_llm(temperature: float = 0.0) -> ChatGroq | None:
    """Create the fallback Groq chat model when GROQ_API_KEY is configured."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return None
    model_name = os.getenv("GROQ_MODEL", DEFAULT_FALLBACK_MODEL)
    return ChatGroq(
        model=model_name,
        temperature=temperature,
        groq_api_key=api_key,
    )


def _attach_resilience(
    primary: Runnable[Any, Any],
    fallback: Runnable[Any, Any] | None,
) -> Runnable[Any, Any]:
    """Wrap primary and optional fallback runnables with retry and fallback."""
    resilient = primary.with_retry(stop_after_attempt=2)
    if fallback is not None:
        return resilient.with_fallbacks([fallback.with_retry(stop_after_attempt=2)])
    return resilient


def get_tool_llm(tools: Sequence[Any], temperature: float = 0.0) -> Runnable[Any, Any]:
    """Bind tools to primary and fallback models before chaining fallbacks."""
    primary_bound = get_primary_llm(temperature).bind_tools(tools)
    fallback = get_fallback_llm(temperature)
    fallback_bound = fallback.bind_tools(tools) if fallback is not None else None
    return _attach_resilience(primary_bound, fallback_bound)


def _build_structured_chain(
    schema: type[T],
    temperature: float,
) -> Runnable[Any, T]:
    """Bind structured output on primary and fallback before chaining."""
    primary_struct = get_primary_llm(temperature).with_structured_output(schema)
    fallback = get_fallback_llm(temperature)
    fallback_struct = (
        fallback.with_structured_output(schema) if fallback is not None else None
    )
    return _attach_resilience(primary_struct, fallback_struct)


def safe_structured_call(
    schema: type[T],
    prompt_messages: list[BaseMessage],
    temperature: float = 0.0,
    max_repairs: int = 2,
) -> T:
    """Invoke structured output with retry, fallback, and ValidationError repair."""
    chain = _build_structured_chain(schema, temperature)
    messages = list(prompt_messages)
    last_error: Exception | None = None

    for _ in range(max_repairs):
        try:
            result = chain.invoke(messages)
            if isinstance(result, schema):
                return result
            return schema.model_validate(result)
        except (ValidationError, OutputParserException) as exc:
            last_error = exc
            repair_note = (
                f"Previous output failed schema validation: {exc}. "
                "Return valid JSON matching all required fields."
            )
            messages.append(HumanMessage(content=repair_note))

    raise ValueError(f"Structured output failed after {max_repairs} attempts: {last_error}")
