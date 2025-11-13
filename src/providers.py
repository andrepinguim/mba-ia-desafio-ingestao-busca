from __future__ import annotations

from typing import Iterable, List

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from .config import AppConfig


class FallbackEmbeddings(Embeddings):
    def __init__(self, providers: List[Embeddings]) -> None:
        if not providers:
            raise ValueError("At least one embedding provider must be supplied.")
        self._providers = providers

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        last_error: Exception | None = None
        for provider in self._providers:
            try:
                return provider.embed_documents(texts)
            except Exception as exc:  # pragma: no cover - defensive
                last_error = exc
                continue
        raise RuntimeError("Failed to embed documents with all providers.") from last_error

    def embed_query(self, text: str) -> List[float]:
        last_error: Exception | None = None
        for provider in self._providers:
            try:
                return provider.embed_query(text)
            except Exception as exc:  # pragma: no cover - defensive
                last_error = exc
                continue
        raise RuntimeError("Failed to embed query with all providers.") from last_error


class FallbackChatModel(BaseChatModel):
    def __init__(self, providers: List[BaseChatModel]) -> None:
        if not providers:
            raise ValueError("At least one chat model must be supplied.")
        super().__init__()
        self._providers = providers

    @property
    def _llm_type(self) -> str:
        return "fallback_chat_model"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        last_error: Exception | None = None
        for provider in self._providers:
            try:
                return provider._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
            except Exception as exc:  # pragma: no cover - defensive
                last_error = exc
                continue
        raise RuntimeError("Failed to generate a response with all chat providers.") from last_error


def _normalise_provider(value: str | None, default: str) -> str:
    if not value:
        return default
    normalised = value.strip().lower()
    if normalised in {"gemini", "google"}:
        return "google"
    if normalised in {"openai", "gpt"}:
        return "openai"
    return normalised


def _ordered_providers(preferred: Iterable[str], available: Iterable[str]) -> List[str]:
    ordered: List[str] = []
    for candidate in preferred:
        key = candidate.strip().lower()
        if key in ordered:
            continue
        if key in available:
            ordered.append(key)
    for candidate in available:
        if candidate not in ordered:
            ordered.append(candidate)
    return ordered


def build_embedding_provider(config: AppConfig) -> Embeddings:
    candidates: dict[str, Embeddings] = {}

    if config.google_api_key:
        candidates["google"] = GoogleGenerativeAIEmbeddings(
            model=config.google_embedding_model,
            google_api_key=config.google_api_key,
        )

    if config.openai_api_key:
        candidates["openai"] = OpenAIEmbeddings(
            model=config.openai_embedding_model,
            api_key=config.openai_api_key,
        )

    if not candidates:
        raise ValueError("Configure at least one embedding provider (Google or OpenAI).")

    preference = _normalise_provider(config.embedding_provider, default="google")
    ordered_keys = _ordered_providers([preference, "google", "openai"], candidates.keys())
    ordered_providers = [candidates[key] for key in ordered_keys]

    if len(ordered_providers) == 1:
        return ordered_providers[0]

    return FallbackEmbeddings(ordered_providers)


def build_chat_provider(config: AppConfig) -> BaseChatModel:
    candidates: dict[str, BaseChatModel] = {}

    if config.google_api_key:
        candidates["google"] = ChatGoogleGenerativeAI(
            model=config.google_model,
            google_api_key=config.google_api_key,
            temperature=0,
        )

    if config.openai_api_key:
        candidates["openai"] = ChatOpenAI(
            model=config.openai_model,
            api_key=config.openai_api_key,
            temperature=0,
        )

    if not candidates:
        raise ValueError("Configure at least one chat provider (Google or OpenAI).")

    preference = _normalise_provider(config.llm_provider or config.embedding_provider, default="google")
    ordered_keys = _ordered_providers([preference, "google", "openai"], candidates.keys())
    ordered_models = [candidates[key] for key in ordered_keys]

    if len(ordered_models) == 1:
        return ordered_models[0]

    return FallbackChatModel(ordered_models)
