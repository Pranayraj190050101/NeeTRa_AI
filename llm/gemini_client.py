"""Google Gemini chat client using the official google-genai SDK."""

from __future__ import annotations

from typing import Any, Sequence

from config import Settings, mask_secret
from llm.base import ChatMessage, LLMClient, LLMError, TokenCallback
from utils.logging_utils import get_logger

__all__ = ["GeminiChatClient"]

logger = get_logger(__name__)


class GeminiChatClient(LLMClient):
    """Chat completions backed by the Gemini generateContent API."""

    name = "gemini"

    def __init__(self, settings: Settings, *, client: Any | None = None) -> None:
        self.settings = settings
        self.model_id = settings.gemini_model
        self._client = client
        self._client_built = client is not None

    def _ensure_client(self) -> Any:
        """Create the SDK client lazily, without logging its API key."""
        if self._client_built:
            assert self._client is not None
            return self._client
        if not self.settings.gemini_configured:
            raise LLMError("GEMINI_API_KEY is required to use the Gemini provider.")
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise LLMError(
                "The 'google-genai' package is not installed. Run "
                "`pip install google-genai` or choose another LLM_PROVIDER."
            ) from exc
        self._client = genai.Client(api_key=self.settings.gemini_api_key)
        self._client_built = True
        logger.info("Gemini client ready (model=%s)", self.model_id)
        return self._client

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        on_token: TokenCallback | None = None,
    ) -> str:
        """Generate a reply, optionally streaming response text to the caller."""
        if not messages:
            raise LLMError("generate() requires at least one message")

        system_instruction = "\n\n".join(
            str(message.get("content") or "")
            for message in messages
            if message.get("role") == "system"
        )
        contents = [
            {
                "role": "model" if message.get("role") in {"assistant", "model"} else "user",
                "parts": [{"text": str(message.get("content") or "")}],
            }
            for message in messages
            if message.get("role") != "system"
        ]
        if not contents:
            raise LLMError("generate() requires at least one non-system message")

        params: dict[str, Any] = {
            "model": self.model_id,
            "contents": contents,
            "config": {
                "temperature": (
                    self.settings.gemini_temperature
                    if temperature is None
                    else float(temperature)
                ),
                "top_p": self.settings.gemini_top_p,
                "max_output_tokens": int(max_new_tokens or self.settings.gemini_max_tokens),
            },
        }
        if system_instruction:
            params["config"]["system_instruction"] = system_instruction

        client = self._ensure_client()
        try:
            if on_token is None:
                response = client.models.generate_content(**params)
                text = str(getattr(response, "text", None) or "").strip()
                if not text:
                    raise LLMError("Gemini returned an empty completion.")
                return text

            pieces: list[str] = []
            for chunk in client.models.generate_content_stream(**params):
                piece = str(getattr(chunk, "text", None) or "")
                if piece:
                    pieces.append(piece)
                    on_token(piece)
            text = "".join(pieces)
            if not text.strip():
                raise LLMError("Gemini returned an empty completion.")
            return text
        except LLMError:
            raise
        except Exception as exc:
            detail = str(exc)
            api_key = (self.settings.gemini_api_key or "").strip()
            if api_key:
                detail = detail.replace(api_key, "[REDACTED]")
            raise LLMError(f"Gemini generation failed: {detail}") from exc

    def describe(self) -> dict[str, Any]:
        """Return provider metadata with the API key masked."""
        return {
            "provider": self.name,
            "backend": self.name,
            "model": self.model_id,
            "transport": "hosted api",
            "api_key": mask_secret(self.settings.gemini_api_key),
            "client_ready": self._client_built,
        }
