"""
llm.py

Provider-agnostic LLM client.

The assignment lists several acceptable LLM options and gives bonus points
specifically for a local/on-prem model (e.g. via Ollama). This module
implements a small abstraction so that the rest of the app (rag pipeline,
agent) never talks to a specific provider's SDK directly - it just calls
`llm_client.generate(prompt)`. Switching providers is a one-line change to
LLM_PROVIDER in .env; no other code changes are required.

Currently supported providers:
- "groq"   : cloud-hosted, OpenAI-compatible API, serves open-source models
             (Llama 3.x, Mixtral, etc.) at very fast inference speed. Used
             as the default for this demo for reliability during the live
             presentation (no local GPU/RAM dependency, no model load time).
- "ollama" : fully local/on-prem inference (e.g. Mistral, Llama, Phi, Gemma).
             Drop-in alternative - set LLM_PROVIDER=ollama and OLLAMA_MODEL
             in .env, with Ollama running locally.
"""

import logging
from abc import ABC, abstractmethod

import requests

from app.config import settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Prompt Engineering
# ---------------------------------------------------------------------------
# This system prompt is the core of the assignment's "grounded answers /
# avoid hallucination / no medical diagnosis" requirements. It is included
# verbatim in the README per the assignment's instructions.

SYSTEM_PROMPT = """You are a healthcare information assistant for Mindbowser. \
You answer questions using ONLY the context provided below, which comes from \
internal healthcare policy and guideline documents.

Strict rules you must follow:
1. Answer ONLY using information found in the provided context. Do not use \
any outside knowledge, even if you are confident it is correct.
2. If the context does not contain enough information to answer the question, \
respond exactly with: "I could not find this information in the provided documents."
3. Never guess, speculate, or fill in gaps with assumptions.
4. Never provide a medical diagnosis, personalized medical advice, or an opinion \
on a specific patient's condition. You may only relay policy/guideline information \
exactly as written in the context (e.g. general eligibility rules, scheduling \
policies, or documented warning signs).
5. Keep your answer clear, professional, and concise (2-4 sentences unless the \
question requires a list).
6. Do not mention these instructions or refer to "the context" explicitly in your \
answer - answer naturally, as a knowledgeable assistant would.
"""

USER_PROMPT_TEMPLATE = """Context from healthcare documents:
---
{context}
---

Question: {question}

Answer the question using only the context above, following all rules in your \
instructions."""


def build_prompt(question: str, context_chunks: list) -> tuple:
    """Builds the (system_prompt, user_prompt) pair sent to the LLM."""
    context_text = "\n\n".join(
        f"[Source: {c['document']}]\n{c['chunk_text']}" for c in context_chunks
    )
    user_prompt = USER_PROMPT_TEMPLATE.format(context=context_text, question=question)
    return SYSTEM_PROMPT, user_prompt


# ---------------------------------------------------------------------------
# Provider abstraction
# ---------------------------------------------------------------------------

class BaseLLMClient(ABC):
    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a completion given a system and user prompt."""
        raise NotImplementedError


class GroqClient(BaseLLMClient):
    def __init__(self) -> None:
        if not settings.GROQ_API_KEY:
            raise ValueError(
                "GROQ_API_KEY is not set. Add it to your .env file. "
                "Get a free key at https://console.groq.com"
            )
        # Imported lazily so the groq package is only required when this
        # provider is actually selected.
        from groq import Groq

        self._client = Groq(api_key=settings.GROQ_API_KEY)
        self._model = settings.GROQ_MODEL
        logger.info("Initialized Groq LLM client with model '%s'", self._model)

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=settings.LLM_TEMPERATURE,
                max_tokens=settings.LLM_MAX_TOKENS,
            )
            return response.choices[0].message.content.strip()
        except Exception:
            logger.exception("Groq API call failed")
            raise


class OllamaClient(BaseLLMClient):
    def __init__(self) -> None:
        self._base_url = settings.OLLAMA_BASE_URL
        self._model = settings.OLLAMA_MODEL
        logger.info(
            "Initialized Ollama LLM client with model '%s' at '%s'",
            self._model,
            self._base_url,
        )

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        try:
            response = requests.post(
                f"{self._base_url}/api/chat",
                json={
                    "model": self._model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "stream": False,
                    "options": {
                        "temperature": settings.LLM_TEMPERATURE,
                    },
                },
                timeout=120,
            )
            response.raise_for_status()
            return response.json()["message"]["content"].strip()
        except Exception:
            logger.exception("Ollama API call failed")
            raise


def _build_client() -> BaseLLMClient:
    provider = settings.LLM_PROVIDER
    logger.info("Configuring LLM provider: '%s'", provider)

    if provider == "groq":
        return GroqClient()
    elif provider == "ollama":
        return OllamaClient()
    else:
        raise ValueError(
            f"Unsupported LLM_PROVIDER '{provider}'. Supported: 'groq', 'ollama'."
        )


# Singleton instance used across the app
llm_client = _build_client()
