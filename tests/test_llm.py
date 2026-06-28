"""
tests/test_llm.py

Focused tests for app/llm.py:
  - build_prompt() correctly assembles context + question into the user prompt
  - the system prompt contains the required grounding/safety rules
  - the provider factory raises clear errors for missing config / bad provider
  - GroqClient refuses to initialize without an API key

None of these tests make real network calls to Groq or Ollama.

Run with:
    pytest tests/test_llm.py -v
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault("GROQ_API_KEY", "test_key_for_unit_tests")


def test_build_prompt_includes_question_and_context():
    from app.llm import build_prompt

    chunks = [
        {"document": "medication_refill_policy.txt", "chunk_text": "Refills require an active prescription."},
        {"document": "telehealth_consultation_guidelines.txt", "chunk_text": "Telehealth covers refill reviews."},
    ]
    system_prompt, user_prompt = build_prompt("Can I get a refill via telehealth?", chunks)

    assert "Can I get a refill via telehealth?" in user_prompt
    assert "medication_refill_policy.txt" in user_prompt
    assert "telehealth_consultation_guidelines.txt" in user_prompt
    assert "Refills require an active prescription." in user_prompt
    assert "Telehealth covers refill reviews." in user_prompt


def test_build_prompt_with_no_chunks_still_produces_valid_prompt():
    """Even with an empty context list, build_prompt should not crash."""
    from app.llm import build_prompt

    system_prompt, user_prompt = build_prompt("Any question", [])
    assert "Any question" in user_prompt
    assert isinstance(system_prompt, str)
    assert len(system_prompt) > 0


def test_system_prompt_contains_required_safety_rules():
    """
    Sanity-check that the system prompt contains the key phrases required
    by the assignment: grounding-only behavior, the exact fallback string,
    and the no-diagnosis rule. Guards against the prompt being edited during
    a live demo and accidentally dropping a required rule.
    """
    from app.llm import SYSTEM_PROMPT

    assert "ONLY" in SYSTEM_PROMPT
    assert "I could not find this information in the provided documents." in SYSTEM_PROMPT
    assert "diagnosis" in SYSTEM_PROMPT.lower()
    assert "guess" in SYSTEM_PROMPT.lower() or "speculate" in SYSTEM_PROMPT.lower()


def test_build_client_rejects_unsupported_provider(monkeypatch):
    from app import llm as llm_module

    monkeypatch.setattr(llm_module.settings, "LLM_PROVIDER", "some_unsupported_provider")

    with pytest.raises(ValueError, match="Unsupported LLM_PROVIDER"):
        llm_module._build_client()


def test_groq_client_requires_api_key(monkeypatch):
    from app import llm as llm_module

    monkeypatch.setattr(llm_module.settings, "GROQ_API_KEY", "")

    with pytest.raises(ValueError, match="GROQ_API_KEY is not set"):
        llm_module.GroqClient()


def test_ollama_client_does_not_require_api_key(monkeypatch):
    """OllamaClient should initialize without any API key, since it talks
    to a local server instead of a cloud API."""
    from app import llm as llm_module

    monkeypatch.setattr(llm_module.settings, "OLLAMA_BASE_URL", "http://localhost:11434")
    monkeypatch.setattr(llm_module.settings, "OLLAMA_MODEL", "mistral")

    client = llm_module.OllamaClient()
    assert client._model == "mistral"
    assert client._base_url == "http://localhost:11434"
