"""
tests/test_agent.py

Focused tests for app/agent.py: the LLM-based intent router, department
extraction heuristics, the mock appointment tool, and full route_question()
behavior with a mocked LLM client (no real Groq calls).

Run with:
    pytest tests/test_agent.py -v
"""

import os
import sys
import hashlib

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault("GROQ_API_KEY", "test_key_for_unit_tests")
os.environ.setdefault("VECTOR_STORE_DIR", "/tmp/healthcare_ai_test_agent_store")
os.environ.setdefault("MIN_RELEVANCE_SCORE", "0.0")


@pytest.fixture(autouse=True, scope="module")
def patch_embedding_function():
    import chromadb.utils.embedding_functions as ef_module

    class FakeEmbeddingFunction:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, input):
            out = []
            for text in input:
                h = hashlib.md5(text.encode()).digest()
                vec = [b / 255.0 for b in h] * 6
                out.append(vec[:96])
            return out

        def name(self):
            return "fake-test-embedding"

    ef_module.SentenceTransformerEmbeddingFunction = FakeEmbeddingFunction
    yield


# ---------------------------------------------------------------------------
# Mock tool tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "department",
    ["cardiology", "dermatology", "general medicine", "pediatrics"],
)
def test_check_available_slots_all_known_departments(department):
    from app.agent import check_available_slots

    result = check_available_slots(department)
    assert result["available"] is True
    assert len(result["slots"]) == 3
    for slot in result["slots"]:
        assert "at" in slot


def test_check_available_slots_is_case_insensitive():
    from app.agent import check_available_slots

    lower = check_available_slots("cardiology")
    upper = check_available_slots("CARDIOLOGY")
    mixed = check_available_slots("CarDioLogy")
    assert lower["slots"] == upper["slots"] == mixed["slots"]


def test_check_available_slots_strips_whitespace():
    from app.agent import check_available_slots

    result = check_available_slots("  cardiology  ")
    assert result["available"] is True


def test_check_available_slots_different_departments_give_different_slots():
    """Sanity check that the mock isn't just returning identical slots
    regardless of input (which would look suspicious/lazy during a demo)."""
    from app.agent import check_available_slots

    cardio = check_available_slots("cardiology")
    derm = check_available_slots("dermatology")
    assert cardio["slots"] != derm["slots"]


# ---------------------------------------------------------------------------
# Department extraction tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "question,expected_department",
    [
        ("Can I book a cardiology appointment?", "cardiology"),
        ("I need a heart checkup appointment", "cardiology"),
        ("Do you have any dermatology slots open?", "dermatology"),
        ("I have a skin rash, can I see someone?", "dermatology"),
        ("My child needs a pediatric appointment", "pediatrics"),
        ("Looking for a paediatric consult", "pediatrics"),
        ("I just need a general checkup", "general medicine"),
        ("Can I see a doctor sometime this week?", "general medicine"),
    ],
)
def test_extract_department(question, expected_department):
    from app.agent import _extract_department

    assert _extract_department(question) == expected_department


# ---------------------------------------------------------------------------
# Router + full route_question() tests with mocked LLM
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_llm(monkeypatch):
    """
    Patches llm_client.generate so tests don't make real Groq API calls.
    Returns a controllable state dict.
    """
    from app import llm as llm_module

    state = {"answer": "Mocked grounded answer.", "router_responses": {}}

    def fake_generate(system_prompt, user_prompt):
        is_router_call = "Respond with ONLY one word" in user_prompt
        if is_router_call:
            for keyword, label in state["router_responses"].items():
                if keyword.lower() in user_prompt.lower():
                    return label
            return "document_qa"
        return state["answer"]

    monkeypatch.setattr(llm_module.llm_client, "generate", fake_generate)
    return state


def test_route_question_appointment_path(mock_llm):
    from app.agent import route_question

    mock_llm["router_responses"] = {"cardiology": "appointment"}
    result = route_question("Can I book a cardiology appointment for Monday?")

    assert result["route"] == "agent_tool"
    assert result["tool"] == "check_available_slots"
    assert "cardiology" in result["answer"].lower()
    assert result["sources"] == []


def test_route_question_document_qa_path_with_no_relevant_context(mock_llm, monkeypatch):
    """If the router says document_qa but nothing relevant is retrieved,
    the documented fallback message must be returned."""
    from app import rag
    from app.agent import route_question

    monkeypatch.setattr(rag, "retrieve_context", lambda question, top_k=None: [])

    result = route_question("What is the meaning of life?")
    assert result["route"] == "rag"
    assert result["answer"] == "I could not find this information in the provided documents."
    assert result["confidence"] == "low"
    assert result["sources"] == []


def test_route_question_document_qa_path_with_context(mock_llm, monkeypatch):
    from app import rag
    from app.agent import route_question

    fake_chunks = [
        {"document": "medication_refill_policy.txt", "chunk_text": "Refills may be approved via telehealth.", "score": 0.9},
        {"document": "telehealth_consultation_guidelines.txt", "chunk_text": "Telehealth covers refill reviews.", "score": 0.85},
    ]
    monkeypatch.setattr(rag, "retrieve_context", lambda question, top_k=None: fake_chunks)
    mock_llm["answer"] = "Yes, refills can be done via telehealth under certain conditions."

    result = route_question("Can I get a refill through telehealth?")
    assert result["route"] == "rag"
    assert result["answer"] == "Yes, refills can be done via telehealth under certain conditions."
    assert len(result["sources"]) == 2
    assert result["sources"][0]["document"] == "medication_refill_policy.txt"
    assert result["confidence"] == "high"


def test_route_question_confidence_reflects_average_score(mock_llm, monkeypatch):
    from app import rag
    from app.agent import route_question

    fake_chunks = [
        {"document": "doc1.txt", "chunk_text": "somewhat relevant", "score": 0.35},
    ]
    monkeypatch.setattr(rag, "retrieve_context", lambda question, top_k=None: fake_chunks)

    result = route_question("A borderline-relevance question")
    assert result["confidence"] == "medium"


def test_classify_intent_falls_back_to_document_qa_on_llm_error(monkeypatch):
    """If the LLM call for routing raises an exception, the router should
    default to document_qa rather than crash the whole request."""
    from app import llm as llm_module
    from app.agent import _classify_intent

    def broken_generate(system_prompt, user_prompt):
        raise RuntimeError("simulated network failure")

    monkeypatch.setattr(llm_module.llm_client, "generate", broken_generate)

    result = _classify_intent("Can I book an appointment?")
    assert result == "document_qa"
