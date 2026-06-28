"""
agent.py

Basic agentic/tool-based workflow, as required by the assignment.

Design: a lightweight LLM-based router (built with LangChain) classifies an
incoming question into one of two routes:
  1. "appointment"  -> dispatched to a mock tool, check_available_slots()
  2. "document_qa"  -> dispatched to the RAG pipeline (rag.py + llm.py)

Why an LLM-based router instead of pure keyword matching: keyword matching
is brittle (e.g. "Can I get a refill instead of an appointment?" contains
the word "appointment" but is really a medication question). Using a small,
constrained LLM classification call is more robust to phrasing variation
while still being simple enough to explain and modify live, which the
assignment explicitly calls out as a possible ask during the offline demo
("Modify a prompt or configuration during the session").

This module intentionally keeps the LangChain usage simple (a PromptTemplate
+ the existing LLM client) rather than a full multi-tool agent executor,
since the assignment scope only calls for ONE simple routing decision.
"""

import logging
import random
from datetime import datetime, timedelta
from typing import Dict, Any

from langchain_core.prompts import PromptTemplate

from app.llm import llm_client, build_prompt
from app import rag

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Mock appointment tool
# ---------------------------------------------------------------------------
# A deterministic-but-varied mock tool. Does not connect to any real
# scheduling system, per the assignment's explicit instruction that this
# "does not need to connect to a real appointment system."

VALID_DEPARTMENTS = [
    "cardiology",
    "dermatology",
    "general medicine",
    "pediatrics",
]


def check_available_slots(department: str, date: str = None) -> Dict[str, Any]:
    """
    Mock tool: returns fake available appointment slots for a department.

    In a production system this would call a real scheduling API. Here it
    deterministically generates plausible slots so the demo is repeatable
    and explainable.
    """
    department_clean = department.lower().strip()
    if department_clean not in VALID_DEPARTMENTS:
        logger.info("check_available_slots: unrecognized department '%s'", department)
        return {
            "department": department,
            "available": False,
            "message": (
                f"'{department}' is not a department I recognize. "
                f"Available departments are: {', '.join(VALID_DEPARTMENTS)}."
            ),
            "slots": [],
        }

    # Generate 3 deterministic-looking mock slots
    base_date = datetime.now() + timedelta(days=1)
    rng = random.Random(department_clean + (date or ""))  # deterministic per input
    slots = []
    for i in range(3):
        day_offset = rng.randint(1, 5)
        hour = rng.choice([9, 10, 11, 14, 15, 16])
        slot_dt = base_date + timedelta(days=day_offset)
        slots.append(slot_dt.strftime(f"%A, %b %d at {hour}:00"))

    logger.info("check_available_slots: department='%s' -> %d mock slots", department_clean, len(slots))
    return {
        "department": department_clean,
        "available": True,
        "message": f"Mock available slots for {department_clean}:",
        "slots": slots,
    }


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

ROUTER_PROMPT = PromptTemplate.from_template(
    """Classify the user's healthcare-related question into exactly one category.

Categories:
- "appointment": the user wants to book, check, or ask about scheduling an \
appointment or appointment availability.
- "document_qa": any other healthcare question, including policy, billing, \
medication, privacy, discharge, or telehealth questions.

Respond with ONLY one word: either appointment or document_qa. No punctuation, \
no explanation.

Question: {question}
Category:"""
)


def _classify_intent(question: str) -> str:
    """Use the LLM to classify intent. Falls back to 'document_qa' on any ambiguity."""
    prompt_text = ROUTER_PROMPT.format(question=question)
    try:
        raw = llm_client.generate(
            system_prompt="You are a precise text classifier. Follow the format exactly.",
            user_prompt=prompt_text,
        )
        label = raw.strip().lower().strip(".")
        if "appointment" in label:
            return "appointment"
        return "document_qa"
    except Exception:
        logger.exception("Intent classification failed; defaulting to document_qa")
        return "document_qa"


def _extract_department(question: str) -> str:
    """Simple extraction of a known department name from the question text."""
    q_lower = question.lower()
    for dept in VALID_DEPARTMENTS:
        if dept in q_lower:
            return dept
    # Common shorthand checks
    if "cardio" in q_lower or "heart" in q_lower:
        return "cardiology"
    if "skin" in q_lower or "derma" in q_lower:
        return "dermatology"
    if "child" in q_lower or "pediatric" in q_lower or "paediatric" in q_lower:
        return "pediatrics"
    return "general medicine"


def route_question(question: str) -> Dict[str, Any]:
    """
    Main entry point for the agentic workflow.

    Returns a dict describing which route was taken and the resulting
    answer/sources, in a shape the /ask endpoint can serialize directly.
    """
    intent = _classify_intent(question)
    logger.info("Router classified question as intent='%s'", intent)

    if intent == "appointment":
        department = _extract_department(question)
        tool_result = check_available_slots(department)

        if tool_result["available"]:
            slots_text = "; ".join(tool_result["slots"])
            answer = (
                f"I can check mock appointment availability. {tool_result['message']} "
                f"{slots_text}. (Note: this is a simulated scheduling tool for demo "
                f"purposes and does not book a real appointment.)"
            )
        else:
            answer = tool_result["message"]

        return {
            "route": "agent_tool",
            "tool": "check_available_slots",
            "answer": answer,
            "sources": [],
            "confidence": "high" if tool_result["available"] else "low",
        }

    # Otherwise: document_qa -> RAG pipeline
    context_chunks = rag.retrieve_context(question)

    if not context_chunks:
        return {
            "route": "rag",
            "tool": None,
            "answer": "I could not find this information in the provided documents.",
            "sources": [],
            "confidence": "low",
        }

    system_prompt, user_prompt = build_prompt(question, context_chunks)
    answer = llm_client.generate(system_prompt, user_prompt)

    avg_score = sum(c["score"] for c in context_chunks) / len(context_chunks)
    confidence = "high" if avg_score >= 0.6 else "medium" if avg_score >= 0.3 else "low"

    sources = [
        {"document": c["document"], "chunk": c["chunk_text"][:300]}
        for c in context_chunks
    ]

    return {
        "route": "rag",
        "tool": None,
        "answer": answer,
        "sources": sources,
        "confidence": confidence,
    }
