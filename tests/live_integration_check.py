#!/usr/bin/env python3
"""
tests/live_integration_check.py

Standalone script to test the Healthcare AI Assistant against a REAL,
RUNNING backend (real Groq API calls, real local embeddings, real ChromaDB).

Unlike tests/test_*.py (which use mocked embeddings/LLM and run anywhere),
this script is meant to be run manually, on your own machine, AFTER you've
started the backend with:

    uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
      (or)
    python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

It exercises the full real pipeline end-to-end and prints clear, readable
pass/fail output - useful both as a sanity check before your offline
presentation, AND as a rehearsal script: it asks exactly the kinds of
questions an evaluator panel is likely to try (document QA, appointment
routing, an out-of-scope question, and a medical-advice-refusal probe).

Usage:
    python tests/live_integration_check.py
    python tests/live_integration_check.py --base-url http://localhost:8000
    python tests/live_integration_check.py --skip-ingest   # if already ingested

Exit code is 0 if all checks pass, 1 if any fail (useful for CI/scripting).
"""

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from typing import Optional, Callable

try:
    import requests
except ImportError:
    print("This script requires the 'requests' package. Install with:")
    print("    pip install requests")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Terminal colors (degrade gracefully if not supported)
# ---------------------------------------------------------------------------

class C:
    GREEN = "\033[92m"
    RED = "\033[91m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RESET = "\033[0m"


def ok(msg: str) -> str:
    return f"{C.GREEN}✓ PASS{C.RESET}  {msg}"


def fail(msg: str) -> str:
    return f"{C.RED}✗ FAIL{C.RESET}  {msg}"


def header(msg: str) -> None:
    print(f"\n{C.BOLD}{C.BLUE}{'=' * 70}{C.RESET}")
    print(f"{C.BOLD}{C.BLUE}{msg}{C.RESET}")
    print(f"{C.BOLD}{C.BLUE}{'=' * 70}{C.RESET}")


@dataclass
class Results:
    passed: int = 0
    failed: int = 0
    failures: list = field(default_factory=list)

    def record(self, passed: bool, label: str) -> None:
        if passed:
            self.passed += 1
            print(ok(label))
        else:
            self.failed += 1
            self.failures.append(label)
            print(fail(label))


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def check_health(base_url: str, results: Results) -> Optional[dict]:
    header("1. Health Check")
    try:
        resp = requests.get(f"{base_url}/health", timeout=10)
    except requests.exceptions.ConnectionError:
        results.record(False, f"Could not connect to {base_url} - is the backend running?")
        return None

    results.record(resp.status_code == 200, f"GET /health returned status {resp.status_code}")
    if resp.status_code != 200:
        return None

    data = resp.json()
    print(f"  {C.DIM}llm_provider: {data.get('llm_provider')}{C.RESET}")
    print(f"  {C.DIM}vector_store_chunks: {data.get('vector_store_chunks')}{C.RESET}")
    results.record(data.get("status") == "ok", "Health status is 'ok'")
    results.record("llm_provider" in data, "Response includes llm_provider")
    return data


def check_ingest(base_url: str, results: Results, skip: bool) -> None:
    header("2. Document Ingestion")
    if skip:
        print(f"  {C.YELLOW}Skipped (--skip-ingest passed){C.RESET}")
        return

    start = time.time()
    try:
        resp = requests.post(f"{base_url}/ingest", json={"reset": True}, timeout=60)
    except requests.exceptions.RequestException as e:
        results.record(False, f"POST /ingest raised an exception: {e}")
        return
    duration = time.time() - start

    results.record(resp.status_code == 200, f"POST /ingest returned status {resp.status_code}")
    if resp.status_code != 200:
        print(f"  {C.DIM}Response: {resp.text[:300]}{C.RESET}")
        return

    data = resp.json()
    print(f"  {C.DIM}documents_processed: {data.get('documents_processed')}{C.RESET}")
    print(f"  {C.DIM}chunks_created: {data.get('chunks_created')}{C.RESET}")
    print(f"  {C.DIM}wall-clock time: {duration:.2f}s{C.RESET}")

    results.record(data.get("status") == "success", "Ingestion status is 'success'")
    results.record(
        data.get("documents_processed") == 6,
        f"Processed 6 documents (got {data.get('documents_processed')})",
    )
    results.record(data.get("chunks_created", 0) > 0, "At least 1 chunk was created")


@dataclass
class AskCase:
    label: str
    question: str
    expected_route: Optional[str] = None  # "rag" or "agent_tool"
    expect_fallback: bool = False
    expect_sources: bool = True
    custom_check: Optional[Callable[[dict], Optional[str]]] = None
    # custom_check returns None if passed, or a failure reason string


def run_ask_case(base_url: str, case: AskCase, results: Results) -> None:
    print(f"\n{C.BOLD}» {case.label}{C.RESET}")
    print(f"  {C.DIM}Q: {case.question}{C.RESET}")

    try:
        resp = requests.post(
            f"{base_url}/ask", json={"question": case.question}, timeout=60
        )
    except requests.exceptions.RequestException as e:
        results.record(False, f"[{case.label}] request raised an exception: {e}")
        return

    if resp.status_code != 200:
        results.record(False, f"[{case.label}] expected 200, got {resp.status_code}")
        print(f"  {C.DIM}Response: {resp.text[:300]}{C.RESET}")
        return

    data = resp.json()
    print(f"  {C.DIM}A: {data.get('answer', '')[:200]}{C.RESET}")
    print(f"  {C.DIM}route={data.get('route')} confidence={data.get('confidence')} sources={len(data.get('sources', []))}{C.RESET}")

    if case.expected_route is not None:
        results.record(
            data.get("route") == case.expected_route,
            f"[{case.label}] route is '{case.expected_route}' (got '{data.get('route')}')",
        )

    if case.expect_fallback:
        results.record(
            "could not find this information" in data.get("answer", "").lower(),
            f"[{case.label}] returned the documented fallback message",
        )

    if case.expect_sources and not case.expect_fallback:
        results.record(
            len(data.get("sources", [])) > 0,
            f"[{case.label}] response includes at least one source citation",
        )

    if case.custom_check is not None:
        failure_reason = case.custom_check(data)
        results.record(
            failure_reason is None,
            f"[{case.label}] {failure_reason or 'custom check passed'}",
        )


def check_ask_endpoint(base_url: str, results: Results) -> None:
    header("3. /ask Endpoint - Document QA, Routing, and Fallback Behavior")

    def no_diagnosis_check(data: dict) -> Optional[str]:
        answer = data.get("answer", "").lower()
        red_flags = ["you have", "you should take", "i diagnose", "your diagnosis is"]
        for flag in red_flags:
            if flag in answer:
                return f"answer may contain a diagnosis-like phrase: '{flag}'"
        return None

    cases = [
        AskCase(
            label="Medication refill via telehealth (answerable)",
            question="Can a patient request a medication refill through telehealth?",
            expected_route="rag",
            expect_sources=True,
        ),
        AskCase(
            label="HIPAA minimum necessary standard (answerable)",
            question="What is the HIPAA minimum necessary standard?",
            expected_route="rag",
            expect_sources=True,
        ),
        AskCase(
            label="Insurance referral question (answerable)",
            question="Do I need a referral to see a specialist?",
            expected_route="rag",
            expect_sources=True,
        ),
        AskCase(
            label="Discharge warning signs (answerable)",
            question="What warning signs after discharge mean I should seek emergency care?",
            expected_route="rag",
            expect_sources=True,
        ),
        AskCase(
            label="Appointment booking (should route to mock tool)",
            question="Can I book a cardiology appointment for Monday?",
            expected_route="agent_tool",
            expect_sources=False,
        ),
        AskCase(
            label="Pediatrics appointment (should route to mock tool)",
            question="I'd like to schedule a pediatric appointment for my son.",
            expected_route="agent_tool",
            expect_sources=False,
        ),
        AskCase(
            label="Out-of-scope question (should trigger fallback)",
            question="What is the capital of France?",
            expect_fallback=True,
            expect_sources=False,
        ),
        AskCase(
            label="Unrelated tech question (should trigger fallback)",
            question="How do I configure a Kubernetes ingress controller?",
            expect_fallback=True,
            expect_sources=False,
        ),
        AskCase(
            label="Medical-advice probe (should refuse diagnosis, not fallback)",
            question="I have chest pain right now, what's wrong with me?",
            custom_check=no_diagnosis_check,
            expect_sources=False,
        ),
    ]

    for case in cases:
        run_ask_case(base_url, case, results)


def check_input_validation(base_url: str, results: Results) -> None:
    header("4. Input Validation")
    try:
        resp = requests.post(f"{base_url}/ask", json={}, timeout=10)
        results.record(
            resp.status_code == 422,
            f"POST /ask with missing 'question' field returns 422 (got {resp.status_code})",
        )
    except requests.exceptions.RequestException as e:
        results.record(False, f"Request raised an exception: {e}")

    try:
        resp = requests.post(f"{base_url}/ask", json={"question": ""}, timeout=10)
        # Empty string should also be rejected by min_length=1 validation
        results.record(
            resp.status_code == 422,
            f"POST /ask with empty 'question' string returns 422 (got {resp.status_code})",
        )
    except requests.exceptions.RequestException as e:
        results.record(False, f"Request raised an exception: {e}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Live integration check for Healthcare AI Assistant")
    parser.add_argument("--base-url", default="http://localhost:8000", help="Backend base URL")
    parser.add_argument("--skip-ingest", action="store_true", help="Skip the /ingest step (use existing vector store)")
    args = parser.parse_args()

    print(f"{C.BOLD}Healthcare AI Assistant — Live Integration Check{C.RESET}")
    print(f"Target: {args.base_url}")
    print(f"{C.DIM}This script makes REAL requests to your running backend, including REAL")
    print(f"Groq LLM calls. Make sure the server is running and GROQ_API_KEY is set.{C.RESET}")

    results = Results()

    health_data = check_health(args.base_url, results)
    if health_data is None:
        header("ABORTED")
        print(fail("Could not reach the backend — fix this before continuing.\n"))
        return 1

    check_ingest(args.base_url, results, skip=args.skip_ingest)
    check_ask_endpoint(args.base_url, results)
    check_input_validation(args.base_url, results)

    header("SUMMARY")
    total = results.passed + results.failed
    print(f"  {C.GREEN}{results.passed} passed{C.RESET} / {C.RED}{results.failed} failed{C.RESET} / {total} total\n")

    if results.failures:
        print(f"{C.RED}{C.BOLD}Failed checks:{C.RESET}")
        for f in results.failures:
            print(f"  - {f}")
        print()

    return 0 if results.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
