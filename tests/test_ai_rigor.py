import sys
import os
import pytest
import asyncio
import re

# 1. PATH SETUP: This allows the test to "see" inside the backend folder
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
backend_dir = os.path.join(root_dir, 'backend')

if root_dir not in sys.path:
    sys.path.append(root_dir)
if backend_dir not in sys.path:
    sys.path.append(backend_dir)


# Failure kinds caused by the Gemini service, not by this code (see Gate 0)
OUTSIDE_OUR_CONTROL = {"transient", "rate_limited", "quota_exhausted"}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_research_integrity_locally():
    """
    Live end-to-end check (calls external APIs, needs GEMINI_API_KEY).
    Ensures the LangGraph logic executes and returns a state with
    verifiable references. Run with: pytest -m integration -s
    """
    # 2. IMPORT (lazy): importing the backend pulls in heavy ML dependencies,
    # so it happens here and not at collection time. This keeps the fast unit
    # tests runnable without torch or API keys.
    from backend.main import initialize_research_session, run_research_query

    print(f"\n--- Initializing Local Research Session ---")

    # Initialize using your main.py logic
    system = initialize_research_session()

    # Test Query (Use a specific one to ensure RAG triggers)
    query = "Thermal stability of CsPbI3 perovskites."

    # Execute the query headlessly
    final_state = await asyncio.to_thread(run_research_query, system, query)

    # Ensure final_state is a dictionary
    if not isinstance(final_state, dict):
        final_state = {"final_report": str(final_state)}

    # --- LLMOps VALIDATION GATES ---

    # Gate 0: The run itself must have finished. A run that stopped on an error can still carry a report
    # from an earlier step, which once let this test pass although the pipeline had failed.
    # A run that Gemini stopped (overloaded, rate limit, daily quota used up) says nothing about this code, so it is
    # reported as INCONCLUSIVE (skipped; the workflow shows a warning) instead of failed: a red audit must mean that
    # the pipeline is broken. A bad key or model name stays a failure, because a person has to fix it.
    failure = final_state.get("failure")
    if failure and failure.get("kind") in OUTSIDE_OUR_CONTROL:
        reason = f"Gemini stopped the run in {failure.get('agent')} ({failure.get('kind')}): {failure.get('message')}"
        print(f"\nAUDIT INCONCLUSIVE: {reason}")
        pytest.skip(f"Inconclusive: {reason}")
    assert not failure, f"❌ Error: the run stopped before it finished: {failure}"

    # Gate 1: Report Generation
    final_report = final_state.get("final_report", "")
    assert final_report and len(final_report) > 50, "❌ Error: Final report missing or too short."

    # Gate 2: Evidence Grounding
    references = final_state.get("references", [])
    assert isinstance(references, list), "❌ Error: References must be a list."
    assert len(references) > 0, "❌ Error: No citations found. The AI might be hallucinating."

    # Gate 3: Logic Path Verification
    visited_nodes = final_state.get("visited_nodes", [])
    assert len(visited_nodes) > 2, "❌ Error: Graph reached END too quickly. Agents were bypassed."

    # A pass with an unreviewed report is weaker: the final audit did not happen. Say whether the refinement loop
    # was still exercised (an earlier evaluation can have sent the run through a cycle before the last one failed).
    if final_state.get("evaluation_unavailable"):
        if final_state.get("refinement_retries", 0) > 0:
            print("⚠️  The final evaluation could not review this report (quota or API error). An earlier evaluation did send the run through a refinement cycle, so the refinement path WAS exercised; only the last audit is missing.")
        else:
            print("⚠️  The evaluation agent could not review this report (quota or API error), so the audit and refinement path were NOT exercised by this run.")

    print(f"\n✅ Local Test Passed: AI reasoning is grounded and traceable.")

    # --- ADVANCED LLMOps GATES ---

    # Gate 4: Citation Integrity (Anti-Hallucination Check)
    # The reference list is built by code from the sources the report actually cites (state["sources"]), so the
    # numbers in the report must be exactly 1..N for the N recorded sources: none invented, none skipped.
    sources = final_state.get("sources", [])
    num_sources = len(sources)
    report_citations = set(map(int, re.findall(r'\[(\d+)\]', final_report)))

    assert len(report_citations) > 0, "❌ LLMOps Alert: Report generated without any citations."
    assert report_citations == set(range(1, num_sources + 1)), (
        f"❌ Hallucination Detected: the report cites {sorted(report_citations)}, "
        f"but {num_sources} source(s) were recorded."
    )

    # Gate 5: Evidence Use (informational): how many of the retrieved documents the report cites
    raw_tool_data = final_state.get("raw_tool_data", [])
    raw_data_count = len(raw_tool_data)

    if raw_data_count > 0:
        print(f"📊 Sources cited: {num_sources} of {raw_data_count} retrieved documents ({num_sources / raw_data_count:.0%})")
    print(f"🧹 Invalid citations removed by code: {final_state.get('invalid_citations_removed', 0)}")

    print("\n" + "="*50)
    print("FINAL REPORT GENERATED BY AGENT:")
    print("="*50)
    print(final_report)
    print("="*50)