"""Run the MaintiDoc documentary workflow and its Stage 3 evaluation."""

import argparse
import json
import re
import subprocess
import sys
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict

import httpx
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from . import stage2_retrieval as retrieval


class AgentState(TypedDict, total=False):
    question: str
    visual_hint: str
    route: str
    text_hits: list[dict]
    image_hits: list[dict]
    ocr: dict[str, str]
    evidence: dict[str, str]
    selected_pages: list[int]
    selected_image: dict | None
    answer: dict
    method: str
    citation_issues: list[str]
    error: str
    trace: list[str]


def outcome(status, clarification=None):
    return {"status": status, "claims": [], "clarification_question": clarification}


def graph_step(state, name, **updates):
    return {"trace": [*state.get("trace", []), name], **updates}


def classify(state):
    question = state.get("question", "").strip()
    visual_hint = state.get("visual_hint", "").strip()
    if not question:
        return graph_step(
            state, "classify", route="empty", method="input check",
            answer=outcome("invalid_input", "Enter a question about the manual."),
        )
    visual_request = re.search(
        r"\b(?:figures?|schemas?|diagrams?|illustrations?|images?|photos?)\b|رسم|صورة",
        retrieval.normalize(question),
    )
    return graph_step(
        state, "classify", question=question,
        route="multimodal" if visual_hint or visual_request else "text",
        visual_hint=visual_hint,
    )


def retrieve(source, modality):
    """Wrap the Stage 2 retrievers as graph nodes."""
    def node(state):
        name = f"retrieve_{modality}"
        try:
            data = source(modality, state["question"], state["visual_hint"])
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
            return graph_step(state, name, error=str(error))
        return graph_step(state, name, **data)

    return node


def assemble_evidence(state):
    pages, evidence, image = retrieval.build_evidence(
        state["text_hits"], state.get("image_hits", []), state.get("ocr", {}),
    )
    return graph_step(
        state, "assemble_evidence", selected_pages=pages,
        evidence=evidence, selected_image=image,
    )


def draft_answer(generate, provider):
    def node(state):
        question = state["question"]
        evidence = state.get("evidence", {})
        if not evidence:
            return graph_step(
                state, "draft_answer", method="empty evidence",
                answer=outcome("insufficient_evidence"),
            )
        draft = retrieval.alarm_answer(question, evidence)
        method = "structured alarm rows"
        if draft is None:
            draft = retrieval.documentary_answer(question, evidence, state["selected_image"])
            method = "retrieved document evidence"
        if draft is None:
            method = provider
            try:
                draft = generate(question, evidence, state["selected_image"])
            except (OSError, RuntimeError, ValueError, httpx.RequestError) as error:
                return graph_step(state, "draft_answer", error=str(error))
        return graph_step(state, "draft_answer", answer=draft, method=method)

    return node


def validate_answer(state):
    draft = state["answer"]
    try:
        if not isinstance(draft["claims"], list):
            raise TypeError("The claims field must be a list.")
        if draft["status"] not in {"answered", "needs_clarification", "insufficient_evidence"}:
            raise ValueError("The answer status is invalid.")
        clarification = draft["clarification_question"]
        if draft["status"] == "needs_clarification" and (
            not isinstance(clarification, str) or not clarification.strip()
        ):
            raise ValueError("The clarification question is missing.")
        for claim in draft["claims"]:
            if any(not isinstance(claim[field], str) or not claim[field].strip()
                   for field in ("text", "source_id", "quote")):
                raise ValueError("A claim has an empty or invalid field.")
        issues = retrieval.checked_claims(draft, state["evidence"])
    except (KeyError, TypeError, ValueError) as error:
        issues = [f"Invalid answer format: {error}"]
    answer = outcome("citation_rejected") if issues else draft
    return graph_step(state, "validate_answer", answer=answer, citation_issues=issues)


def wait_for_code(state):
    code_input = interrupt({
        "question": state["answer"]["clarification_question"],
        "answer": state["answer"],
    })
    code_options = retrieval.codes(str(code_input))
    if len(code_options) != 1:
        return graph_step(
            state, "wait_for_code", route="empty", method="input check",
            answer=outcome("invalid_input", "Enter one displayed alarm code, for example AL-04."),
        )
    code = next(iter(code_options))
    question = f"Que signifie le code d’alarme {code} sur le SAN-LAB 2000 ?"
    answer = retrieval.alarm_answer(question, state["evidence"])
    if answer and answer["status"] == "answered":
        return graph_step(
            state, "wait_for_code", question=question, visual_hint="", route="text",
            selected_image=None, answer=answer, method="structured alarm rows",
        )
    return graph_step(
        state, "wait_for_code",
        question=question,
        visual_hint="", route="text", text_hits=[], image_hits=[], ocr={},
        evidence={}, selected_pages=[], selected_image=None, citation_issues=[],
    )


def finish(state):
    if state.get("error"):
        return graph_step(state, "finish", answer=outcome("runtime_error"), method="runtime error")
    return graph_step(state, "finish")


def after_text(state):
    if state.get("error"):
        return "finish"
    return "retrieve_images" if state["route"] == "multimodal" else "assemble_evidence"


def after_code(state):
    if state["route"] == "empty":
        return "finish"
    if state["answer"]["status"] == "answered":
        return "validate_answer"
    return "retrieve_text"


def build_workflow(source, generate=None, *, provider=retrieval.DEFAULT_PROVIDER):
    """Build the documentary workflow for standalone use or as a subgraph."""
    if provider not in retrieval.ANSWER_MODELS:
        raise ValueError("Choose 'groq' or 'ollama' as the answer provider.")
    if generate is None:
        generate = partial(retrieval.generate_answer, provider=provider)

    graph = StateGraph(AgentState)
    graph.add_node("classify", classify)
    graph.add_node("retrieve_text", retrieve(source, "text"))
    graph.add_node("retrieve_images", retrieve(source, "images"))
    graph.add_node("assemble_evidence", assemble_evidence)
    graph.add_node("draft_answer", draft_answer(generate, provider))
    graph.add_node("validate_answer", validate_answer)
    graph.add_node("wait_for_code", wait_for_code)
    graph.add_node("finish", finish)
    graph.add_edge(START, "classify")
    graph.add_conditional_edges(
        "classify", lambda state: "finish" if state["route"] == "empty" else "retrieve_text",
        ["finish", "retrieve_text"],
    )
    graph.add_conditional_edges("retrieve_text", after_text, ["finish", "retrieve_images", "assemble_evidence"])
    graph.add_conditional_edges(
        "retrieve_images", lambda state: "finish" if state.get("error") else "assemble_evidence",
        ["finish", "assemble_evidence"],
    )
    graph.add_edge("assemble_evidence", "draft_answer")
    graph.add_conditional_edges(
        "draft_answer", lambda state: "finish" if state.get("error") else "validate_answer",
        ["finish", "validate_answer"],
    )
    graph.add_conditional_edges(
        "validate_answer",
        lambda state: "wait_for_code" if state["answer"]["status"] == "needs_clarification" else "finish",
        ["wait_for_code", "finish"],
    )
    graph.add_conditional_edges(
        "wait_for_code", after_code, ["finish", "validate_answer", "retrieve_text"],
    )
    graph.add_edge("finish", END)
    return graph


def build_graph(source, generate=None, *, provider=retrieval.DEFAULT_PROVIDER):
    """Compile the standalone Stage 3 workflow with a clarification checkpoint."""
    return build_workflow(source, generate, provider=provider).compile(checkpointer=InMemorySaver())


def live_source(modality, question, visual_hint):
    """Run one encoder in a worker process so its memory is freed at exit."""
    with TemporaryDirectory(prefix="maintidoc-stage3-") as directory:
        path = Path(directory)
        request = path / "request.json"
        result = path / "result.json"
        retrieval.save_json(request, {"question": question, "visual_hint": visual_hint})
        run = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "-m", "steps.stage3_agent",
             "worker", modality, str(request), str(result)],
            cwd=retrieval.ROOT, encoding="utf-8", capture_output=True, timeout=300,
        )
        if run.returncode:
            raise RuntimeError((run.stderr or run.stdout).strip())
        return retrieval.load_json(result)


def worker(modality, request_path, result_path):
    request = retrieval.load_json(request_path)
    case = {"id": "request", "question": request["question"]}
    if modality == "text":
        text = retrieval.compute_text([case])["request"]["ranked"]
        data = {"text_hits": text}
    else:
        case["visual_query"] = request["visual_hint"] or request["question"]
        images, ocr = retrieval.compute_images([case])
        data = {"image_hits": images["request"]["ranked"], "ocr": ocr}
    retrieval.save_json(result_path, data)


def replay_source():
    """Replay actual Stage 2 retrieval artifacts for a quick orchestration check."""
    text = retrieval.load_json(retrieval.EVALUATION / "stage2_text_hits.json")
    images = retrieval.load_json(retrieval.EVALUATION / "stage2_image_hits.json")
    if {text["document_sha256"], images["document_sha256"]} != {retrieval.fingerprint(retrieval.MANUAL)}:
        raise ValueError("Saved Stage 2 results belong to a different manual.")
    cases_by_question = {case["question"]: case for case in retrieval.cases()}

    def source(modality, question, visual_hint):
        if question not in cases_by_question:
            raise ValueError("This question has no saved retrieval run. Use the live workflow.")
        case = cases_by_question[question]
        case_id = case["id"]
        if modality == "text":
            return {"text_hits": text["hits"][case_id]["ranked"]}
        if (visual_hint or question) != case.get("visual_query"):
            raise ValueError("This visual description has no saved retrieval run.")
        return {"image_hits": images["hits"][case_id]["ranked"], "ocr": images["ocr"]}

    return source


def run_summary(state):
    image = state.get("selected_image")
    paused = state.get("__interrupt__", ())
    return {
        "question": state.get("question"),
        "route": state.get("route"),
        "trace": state.get("trace", []),
        "selected_pages": state.get("selected_pages", []),
        "selected_figure": image["figure_id"] if image else None,
        "method": state.get("method"),
        "answer": state.get("answer"),
        "citation_issues": state.get("citation_issues", []),
        "awaiting_user": bool(paused),
        "error": state.get("error"),
    }


def evaluate(live, provider=retrieval.DEFAULT_PROVIDER):
    source = live_source if live else replay_source()
    graph = build_graph(source, provider=provider)
    cases = {case["id"]: case for case in retrieval.cases()}
    results = {}
    # Live runs exercise both Qdrant collections. Replay also exercises error handling.
    case_ids = ("Q1", "Q3", "Q4", "Q5") if live else ("Q3", "Q4", "Q5")
    for case_id in case_ids:
        case = cases[case_id]
        print(f"Running {case_id}...", flush=True)
        config = {"configurable": {"thread_id": case_id}}
        state = graph.invoke(
            {"question": case["question"], "visual_hint": case.get("visual_query", "")}, config,
        )
        results[case_id] = run_summary(state)
        if case_id == "Q4" and results[case_id]["awaiting_user"]:
            confirmed = graph.invoke(Command(resume="AL-04"), config)
            results["Q4_follow_up"] = run_summary(confirmed)

    assert results["Q3"]["answer"]["status"] == "answered", results["Q3"]
    assert results["Q3"]["selected_figure"] == "FIG-02", results["Q3"]
    assert "retrieve_images" in results["Q3"]["trace"], results["Q3"]
    assert results["Q4"]["awaiting_user"], results["Q4"]
    assert retrieval.codes(" ".join(claim["text"] for claim in results["Q4"]["answer"]["claims"])) == {
        "AL-01", "AL-02", "AL-04",
    }, results["Q4"]
    follow_up = results["Q4_follow_up"]
    assert follow_up["answer"]["status"] == "answered" and not follow_up["awaiting_user"], follow_up
    assert follow_up["answer"]["claims"][0]["text"] == "AL-04 — Capacite libre faible", follow_up
    assert "wait_for_code" in follow_up["trace"], follow_up
    assert follow_up["trace"].count("retrieve_text") == 1, follow_up
    assert results["Q5"]["answer"]["status"] == "insufficient_evidence", results["Q5"]
    assert all(not result["citation_issues"] for result in results.values())

    if live:
        generated = results["Q1"]
        assert generated["method"] == provider, generated
        assert generated["answer"]["status"] == "answered", generated
        assert any("A et B" in claim["quote"] for claim in generated["answer"]["claims"]), generated
    else:
        def unverified_answer(question, evidence, image):
            return retrieval.supported_answer("answered", "Test claim", "invented:id", "Test quote")

        rejecting_graph = build_graph(source, unverified_answer)
        rejected = rejecting_graph.invoke(
            {"question": cases["Q1"]["question"]}, {"configurable": {"thread_id": "bad-citation"}},
        )
        results["citation_rejection"] = run_summary(rejected)
        assert rejected["answer"]["status"] == "citation_rejected" and rejected["citation_issues"]
        assert not rejected["answer"]["claims"]

        empty = graph.invoke({"question": " "}, {"configurable": {"thread_id": "empty"}})
        results["empty_input"] = run_summary(empty)
        assert empty["answer"]["status"] == "invalid_input"

        invalid_thread = {"configurable": {"thread_id": "invalid-code"}}
        pending = graph.invoke({"question": cases["Q4"]["question"]}, invalid_thread)
        assert run_summary(pending)["awaiting_user"]
        invalid = graph.invoke(Command(resume="I cannot read the code"), invalid_thread)
        results["invalid_follow_up"] = run_summary(invalid)
        assert invalid["answer"]["status"] == "invalid_input"

        unknown = graph.invoke(
            {"question": "A question absent from the replay"},
            {"configurable": {"thread_id": "unavailable-retrieval"}},
        )
        results["retrieval_error"] = run_summary(unknown)
        assert unknown["answer"]["status"] == "runtime_error"

    report = {"mode": "live" if live else "replay", "results": results}
    if live:
        report.update(answer_provider=provider, answer_model=retrieval.ANSWER_MODELS[provider])
    filename = f"stage3_{provider}_live_report.json" if live else "stage3_replay_report.json"
    path = retrieval.EVALUATION / filename
    retrieval.save_json(path, report)
    for case_id, result in results.items():
        print(f"{case_id}: {result['answer']['status']} | {' -> '.join(result['trace'])}", flush=True)
    print(f"Saved {path.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("replay", help="Verify routing with saved Stage 2 retrieval results.")
    live = subcommands.add_parser("live", help="Evaluate routing with fresh Qdrant retrieval.")
    live.add_argument("--provider", choices=retrieval.ANSWER_MODELS, default=retrieval.DEFAULT_PROVIDER)
    ask = subcommands.add_parser("ask", help="Ask one question about the manual.")
    ask.add_argument("question")
    ask.add_argument("--provider", choices=retrieval.ANSWER_MODELS, default="ollama")
    ask.add_argument("--visual-hint", default="")
    ask.add_argument("--replay", action="store_true", help="Use saved hits for a known evaluation question.")
    internal = subcommands.add_parser("worker", help=argparse.SUPPRESS)
    internal.add_argument("modality", choices=("text", "images"))
    internal.add_argument("request", type=Path)
    internal.add_argument("result", type=Path)
    args = parser.parse_args()
    if args.command == "worker":
        worker(args.modality, args.request, args.result)
    elif args.command == "live":
        evaluate(live=True, provider=args.provider)
    elif args.command == "ask":
        source = replay_source() if args.replay else live_source
        agent = build_graph(source, provider=args.provider)
        request = {"question": args.question, "visual_hint": args.visual_hint}
        summary = run_summary(agent.invoke(request, {"configurable": {"thread_id": "cli"}}))
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        if summary["error"]:
            raise SystemExit(1)
    else:
        evaluate(live=False)


if __name__ == "__main__":
    main()
