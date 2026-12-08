"""Authenticated entry point for the local notebook demo."""

import asyncio
from mimetypes import guess_type

from langgraph.types import Command

from .project import DEMO_DATABASE, EXTRACTION, MANUAL, diagram_file, fingerprint, load_json
from .stage4_agent import (
    READ_PLANS, MaintenanceRequest, build_agent, new_thread, notebook_invoke,
    pending_review, review_reply,
)
from .stage3_agent import live_source
from .stage5_security import (
    GOVERNANCE_DATABASE, authenticate, authorize_reference, governance_connection, record_event,
)


class SecuritySession:
    """Use a verified identity for every request and approval in this session."""

    def __init__(self, actor, agent, governance):
        self._actor = actor
        self._agent = agent
        self._governance = governance
        self._pending = None
        self._lock = asyncio.Lock()

    @property
    def actor(self):
        return self._actor

    def _audit(self, event, outcome):
        with governance_connection(self._governance) as db:
            record_event(db, self.actor, event, outcome)

    async def request(self, request):
        operation = request.get("operation", "manual")
        if not isinstance(operation, str) or (operation != "manual" and operation not in READ_PLANS):
            raise ValueError("Choose a supported operation.")
        if request.keys() - MaintenanceRequest.__annotations__.keys():
            raise ValueError("Use only the request's supported fields.")
        for field, limit in (("question", 2000), ("visual_hint", 400)):
            value = request.get(field, "")
            if not isinstance(value, str) or len(value) > limit:
                raise ValueError(f"Enter at most {limit} characters for {field}.")
        async with self._lock:
            if self._pending:
                raise ValueError("Finish the pending clarification or approval first.")
            thread = new_thread()
            state = await notebook_invoke(self._agent, request, thread)
            return self._response(state, thread, operation)

    async def resume(self, value):
        async with self._lock:
            if self._pending is None:
                raise ValueError("There is no pending clarification or ticket review.")
            review, thread, operation = self._pending
            if not isinstance(value, str):
                raise ValueError("Enter a text reply.")
            if review.get("kind") == "ticket_approval":
                if value not in {"approve", "reject"}:
                    raise ValueError("Enter approve or reject after reviewing the draft.")
                command = review_reply(review, value)
            else:
                command = Command(resume=value)
            state = await notebook_invoke(self._agent, command, thread)
            return self._response(state, thread, operation)

    def _response(self, state, thread, operation):
        review = pending_review(state)
        # A paused subgraph exposes its answer inside the interruption payload.
        answer = state.get("answer") or (review.get("answer") if review else None)
        diagram = state.get("selected_image")
        self._pending = (review, thread, operation) if review else None
        if answer:
            try:
                for claim in answer["claims"]:
                    authorize_reference(self.actor, claim["source_id"])
                if diagram:
                    authorize_reference(self.actor, diagram["source_id"])
            except PermissionError:
                self._pending = None
                self._audit(operation, "access_denied")
                return {"status": "access_denied"}

        status = answer["status"] if answer else state["status"]
        response = {"status": status}
        if answer:
            response.update(answer=answer, method=state.get("method"))
        if diagram and status == "answered":
            response["diagram"] = {"source_id": diagram["source_id"], "figure_id": diagram["figure_id"]}
        if review and review.get("kind") == "ticket_approval":
            response.update(status="awaiting_approval", draft=dict(review["draft"]))
        for field in ("records", "ticket"):
            if field in state:
                response[field] = state[field]
        self._audit(operation, response["status"])
        return response

    def open_citation(self, reference):
        """Open the authorized PDF page, or the diagram for an image citation."""
        try:
            authorize_reference(self.actor, reference)
        except PermissionError:
            self._audit("open_citation", "access_denied")
            raise
        for filename in ("texts.json", "tables.json", "images.json"):
            for record in load_json(EXTRACTION / filename):
                source_id = f"{record['document_id']}:p{record['page']}:{record['element_id']}"
                if source_id != reference:
                    continue
                page = record["page"]
                if filename == "images.json":
                    path = diagram_file(record["image_path"])
                    if fingerprint(path) != record["image_sha256"]:
                        raise ValueError("The diagram changed after extraction.")
                    media_type, _ = guess_type(path.name)
                    if media_type not in {"image/png", "image/jpeg", "image/webp"}:
                        raise ValueError("This diagram format is unsupported.")
                    result = {"page": page, "figure": record["figure_id"],
                              "image": path.read_bytes(), "media_type": media_type}
                else:
                    pages = load_json(EXTRACTION / "texts.json")
                    text = next((item for item in pages if item["page"] == page), None)
                    if text is None or text["document_sha256"] != fingerprint(MANUAL):
                        raise ValueError("The extracted page does not match the current manual.")
                    result = {"page": page, "text": text["text"]}
                self._audit("open_citation", "allowed")
                return result
        self._audit("open_citation", "not_found")
        raise ValueError("This citation does not name a source in the manual.")

    def audit_events(self):
        with governance_connection(self._governance) as db:
            return db.execute(
                "SELECT occurred_at, event, outcome FROM security_events WHERE actor = ? ORDER BY event_id",
                (self.actor,),
            ).fetchall()


def sign_in(actor, password, *, governance=GOVERNANCE_DATABASE, database=DEMO_DATABASE,
            provider="ollama", source=live_source, generate=None):
    """Verify the password before assigning a role or opening any protected workflow."""
    actor = authenticate(governance, actor, password)
    agent = build_agent(database, actor=actor, source=source, generate=generate, provider=provider)
    return SecuritySession(actor, agent, governance)
