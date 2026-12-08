"""Test the final web application without hosted model or Telegram credentials."""

import asyncio
import secrets
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

from .project import DATA, EVALUATION, EXTRACTION, load_json, save_json
from .stage2_retrieval import supported_answer
from .stage3_agent import replay_source
from .stage4_demo import persisted_tickets
from .stage5_security import enroll
from .stage5_session import sign_in
from .stage7_app import create_app
from .stage7_photo import prepare_photo
from .stage7_telegram import TelegramReader


ORIGIN = "http://127.0.0.1"
ORANGE = "Que signifie un voyant orange sur le SAN-LAB 2000 ?"
FIGURE = "Which figure shows the two independent Fibre Channel paths?"


async def verify(directory):
    governance, database = directory / "auth.sqlite3", directory / "tickets.sqlite3"
    passwords = {actor: secrets.token_urlsafe(18) for actor in ("technician", "observer", "other-team")}
    for actor, password in passwords.items():
        enroll(governance, actor, password)

    def factory(actor, password, *, provider, source):
        def fictional_answer(question, evidence, image):
            quote = "deux controleurs (A et B)"
            reference = next(ref for ref, text in evidence.items() if quote in text)
            return supported_answer("answered", "Deux contrôleurs, A et B.", reference, quote)

        return sign_in(actor, password, governance=governance, database=database,
                       provider=provider, source=replay_source(), generate=fictional_answer)

    photo_calls = []

    def observation(encoded, provider):
        assert prepare_photo(encoded).startswith(b"\xff\xd8")
        photo_calls.append(provider)
        return "two independent Fibre Channel paths multipathing network switches"

    app = create_app(session_factory=factory, photo_reader=observation)

    def browser():
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=ORIGIN,
                                 headers={"Origin": ORIGIN})

    async def login(client, actor, mode="replay"):
        response = await client.post("/api/login", json={
            "username": actor, "password": passwords[actor], "mode": mode, "provider": "groq",
        })
        assert response.status_code == 200, response.text
        cookie = response.headers["set-cookie"]
        assert "HttpOnly" in cookie and "SameSite=strict" in cookie
        return response.json()

    async with browser() as technician, browser() as observer, browser() as outsider:
        home = await technician.get("/")
        assert home.status_code == 200 and "Assistant documentaire" in home.text
        assert "frame-ancestors 'none'" in home.headers["content-security-policy"]
        assert (await technician.get("/assets/app.js")).status_code == 200
        assert (await technician.get("/api/me")).status_code == 401
        wrong = await technician.post("/api/login", json={"username": "technician", "password": "wrong"})
        assert wrong.status_code == 401
        cross_site = await technician.post("/api/login", headers={"Origin": "https://example.invalid"}, json={})
        assert cross_site.status_code == 403
        assert (await technician.get("/healthz", headers={"Host": "example.invalid"})).status_code == 400

        tech = await login(technician, "technician")
        assert tech["can_write"] and tech["provider"] == "groq"
        asked = await technician.post("/api/ask", json={"question": ORANGE})
        assert asked.json()["status"] == "needs_clarification", asked.text
        assert (await technician.get("/api/me")).json()["pending"]["status"] == "needs_clarification"
        follow = await technician.post("/api/resume", json={"reply": "AL-04"})
        ref = follow.json()["answer"]["claims"][0]["source_id"]
        page = await technician.get("/api/citation", params={"ref": ref})
        assert follow.json()["status"] == "answered" and page.json()["page"] == 5

        visual = await technician.post("/api/ask", json={"question": FIGURE})
        diagram = visual.json()["diagram"]
        source = await technician.get("/api/citation", params={"ref": diagram["source_id"]})
        assert source.headers["content-type"] == "image/png" and diagram["figure_id"] == "FIG-02"

        read = {"operation": "equipment_context", "equipment_id": "SAN-LAB-2000"}
        records = await technician.post("/api/maintenance", json=read)
        assert records.json()["status"] == "read_complete"
        assert len(records.json()["records"]["get_equipment_history"]["history"]) == 2
        payload = {**read, "operation": "create_ticket", "title": "Temporary test",
                   "description": "Fictional Stage 7 demonstration."}
        draft = await technician.post("/api/maintenance", json=payload)
        assert draft.json()["draft"]["title"] == payload["title"] and not persisted_tickets(database)
        approved = await technician.post("/api/resume", json={"reply": "approve"})
        assert approved.json()["status"] == "ticket_created" and len(persisted_tickets(database)) == 1

        assert not (await login(observer, "observer", mode="live"))["can_write"]
        denied = await observer.post("/api/maintenance", json=payload)
        assert denied.status_code == 403
        from base64 import b64encode
        image = load_json(EXTRACTION / "images.json")[2]
        encoded = b64encode((DATA / image["image_path"]).read_bytes()).decode("ascii")
        visual = await observer.post("/api/ask", json={"question": FIGURE, "photo": encoded})
        assert visual.json()["photo_observation"] and photo_calls == ["groq"]

        await login(outsider, "other-team", mode="live")
        assert (await outsider.post("/api/ask", json={"question": ORANGE, "photo": encoded})).status_code == 403
        assert (await outsider.get("/api/citation", params={"ref": ref})).status_code == 403
        assert photo_calls == ["groq"]
        snapshot = (await technician.get("/api/metrics")).json()
        assert snapshot["requests"] >= 15 and snapshot["denied"] >= 5 and snapshot["p95_ms"] > 0
        await technician.post("/api/logout", json={})
        assert (await technician.get("/api/me")).status_code == 401

    reader = TelegramReader(factory("observer", passwords["observer"], provider="ollama", source=replay_source()), 42)
    message = {"from": {"id": 42}, "chat": {"type": "private", "id": 42}, "text": ORANGE}
    assert await reader.answer({"message": {**message, "from": {"id": 99}}}) is None
    assert await reader.answer({"message": {**message, "chat": {"type": "group", "id": 42}}}) is None
    assert "AL-04" in await reader.answer({"message": message})
    reply = await reader.answer({"message": {**message, "text": "AL-02"}})
    assert "AL-02 — Disque en pre-alerte" in reply and "SAN-MAN-001:p5:page_05_text" in reply

    return dict.fromkeys([
        "web_home_and_assets", "login_and_logout", "origin_and_host_checks",
        "clarification_and_citation", "protected_diagram", "mcp_history",
        "ticket_written_after_approval", "role_and_document_isolation",
        "bounded_photo_observation", "metadata_only_monitoring", "telegram_private_read_only",
    ], True)


async def main():
    with TemporaryDirectory(prefix="maintidoc-stage7-") as directory:
        checks = await verify(Path(directory))
    save_json(EVALUATION / "stage7_web_report.json", {
        "scope": "Local web, real MCP stdio, simulated photo/answer model and Telegram updates.",
        "checks": checks,
    })
    for check in checks:
        print(f"PASS {check}", flush=True)
    print(f"Passed {len(checks)} application checks.", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
