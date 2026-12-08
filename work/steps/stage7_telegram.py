"""Read-only, single-user Telegram client for the local MaintiDoc demo."""

import argparse
import asyncio
import re
from getpass import getpass

import httpx
from dotenv import dotenv_values

from .project import ROOT
from .stage5_session import sign_in


class TelegramReader:
    def __init__(self, session, user_id):
        self.session = session
        self.user_id = user_id
        self.awaiting_code = False

    async def answer(self, update):
        message = update.get("message", {})
        sender = message.get("from", {}).get("id")
        chat = message.get("chat", {})
        if sender != self.user_id or chat.get("type") != "private" or chat.get("id") != self.user_id:
            return None
        question = message.get("text", "").strip()
        if not question or len(question) > 2000:
            return "Envoyez une question textuelle de 2 000 caractères maximum."
        if question.startswith("/"):
            return "Posez une question sur le manuel SAN. Pour l’historique et les tickets, ouvrez l’application."
        if self.awaiting_code:
            result = await self.session.resume(question)
        else:
            result = await self.session.request({"operation": "manual", "question": question})
        self.awaiting_code = result["status"] == "needs_clarification"
        answer = result.get("answer", {})
        lines = [f"{claim['text']}\n{claim['source_id']}" for claim in answer.get("claims", [])]
        if answer.get("clarification_question"):
            lines.append(answer["clarification_question"])
        return "\n\n".join(lines)[:3500] if lines else "Aucune réponse documentée disponible."


async def poll(client, reader):
    offset = 0
    while True:
        response = await client.post("getUpdates", json={
            "offset": offset, "timeout": 20, "allowed_updates": ["message"],
        })
        data = response.raise_for_status().json()
        if not data.get("ok"):
            raise RuntimeError("Telegram rejected the polling request.")
        for update in data["result"]:
            reply = await reader.answer(update)
            if reply:
                sent = await client.post("sendMessage", json={
                    "chat_id": reader.user_id, "text": reply,
                })
                if not sent.raise_for_status().json().get("ok"):
                    raise RuntimeError("Telegram rejected the reply.")
            offset = update["update_id"] + 1


async def run(provider):
    settings = dotenv_values(ROOT / ".env", encoding="utf-8-sig", interpolate=False)
    token = (settings.get("TELEGRAM_BOT_TOKEN") or "").strip()
    user = (settings.get("TELEGRAM_USER_ID") or "").strip()
    if not re.fullmatch(r"[0-9]+:[A-Za-z0-9_-]{20,100}", token) or not re.fullmatch(r"[0-9]{1,19}", user):
        raise SystemExit("Set TELEGRAM_BOT_TOKEN and TELEGRAM_USER_ID in work/.env.")
    try:
        session = sign_in("observer", getpass("Local observer password: "), provider=provider)
        async with httpx.AsyncClient(base_url=f"https://api.telegram.org/bot{token}/",
                                    timeout=30, trust_env=False) as client:
            print("Telegram reader ready for the configured private user.")
            await poll(client, TelegramReader(session, int(user)))
    except (httpx.HTTPError, RuntimeError, PermissionError):
        raise SystemExit("Telegram is unavailable or the local login failed.") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("ollama", "groq"), default="ollama")
    args = parser.parse_args()
    try:
        asyncio.run(run(args.provider))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
