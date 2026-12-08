# MaintiDoc SAN

MaintiDoc answers questions about a fictional SAN manual with citations and
requires human approval before creating demo tickets. This version includes
the web app, the Telegram text reader, the notebooks for stages 0 through 7,
and the local Qdrant indexes.

## Start on Windows

Open PowerShell in the cloned repository and run:

```powershell
Set-Location -LiteralPath './work'
uv sync --locked
uv run --locked python -X utf8 -m steps.stage5_security enroll technician
uv run --locked python -X utf8 -m steps.stage7_app --port 8001
```

Open [MaintiDoc](http://127.0.0.1:8001), sign in as `technician`, and choose
**Exemples enregistrés**. Ask which figure shows the two independent Fibre
Channel paths. The expected answer is FIG-02 on page 3.

Copy `work/.env.example` to `work/.env` locally to configure Groq or Telegram.
Create demo accounts in your own checkout and keep the environment file local.

See the [project guide](work/README.md) for the stages and the
[deployment guide](work/STAGE_7.md) for live search, Docker, and Telegram.
The professor's starter files and earlier experiments stay in the original
local project.
