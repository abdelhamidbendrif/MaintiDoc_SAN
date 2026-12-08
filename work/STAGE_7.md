# Stage 7 · Run and present MaintiDoc

The web app uses the Stage 5 sign-in and permissions, the Stage 3 documentary agent and the Stage 4 MCP tools. The browser shows the selected provider, sources, clarification requests and exact ticket drafts. The Python service keeps the credentials and documents behind its local API.

## Run on Windows

Open PowerShell in work and run the following commands.

~~~powershell
uv sync --locked
uv run --locked python -X utf8 -m steps.stage5_security enroll technician
uv run --locked python -X utf8 -m steps.stage7_app
~~~

Skip enrollment if the account already exists. Enter a password of at least 15 characters when enrolling. Open http://127.0.0.1:8000 and sign in.

Choose Ollama after starting the local Ollama app. For Groq, set GROQ_API_KEY in the existing work/.env file as one assignment on a single line. The .env.example file lists supported variable names.

Use saved examples for a quick demo, or sign in with live retrieval for a new question or photo. A photo produces a short observation used for visual search. Read it as an observation and consult the retrieved reference before drawing conclusions. For Groq, the resized image goes to the selected provider. Live visual document retrieval on Windows requires the French Windows OCR package.

## Present the demo

1. Sign in as technician and ask the example about two Fibre Channel paths. Open its citation and FIG-02.
2. Ask about an orange indicator. When asked for the displayed code, enter AL-04.
3. Open Maintenance and read the history and open tickets for SAN-LAB-2000.
4. Prepare a fictional draft. Show its title and description before deciding to approve or reject.
5. Sign out and sign in with an enrolled observer to show read-only access.
6. Show the aggregate request counts and p95 API latency. Open the Stage 6 notebook to explain the measured reranker results and the limits of the one-manual benchmark.

## Test locally

~~~powershell
uv run --locked python -X utf8 -m steps.stage7_demo
~~~

The tests use temporary identities and fictional tickets, real local MCP calls, and simulated model and Telegram responses. They save a report under data/maintidoc_san_extraction/evaluation. API logs keep action names, status codes and durations. The activity panel shows a p95 over the latest 256 API requests.

## Docker Compose

Start Docker Desktop and run the following from work. Compose uses .env.example for interpolation. The app mounts the existing .env as a separate local read-only file and reads it at runtime.

~~~powershell
docker compose --env-file .env.example up --build -d app
docker compose --env-file .env.example exec app python -m steps.stage5_security enroll technician
~~~

Open http://127.0.0.1:8000. The Compose image is a low-memory demo with saved Stage 2 retrieval results and working sign-in, citations and maintenance. Use the Windows run command for live retrieval and uploads. The container uses Groq or the Ollama service on the Docker Desktop host at host.docker.internal:11434 when reachable.

The app binds only to the loopback interface. The state volume stores the local demo accounts and tickets. Stop the local demo with the following command.

~~~powershell
docker compose --env-file .env.example down
~~~

## MLflow experiment tracking

~~~powershell
docker compose --env-file .env.example --profile tracking up -d mlflow
uv run --locked python -X utf8 -m steps.stage7_tracking
~~~

Open http://127.0.0.1:5000 and select the MaintiDoc SAN experiment. The exporter logs three Stage 6 rankings, their metrics and version identifiers. It sends aggregate benchmark values to local MLflow. Stop MLflow with docker compose --env-file .env.example --profile tracking down.

## Optional Telegram reader

Register the observer account on Windows. Configure TELEGRAM_BOT_TOKEN and TELEGRAM_USER_ID in work/.env. Use the numeric ID of the private Telegram user who may talk to this bot. Start the reader from work.

~~~powershell
uv run --locked python -X utf8 -m steps.stage7_telegram
~~~

The reader prompts for the local observer password. It replies to documentary questions from the configured private account. Replies go through Telegram. The maintenance and ticket workflow runs in the authenticated web app.

## Scope

This is a local educational deployment for a trusted project directory. Web sessions expire after one hour and active sessions are cleared when the app restarts. The corpus and tickets are fictional. The assistant supports documentary work and leaves equipment operations to authorized personnel.
