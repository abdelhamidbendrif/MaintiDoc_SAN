# MaintiDoc SAN

MaintiDoc answers questions about the professor's fictional SAN manual. The maintenance demo reads equipment history and open tickets from a local SQLite database. Creating a demo ticket requires a human to approve the draft.

## Project layout

~~~text
work/
├── steps/           Python implementation, organized by stage
├── notebooks/       One short notebook per stage
├── data/            Original PDF, extracted sources, Qdrant and demo records
├── .env             Local Groq key
├── pyproject.toml
└── uv.lock
~~~

## Where to start

| Stage | Notebook | Python |
| --- | --- | --- |
| 0 · Extract the manual | [Stage 0](notebooks/Stage_0_Baseline.ipynb) | [stage0_baseline.py](steps/stage0_baseline.py) |
| 1 · Persistent vectors | [Stage 1](notebooks/Stage_1_Vector_Storage.ipynb) | [stage1_vector_storage.py](steps/stage1_vector_storage.py) |
| 2 · Retrieval and citations | [Stage 2](notebooks/Stage_2_Retrieval.ipynb) | [stage2_retrieval.py](steps/stage2_retrieval.py) |
| 3 · Agent and clarification | [Stage 3](notebooks/Stage_3_Agent_Orchestration.ipynb) | [stage3_agent.py](steps/stage3_agent.py) |
| 4 · MCP and approval | [Stage 4](notebooks/Stage_4_MCP.ipynb) | [stage4_agent.py](steps/stage4_agent.py), [stage4_mcp.py](steps/stage4_mcp.py) |
| 5 · Security and governance | [Stage 5](notebooks/Stage_5_Security.ipynb) | [stage5_security.py](steps/stage5_security.py), [stage5_session.py](steps/stage5_session.py) |
| 6 · Evaluation and reranker adaptation | [Stage 6](notebooks/Stage_6_Evaluation.ipynb) | [stage6_evaluation.py](steps/stage6_evaluation.py), [stage6_reranker.py](steps/stage6_reranker.py) |
| 7 · Web demo and deployment | [Stage 7](notebooks/Stage_7_Deployment.ipynb) | [stage7_app.py](steps/stage7_app.py), [Stage 7 guide](STAGE_7.md) |

The professor's starter notebook and earlier experiments are in [reference](../reference/). The working Stage 0 notebook covers extraction. Compare the raw and reranked multimodal results in Stage 2.

## Setup

From the project root, run the following in PowerShell.

~~~powershell
Set-Location -LiteralPath 'work'
uv sync --locked
~~~

In VS Code, select the Python kernel at work/.venv/Scripts/python.exe. Start with the notebook for the stage you want to follow.

| Provider | Setup |
| --- | --- |
| ollama | Start the local Ollama app and verify that ollama list shows qwen3-vl:2b-instruct. |
| groq | Save GROQ_API_KEY in work/.env. The API receives the question, selected excerpts and a diagram when used. |

## Run

The following command answers the controller question using saved retrieval results.

~~~powershell
uv run --locked python -X utf8 -m steps.stage3_agent ask --replay --provider ollama "Quels contrôleurs possède le SAN-LAB 2000 ?"
~~~

Use --provider groq to try the hosted model. Omit --replay for a fresh search. In the Stage 4 notebook, run section 1 then section 5 for the same comparison; use sections 2–4 to try the MCP ticket workflow.

## Test

~~~powershell
uv run --locked python -X utf8 -m steps.stage1_vector_storage inspect
uv run --locked python -X utf8 -m steps.stage3_agent replay
uv run --locked python -X utf8 -m steps.stage4_demo
uv run --locked python -X utf8 -m steps.stage5_demo
~~~

The storage check expects 18 text and table points and 5 diagram points. The MCP and security checks use temporary fictional databases. Stage 5 saves its checks in data/maintidoc_san_extraction/evaluation/stage5_security_report.json. Read the quote alongside the generated answer to check whether it supports the claim.

## Use a signed-in account

From work, register a local demo account and enter its password twice.

~~~powershell
uv run --locked python -X utf8 -m steps.stage5_security enroll observer
~~~

Start Stage 5, run the setup cell, and sign in in section 3. Pick observer for read-only SAN-LAB-2000 access, technician for the same equipment with ticket writes after approval, or other-team for the SAN-LAB-3000 maintenance team. Register each selected account once.

Stage 5 applies role checks before search and when opening citations. The model receives selected evidence as data and has no maintenance tools. The local audit stores time, identity, operation and outcome. Password hashes and the audit live in local SQLite. The Groq key stays in the ignored .env file and is sent as the authorization header for Groq.

The notebook demo assumes a trusted local OS account and trusted project files. Stages 0–4 are developer demos. Security checks exercise specific scenarios with fictional fixtures and a simulated provider response.

## Evaluate the reranker

From work, run the benchmark and answer comparison after Stage 2 has saved its text and image results.

~~~powershell
uv run --locked python -X utf8 -m steps.stage6_evaluation benchmark
uv run --locked python -X utf8 -m steps.stage6_evaluation answers --provider ollama
uv run --locked python -X utf8 -m steps.stage6_evaluation review
~~~

[Relevance judgments](data/stage6_judgments.json) cover 38 French, English and Arabic queries. The train, validation and test labels belong to different pages of the same manual. The small pairwise model adjusts four scoring weights on CPU. The benchmark compares dense-only, original and adapted retrieval on the same held-out test candidates. Stage 2 and the live assistant continue to use the original ranking.

The reports in data/maintidoc_san_extraction/evaluation show Recall@5, nDCG@5, MRR@10, changing ranks, visual retrieval and saved MCP/security regressions. Answer comparison reuses the nine Stage 2 regression questions and their saved six-candidate pools. Author review is linked to the exact answer text and citations. A changed answer becomes unreviewed. The pilot covers one fictional manual, so the results do not estimate performance on new equipment families.

## Build the indexes from the PDF

For a fresh copy without indexes, use these commands after installing the dependencies. The first model load can download BGE-M3 and CLIP. Visual retrieval uses Windows OCR with the French language pack.

~~~powershell
uv run --locked python -X utf8 -m steps.stage0_baseline
uv run --locked python -X utf8 -m steps.stage1_vector_storage build
uv run --locked python -X utf8 -m steps.stage2_retrieval text
uv run --locked python -X utf8 -m steps.stage2_retrieval images
uv run --locked python -X utf8 -m steps.stage2_retrieval evaluate --provider ollama
~~~

Stage 1 reuses a stored index when its manifests match the current manual and models. The Stage 2 text and images commands regenerate the saved hits used by the quick demos.
