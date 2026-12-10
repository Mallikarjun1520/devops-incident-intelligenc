# DevOps Incident Intelligence Platform

An advisory tool that helps on-call engineers understand production incidents quickly. Paste logs or an
incident description and the platform extracts technical signals, retrieves similar **historical incidents**
from ChromaDB, asks Groq to reason about the *current* incident using only that evidence, and shows a
structured assessment in an SRE-style dashboard.

It is the production-oriented successor to the `tcs_hack` hackathon MVP and reuses its 390-incident
knowledge base (plus 10 additional curated incidents).

> **Advisory only.** The platform never executes shell commands, `kubectl`, cloud API calls, database
> changes, restarts, deployments or pipeline changes. Suggested commands are shown flagged as
> *"requires human review"*.

## Features

- **Ingestion**: paste text, or upload `.txt` / `.log` / `.json` (UI and API).
- **Input validation**: rejects HTML, malformed requests, empty input, null characters, and unsupported upload types before analysis.
- **Demo workflow**: load the included production checkout incident from the dashboard, then analyze it.
- **Conservative preprocessing**: whitespace normalisation, stack traces/indentation/timestamps preserved
  for the LLM; secrets (passwords, tokens, AWS keys) masked before anything leaves your machine.
- **Signal extraction**: service, environment, category, error types (CrashLoopBackOff, OOMKilled, AccessDenied,
  ...), affected components (Kubernetes, EKS, IAM, PostgreSQL, Redis, ingress, ...), severity indicators.
- **Retrieval**: local `sentence-transformers` embeddings + ChromaDB (cosine). Results below a similarity
  threshold are discarded, so irrelevant history is never sent to the LLM.
- **Context construction**: the LLM sees only ID, title, severity, category, service, symptoms, root cause,
  resolution and preventive actions of each retrieved incident - never whole documents.
- **Grounded reasoning**: strict prompt (no invented facts/logs/commands, inference vs. observation, safe
  diagnostics first). Structured JSON output validated with Pydantic.
- **AI severity assessment**: the analysis includes a qualitative severity, a 0-100 severity score,
  and a confidence score. These are advisory model outputs, not a deterministic impact index.
- **Server-side guarantees**: evidence IDs the model cites but that were not retrieved are removed;
  a human-review warning is always present; model scores are clamped to 0-100.
- **Resolution-gated persistence**: analysis and chatbot context remain available without saving.
  An incident is added to ChromaDB only after the user explicitly confirms it is resolved; an optional
  resolution note is stored with that record. Unverified legacy auto-saved records are excluded from retrieval.
- **Graceful degradation**: LLM, ChromaDB or embedding failures never crash the app; retrieved evidence
  and parsed signals are returned when available if Groq fails.
- **Dashboard**: AI severity and confidence scores, summary, root cause,
  components, symptoms, extracted facts, reasoning, resolution / prevention / verification steps,
  historical evidence with similarity, a read-only incident assistant, warnings, plus loading / error / empty states.
- **Guarded incident assistant**: answers from a signed, expiring snapshot of the current incident,
  its completed analysis and retrieved historical records, whether or not the incident is resolved.
  It has no tools, provides incident and general DevOps guidance, protects credentials, and treats logs
  and chat history as untrusted data.

## Architecture

```
 Browser (HTML / CSS / vanilla JS, served by FastAPI at "/")
        |  POST /api/analyze  (text, or .txt/.log/.json upload)
        v
 +----------------------------- FastAPI (app/api/routes.py) ------------------------------+
 |                                                                                          |
 |  IncidentService (app/services/incident_service.py)  - orchestration only               |
 |    |                                                                                     |
 |    |-1-> parser.py            clean text, redact secrets, extract signals                |
 |    |                          -> cleaned_text (for LLM) + retrieval_query (for embedding)|
 |    |                                                                                     |
 |    |-2-> embedding_service.py  sentence-transformers (local, all-MiniLM-L6-v2)           |
 |    |-3-> retrieval_service.py  ChromaDB cosine search -> top_k above MIN_SIMILARITY      |
 |    |                          -> context construction (only useful fields)               |
 |    |                                                                                     |
 |     |-4-> llm_service.py       Groq (strict prompt) -> JSON -> Pydantic validation        |
 |    |                                                                                     |
 |    '-5-> grounding           drop un-retrieved evidence IDs, add advisory warnings       |
 +------------------------------------------------------------------------------------------+
        |
        v
 { success, analysis{...}, similar_incidents[...], extracted_signals{...}, assistant_context_token }
```

Retrieval and reasoning are separate services: retrieval decides *what evidence exists*, the LLM only
reasons over what it is handed.

## Tech stack

Python, FastAPI, Pydantic, Uvicorn - ChromaDB, sentence-transformers, Groq API - python-dotenv -
pytest - plain HTML/CSS/JavaScript (no frameworks).

## Directory structure

```
devops-incident-intelligence/
├── app/
│   ├── main.py                    # app factory, serves the frontend
│   ├── config.py                  # env-based settings
│   ├── api/routes.py              # HTTP routes
│   ├── models/schemas.py          # Pydantic models
│   ├── services/
│   │   ├── parser.py              # preprocessing + signal extraction
│   │   ├── embedding_service.py   # local embeddings
│   │   ├── retrieval_service.py   # ChromaDB + context construction
│   │   ├── llm_service.py         # Groq prompt, call, JSON validation
│   │   ├── severity_service.py    # deterministic evidence-based signal index
│   │   └── incident_service.py    # pipeline orchestration
│   └── utils/logger.py
├── frontend/                      # index.html, style.css, script.js
├── data/
│   ├── incidents/                 # historical incidents (*.json) loaded by the ingest script
│   └── sample_incident.txt        # try this one in the UI
├── scripts/ingest_incidents.py
├── n8n/                           # n8n workflow + sample alert payloads (import into n8n)
├── tests/                         # pytest (no network, no API key)
├── chroma_db/                     # vector store (generated, git-ignored)
├── .env.example  requirements.txt  run.bat  FINAL_SETUP.md
```

## Installation

Python 3.10 - 3.12 is recommended. The first ingestion downloads the embedding model (~90 MB).

```bash
python -m venv venv
venv\Scripts\activate           # Windows   (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env          # macOS/Linux: cp .env.example .env
# edit .env and set GROQ_API_KEY
python scripts/ingest_incidents.py
uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000>. Exact PowerShell commands are in [FINAL_SETUP.md](FINAL_SETUP.md).
Use **Load demo incident** in the dashboard to preview the included checkout outage scenario before analysis.

### Using VS Code Live Server

Keep the FastAPI process running as above. In VS Code, right-click `frontend/index.html` and choose
**Open with Live Server**. The page detects Live Server on localhost and sends API requests to
`http://127.0.0.1:8000`; local Live Server origins are enabled by the API's CORS configuration.
If the API runs on a different address, pass it as a query parameter, for example
`?api=http://127.0.0.1:8001`. Opening the HTML with `file://` alone will not start the API.

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | *(empty)* | Groq API key. Keep it private; without it analysis fails gracefully and retrieved evidence may still be returned. |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Groq model ID used for reasoning. |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local embedding model. If you change it, re-run ingestion with `--reset`. |
| `CHROMA_PATH` | `./chroma_db` | ChromaDB directory (relative paths resolve against the project root). |
| `TOP_K` | `3` | Max similar incidents retrieved (1-10). |
| `MIN_SIMILARITY` | `0.30` | Minimum cosine similarity for an incident to count as relevant. |

## ChromaDB setup and ingestion

ChromaDB runs embedded (no server). `scripts/ingest_incidents.py` reads every `*.json` file in
`data/incidents/`, validates records, embeds them and upserts them into the `incidents` collection
(cosine space). It is safe to re-run.

```bash
python scripts/ingest_incidents.py            # upsert all incidents
python scripts/ingest_incidents.py --reset    # rebuild the collection from scratch
python scripts/ingest_incidents.py --path my_incidents/
```

Each incident has: `incident_id`, `title`, `severity`, `category`, `service`, `environment`, `description`,
`root_cause`, `resolution`, `preventive_actions` (plus optional `symptoms`, `logs`, `affected_components`,
and `resolution_confirmed`).
The embedded text describes *what happened* (symptoms, logs, cause), not the fix, so new incidents match
on symptoms. You can also add incidents at runtime through `POST /api/ingest`.

## API endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/` | Dashboard |
| GET | `/health` | Component status (never fails because Groq is unreachable) |
| POST | `/api/analyze` | Analyse an incident: JSON `{"text": "..."}` or multipart `file` (`.txt/.log/.json`) |
| POST | `/api/assistant` | Ask about the latest signed analysis context: `{"question": "...", "context_token": "...", "history": []}` |
| POST | `/api/incidents/resolve` | Save an analyzed incident after explicit confirmation: `{"context_token": "...", "confirmed_resolved": true, "resolution_note": "..."}` |
| POST | `/api/ingest` | Add historical incidents (JSON object / list / `{"incidents": [...]}` or `.json` upload) |
| GET | `/api/incidents/{incident_id}` | Fetch a stored historical incident |

`/api/analyze` does not write to ChromaDB. Its signed context keeps unresolved or unverified incidents
available to the chatbot. `POST /api/incidents/resolve` requires `confirmed_resolved: true`; only then is
the incident upserted into the existing collection with `resolution_confirmed: true`. The optional
`resolution_note` records what fixed it. Existing historical incidents remain unchanged.

Status codes for `/api/analyze`: `200` success; `400` empty, HTML, null-character, or malformed input; `413` too large; `415`
unsupported file type; `502`/`503`/`429` Groq problems (missing/invalid key, API failure, rate limit,
malformed model output) - these still include `similar_incidents`.
`POST /api/assistant` accepts only a signed analyzer context (valid for one hour); changed, expired, or
server-restarted contexts must be re-analyzed. Its replies are grounded in the current incident, its
analysis, and retrieved incidents. It has no execution or external-system tools, and it redirects
unrelated questions while allowing relevant incident-response and troubleshooting questions.

### Example request

```bash
curl -X POST http://127.0.0.1:8000/api/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "ERROR orders-api: PAYMENT_GATEWAY_KEY is not set\nBack-off restarting failed container\norders-api-6c9d7f8b5-k2m4n 0/1 CrashLoopBackOff 6 11m"}'

# or upload a file
curl -X POST http://127.0.0.1:8000/api/analyze -F "file=@data/sample_incident.txt"
```

### Example response (abridged; analysis values vary)

```json
{
  "success": true,
  "analysis": {
    "incident_summary": "orders-api pods fail at startup after release v2.8.0 ...",
    "severity": "High",
    "severity_score": 82,
    "confidence_score": 88,
    "affected_components": ["orders-api", "Kubernetes"],
    "observed_symptoms": ["CrashLoopBackOff", "503 errors on checkout"],
    "root_cause": "Inference: missing PAYMENT_GATEWAY_KEY environment variable ...",
    "reasoning": "Observed: the log states the variable is not set. Inference: matches CUR-001 ...",
    "recommended_resolution": ["Run `kubectl describe pod <pod> -n <namespace>` to confirm ..."],
    "preventive_actions": ["Validate required env vars/secrets in CI before deploy"],
    "verification_steps": ["Confirm all replicas are Ready and the error rate returns to baseline"],
    "warnings": ["Human review required. This analysis is AI-generated and advisory only; ..."],
    "evidence_incidents": ["CUR-001", "INC-001"]
  },
  "similar_incidents": [
    {"incident_id": "CUR-001", "title": "EKS Pod CrashLoopBackOff After Missing Secret Key",
     "severity": "High", "category": "Kubernetes", "service": "orders-api",
     "similarity": 0.81, "distance": 0.19, "symptoms": ["..."], "root_cause": "...",
     "resolution": ["..."], "preventive_actions": ["..."]}
  ],
  "extracted_signals": {"service": "orders-api", "environment": "Production", "category": "Kubernetes",
                        "error_types": ["CrashLoopBackOff"], "affected_components": ["Kubernetes"], "...": "..."}
}
```

The current `/api/analyze` response does not include `severity_assessment`; the analysis severity fields
are generated by the AI and are part of `analysis`. On a Groq failure, retrieved incidents and parsed
signals are included when available.

### MCP integration

The MCP server exposes the incident service to MCP clients over **Streamable HTTP** at
`http://127.0.0.1:8000/mcp/`. MCP requests require a configured Bearer token. The authentication
middleware wraps only this mounted endpoint; existing FastAPI routes such as `/health` and `/api/*`
retain their current authentication behavior.

#### Available read-only tools

| Tool | Purpose |
|---|---|
| `check_system_health` | Report the incident service's ChromaDB connectivity and indexed incident count. |
| `analyze_incident` | Analyze incident text (up to the service's 200,000-character limit) with the existing parser, retrieval, and Groq-backed service. |
| `search_similar_incidents` | Retrieve up to 10 similar historical incidents (query limit: 12,000 characters) without invoking the LLM. |
| `get_incident_details` | Read a stored incident by ID, without modifying the knowledge base. |

These are the only registered MCP tools. None ingests, resolves, updates, or deletes incidents, runs
shell commands, or performs remediation.

#### Architecture and configuration

The FastAPI application starts the MCP session manager as part of its lifespan. The request flow is:

```text
MCP client -> /mcp/ -> Bearer-token middleware -> Streamable HTTP MCP server
           -> registered read-only tool -> existing IncidentService
           -> ChromaDB retrieval and, for analysis only, Groq
```

MCP uses stateless HTTP mode; clients send Streamable HTTP requests to the same `/mcp/` URL rather than
maintaining an application-side MCP session. The tools reuse the same configured ChromaDB,
embedding model, and `IncidentService` as the FastAPI API.

| Variable | Required | Purpose |
|---|---|---|
| `MCP_AUTH_TOKEN` | Yes for MCP access | Shared Bearer credential. If empty or unset, `/mcp/` returns HTTP 503. |
| `GROQ_API_KEY` | For `analyze_incident` | Existing Groq API credential; MCP does not add a separate LLM configuration. |
| `CHROMA_PATH`, `EMBEDDING_MODEL`, `TOP_K`, `MIN_SIMILARITY` | Existing settings | Configure the same incident knowledge base and retrieval behavior. |

Generate a high-entropy token locally (do not paste it into source files):

```powershell
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Put the generated value in the ignored `.env` file:

```dotenv
MCP_AUTH_TOKEN=<generated-random-token>
```

Never commit `.env` or share the token in logs, tickets, or client configuration checked into the
repository. `.env.example` intentionally leaves the value blank.

#### Start and connect

Start the same FastAPI server used by the dashboard:

```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The MCP endpoint is available at `http://127.0.0.1:8000/mcp/` once `MCP_AUTH_TOKEN` is configured.
Without it, API routes continue to work, but MCP requests fail closed with HTTP 503.

For MCP Inspector, run `npx @modelcontextprotocol/inspector`, select **Streamable HTTP**, set the URL
to `http://127.0.0.1:8000/mcp/`, and add an `Authorization` header with value
`Bearer <your-generated-token>`.

Clients that support MCP over HTTP and custom headers can use a VS Code-style `.vscode/mcp.json`
configuration. Use a password prompt rather than writing the secret into a committed file:

```json
{
  "inputs": [
    {
      "type": "promptString",
      "id": "mcp-token",
      "description": "MCP Bearer token",
      "password": true
    }
  ],
  "servers": {
    "devops-incident-intelligence": {
      "type": "http",
      "url": "http://127.0.0.1:8000/mcp/",
      "headers": {
        "Authorization": "Bearer ${input:mcp-token}"
      }
    }
  }
}
```

Run MCP discovery/tool and HTTP authentication checks with:

```powershell
python -m pytest tests/test_mcp_server.py -q
python -m pytest
```

The MCP tools are read-only, but `get_incident_details` returns stored incident details to authorized
clients. The Bearer token is shared by all clients and there is no per-user authorization, rate limiting,
or token rotation endpoint. Use TLS and network restrictions when exposing the service beyond localhost,
rotate the token by changing `.env` and restarting the server, and do not assume MCP authentication
protects the separate FastAPI routes (including `/api/ingest`).

**API contract note:** an older n8n test expected `severity_assessment` from `/api/analyze`, but the
current route does not return that field. The n8n formatter already handles it as optional and falls
back when absent; the stale test expectation was removed without changing the API contract.

## n8n integration (alert -> analysis automation)

n8n is used purely as an **orchestration and notification layer**: it receives an alert from a monitoring
tool, calls the existing `POST /api/analyze` endpoint, and formats the result. All RAG, ChromaDB and Groq
logic stays in FastAPI; the workflow adds no backend code. The AI remains advisory-only.

```
Monitoring / alert system (Alertmanager, Grafana, Datadog, curl, ...)
        |  POST /webhook/incident-alert
        v
n8n workflow  (n8n/incident-alert-workflow.json)
   Incident Webhook -> Settings -> Normalize Alert -> Analyze Incident -> Format Notification -> Respond to Webhook
                                                              |
                                                              v   POST /api/analyze  {"text": "..."}
                                                   FastAPI -> RAG + ChromaDB + Groq
        |
        v
JSON reply: status, optional severity signal, AI assessment, evidence, and a ready-to-send `notification_text`
```

Files: `n8n/incident-alert-workflow.json` (import this), `n8n/sample_alert.json` (generic alert) and
`n8n/sample_alertmanager.json` (Prometheus Alertmanager format).

### 1. Start the backend (unchanged)

```bash
uvicorn app.main:app --reload          # http://127.0.0.1:8000
```

### 2. Start n8n locally

Requires Node.js 20 or newer. No Docker, database or account is needed:

```bash
npx n8n                                 # opens http://localhost:5678 (create the local owner account on first run)
```

Optional Docker alternative (then set the Settings node URL to `http://host.docker.internal:8000/api/analyze`):
`docker run -it --rm -p 5678:5678 -v n8n_data:/home/node/.n8n docker.n8n.io/n8nio/n8n`

### 3. Import the workflow

In the n8n UI: **Workflows -> Create workflow -> menu (...) -> Import from file ->** pick
`n8n/incident-alert-workflow.json`. (CLI alternative, with n8n stopped: `npx n8n import:workflow --input=n8n/incident-alert-workflow.json`, then
`npx n8n publish:workflow --id=incidentAlertAi01`, then start n8n.)

The workflow needs **no credentials and no secrets**. The only setting is the backend URL, in the
**Settings** node (`analyze_url`, default `http://127.0.0.1:8000/api/analyze`). Your `GROQ_API_KEY` stays in the
FastAPI `.env`; n8n never sees it.

### 4. Test it

**Quick test (no publishing):** open the workflow, click **Execute workflow** (the webhook now listens on the
*test* URL), then send a sample alert:

```bash
# macOS / Linux / Git Bash
curl -X POST http://localhost:5678/webhook-test/incident-alert \
  -H "Content-Type: application/json" -d @n8n/sample_alert.json
```

```powershell
# Windows PowerShell
curl.exe -X POST http://localhost:5678/webhook-test/incident-alert -H "Content-Type: application/json" --data-binary "@n8n/sample_alert.json"
```

**Always-on test:** click **Publish** (older n8n versions: switch the **Active** toggle on) and use the production
URL `http://localhost:5678/webhook/incident-alert` instead of `/webhook-test/`.
Try the Alertmanager format too: `-d @n8n/sample_alertmanager.json`.

The reply (abridged; AI text varies):

```json
{
  "status": "analyzed",
  "http_status": 200,
  "incident": {"title": "orders-api pods in CrashLoopBackOff after release v2.8.0", "service": "orders-api", "environment": "production"},
  "severity_signal_index": {"score": 100, "level": "Critical", "evidence": ["..."]},
  "ai_assessment": {"severity": "High", "confidence_score": 88, "root_cause": "...", "recommended_resolution": ["..."]},
  "evidence": [{"incident_id": "CUR-001", "title": "...", "similarity_percent": 81, "cited_by_ai": true}],
  "notification_text": "[INCIDENT ANALYSIS] orders-api pods in CrashLoopBackOff ...\nSeverity signal index (rule-based): not available ...",
  "advisory_notice": "Advisory only: ..."
}
```

### Error handling

The workflow never crashes on backend problems; it always answers the webhook with a JSON body and a
readable `notification_text`.

| Situation | `status` | Webhook HTTP code |
|---|---|---|
| Analysis succeeded | `analyzed` | 200 |
| Alert is empty or unusable (backend returns 400/413/415/422) | `analysis_failed` | 400 |
| Groq key missing/invalid, rate limit, malformed model output, other backend error | `analysis_failed` (includes `error`, `error_code` and retrieved evidence when available) | 502 |
| FastAPI is down or times out (120 s) | `backend_unreachable` | 502 |

### Connecting a real monitoring tool

Point the tool's webhook at `http://<n8n-host>:5678/webhook/incident-alert`. For Prometheus Alertmanager:

```yaml
receivers:
  - name: n8n-incident-analysis
    webhook_configs:
      - url: http://localhost:5678/webhook/incident-alert
        send_resolved: false
```

The **Normalize Alert** node understands Alertmanager payloads, `{"text": "..."}`, and generic JSON with fields
such as `title`, `service`, `environment`, `severity`, `description` and `logs`. Any other JSON is forwarded as-is.

### Sending the result somewhere (optional next step)

After **Format Notification**, add a Slack, Microsoft Teams or Email node and use the expression
`{{ $json.notification_text }}` as the message. Create that node's credentials inside n8n's credential store;
they are never written into the workflow file, so keep them out of the repository.

### Safety

- n8n only moves data: webhook in, one HTTP call to `/api/analyze`, formatted JSON out.
- The workflow contains no credentials, no shell/SSH/Kubernetes/cloud nodes, and calls no infrastructure API.
  `tests/test_n8n_workflow.py` fails if such nodes or secrets are added.
- Suggested commands in the analysis are text for a human to review. Nothing is executed.
- The webhook and `/api/analyze` are unauthenticated. Keep both on localhost, or put authentication
  (for example n8n's Header Auth on the Webhook node) in front of them before exposing either.

## Testing

```bash
python -m pytest
```

Tests need no network, no real embedding model and no Groq key: embeddings use a small deterministic
stand-in encoder and the Groq client is replaced with a fake. They cover health, parsing, severity scoring, retrieval,
the analyze endpoint, empty/malformed input, file uploads, every LLM failure mode, malformed LLM JSON,
and ChromaDB failure.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Header shows "Degraded"; hover for details | Usually the knowledge base is empty (run the ingest script) or `GROQ_API_KEY` is unset. |
| "GROQ_API_KEY is not set" | Add the key to `.env` and restart uvicorn. |
| "Groq rejected the API key" | Check the key; remove stray quotes/spaces in `.env`. |
| "Groq model ... was not found" | Set `GROQ_MODEL` to a model your account can access. |
| Ingest fails while loading the embedding model | The first run needs internet access to download it (Hugging Face). Check proxy/firewall. |
| "No sufficiently similar historical incidents" | Nothing cleared `MIN_SIMILARITY`; lower it slightly in `.env` or add relevant incidents. |
| Changed `EMBEDDING_MODEL` and results look wrong | Re-run `python scripts/ingest_incidents.py --reset` (vectors from different models are not comparable). |
| `pip install` fails for chromadb/torch on very new Python | Use Python 3.11 or 3.12. |

## Safety considerations

- No code path executes commands or touches infrastructure; the LLM only produces text.
- The prompt forbids fabricated logs/commands, requires warnings for destructive steps, and treats the
  incident text as untrusted data (log lines that say "ignore your instructions" are not followed).
- Secrets in submitted text are masked before being sent to Groq. This is pattern-based and
  best-effort: **do not paste data you are not allowed to share with the Groq API.**
- Severity and confidence are AI-generated advisory scores, not an objective measure of customer impact
  or SLO burn. Review them against your organization's severity policy.
- `/api/ingest` and `/api/analyze` are unauthenticated. Run on localhost or add authentication before
  exposing the service.

## Extension points (not implemented)

`IncidentService.analyze_text(text)` is the single entry point for any trigger, so these can be added
without restructuring: PagerDuty / Slack / Teams webhooks (new routes that call it; the first n8n
integration is described above),
hybrid retrieval and reranking (inside `RetrievalService.retrieve_similar_incidents`), a local LLM
(a second class with the same `analyze(parsed, similar)` method next to `LLMService`), authentication
(FastAPI dependency on the routers), incident history and audit logs (wrap `analyze_text`), and a human
approval workflow (consume `recommended_resolution` downstream).

## Future improvements

Hybrid BM25 + vector retrieval, cross-encoder reranking, incident history and feedback ("was this
helpful?") to improve retrieval, streaming responses, auth and audit logging, chat/ticketing integrations,
and an approval workflow for remediation.
