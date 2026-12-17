# LLM-powered Security Intent Translation And Deployment Agent

This repository contains an Intent-based Security System that translates natural-language security requirements into Linux operations. An LLM interprets what the user wants, converts into a structured representation called Intent Representation Models (IRMs), and then an execution layer perform the actual permission changes.

---

## Overview

Configuring host-level access control from high-level requirements is time consuming. Administrators must map phrases such as “allow Alice to read this file” or “deny write for the devs group” into the correct combination of POSIX permission bits, ownership, and ACL entries. Manual translation is also error-prone. IBSS addresses these issues. The system takes a workflow as below:

1. The user submits a security requirement in natural language.
2. The system clarifies ambiguous requests and checks whether the intent is already satisfied or unsatisfiable.
3. An LLM-assisted pipeline decomposes the intent, generates tasks, maps them to tools, and generate a structured **IRM**.
4. Deterministic validation checks the IRM structure, tools, and path.
5. After user approval, `TaskDeploymentModule` executes the associated tasks.

Session workflow state is held in memory; intent graphs are stored in Neo4j  while reasoning logs and execution records are stored in MongoDB. ChromaDB provides RAG context (tool documentation, few-shot examples, and policies).

---



## Key Features

- Natural-language security intent input
- LLM-assisted clarification, decomposition, task generation, and tool mapping
- Structured Intent Representation Model (Pydantic v2, [`models/irm.py`](models/irm.py))
- Multi-provider LLM support: Gemini (default), OpenAI, Anthropic, Ollama
- Path sandbox enforcement (`ALLOWED_PATHS`, `SANDBOX_ROOT`)
- User approval of generated IRM before deployment
- Rollback tasks on execution failure; deletion with rollback of successful primary tasks
- Audit, reasoning, and execution logs (MongoDB)
- Intent graph persistence (Neo4j)
- RAG over tool docs and policies (ChromaDB)

---



## How It Works

```text
┌──────────────────────────────┐
│ Natural-Language Intent      │
│ "Deny write for devs on …"   │
└──────────────┬───────────────┘
               │  POST /api/intents/start/
               ▼
┌──────────────────────────────┐
│ IntentProcessingModule       │
│ clarify_intent()             │
│ (readiness / satisfaction)   │
└──────────────┬───────────────┘
               │  if ambiguous → POST /api/intents/{id}/clarify/
               ▼
┌──────────────────────────────┐
│ LLM Pipeline                 │
│ decompose → tasks → map_tools│
│ → generate_irm()             │
└──────────────┬───────────────┘
               ▼
┌──────────────────────────────┐
│ validate_execution_plan()    │
└──────────────┬───────────────┘
               │  POST /api/intents/{id}/approve-irm/
               ▼
┌──────────────────────────────┐
│ TaskDeploymentModule         │
│ execute_intent()             │
└──────────────┬───────────────┘
               ▼
┌──────────────────────────────┐
│ Updated Host Filesystem      │
│ (Neo4j + MongoDB logs)       │
└──────────────────────────────┘
```


| Stage                 | Class / function                                                                                                                                                  | Responsibility                                                                                          |
| --------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| Session orchestration | [`start_intent()`](apps/intents/session_views.py), [`session_clarify()`](apps/intents/session_views.py), [`session_approve_irm()`](apps/intents/session_views.py) | Handle API endpoints, session state and the approval workflow                                           |
| Clarification         | [`IntentProcessingModule.clarify_intent()`](modules/intent_processing.py)                                                                                         | Resolve ambiguity and detect already-satisfied or unsatisfiable intents                                 |
| Decomposition         | [`IntentProcessingModule.decompose_intent()`](modules/intent_processing.py)                                                                                       | Split compound intents into sub-intents                                                                 |
| Task generation       | [`IntentProcessingModule.generate_tasks()`](modules/intent_processing.py)                                                                                         | Check that each sub-intent's paths are allowed and exist, then generate tasks and rollback descriptions |
| Tool mapping          | [`IntentProcessingModule.map_tools()`](modules/intent_processing.py)                                                                                              | Map tasks to tools and, if available, rollback tools, then validate, sanitize and resolve arguments     |
| IRM assembly          | [`IntentProcessingModule.generate_irm()`](modules/intent_processing.py)                                                                                           | Build the IRM from LLM output, add primary and rollback tasks, and validate it with Pydantic            |
| Execution             | [`TaskDeploymentModule.execute_intent()`](modules/task_deployment.py)                                                                                             | Re-validate the plan, run tasks in topological order and return a rollback plan on failure              |
| Data routing          | [`LoggerRetrieverModule.process_request()`](modules/logger_retriever.py)                                                                                          | Route datastore requests to Neo4j, MongoDB or ChromaDB using fixed routing rules                        |
| Tool calling          | [`invoke()`](tools/common_invoker.py)                                                                                                                             | Dispatch tools by manifest `invoke.kind` with sandboxed, symlink-safe file access                       |

---



## Design Principle: Separation of Interpretation and Execution

The LLM is used only in [`modules/intent_processing.py`](modules/intent_processing.py) and only for understanding natural language, generating IRM, and selecting tools from documented options. The module's output is parsed and validated by [`llm/output_parser.py`](llm/output_parser.py) against strict Pydantic schemas. The **IRM** is the boundary between interpretation and action. Once built, the IRM contains explicit tool IDs and positional argument. [`tools/tool_docs.py`](tools/tool_docs.py) loads and validates the canonical manifest from [`tools/tool_docs.yaml`](tools/tool_docs.yaml); [`tools/registry.py`](tools/registry.py) resolves each allowed tool ID to the common invoker in [`tools/common_invoker.py`](tools/common_invoker.py), which dispatches by `invoke.kind`. `validate_execution_plan()` re-validates every task before execution, including paths against the approved allowlist. Separately, an execution-plan digest is recorded when the IRM is presented and compared again at approval and just before deployment, to reduce time-of-check/time-of-use gaps.

---



## Intent Representation Model (IRM)

The IRM is defined in [`models/irm.py`](models/irm.py) as Pydantic v2 models.

### Top-level `IRM` fields


| Field              | Type                   | Description                                                  |
| ------------------ | ---------------------- | ------------------------------------------------------------ |
| `intent_id`        | `str`                  | UUID                                                         |
| `intent_status`    | `IntentStatus`         | Lifecycle status                                             |
| `action`           | `IntentAction`         | High-level action                                            |
| `scope`            | `list[Scope]`          | Subjects and paths                                           |
| `conditions`       | `ConditionNode`        | Recursive condition tree                                     |
| `owner`            | `str`                  | Submitting user ID                                           |
| `parent_id`        | `str`                  | Intent ID of parent intent                                   |
| `depends_on`       | `list[str]`            | Intent IDs this intent depends on                            |
| `sub_intents`      | `list[IRM]`            | Nested intents (max depth `MAX_IRM_DEPTH`, default 3)        |
| `metadata`         | `IRMMetadata`          | Original NL text, version, timestamp                         |
| `associated_tasks` | `list[AssociatedTask]` | Executable tasks                                             |
| `reasoning_id`     | `str`                  | Unique identifier associated with the LLM reasoning log data |




### Enums


| Enum           | Values                                        |
| -------------- | --------------------------------------------- |
| `IntentStatus` | `active`, `failed`, `deleted`, `provisioning` |
| `IntentAction` | `allow`, `deny`, `create`, `delete`, `update` |
| `TaskStatus`   | `pending`, `executing`, `success`, `failure`  |
| `TaskType`     | `primary`, `rollback`                         |




### `Scope`


| Field   | Meaning                  | Example                                     |
| ------- | ------------------------ | ------------------------------------------- |
| `type`  | Subject or resource kind | `"user"`, `"group"`, `"path"`               |
| `value` | Identifier or path       | `"alice"`, `"devs"`, `"/srv/data/file.txt"` |




### `ConditionNode` / `ConditionRule`

Conditions use a recursive `{combiner, rules}` shape (not a legacy flat list):

```json
{
  "combiner": "AND",
  "rules": [
    {"field": "size", "operator": ">", "value": 100}
  ]
}
```

Nested nodes may appear inside `rules`. Combiners: `AND`, `OR`, `NOT`.

### `AssociatedTask`


| Field            | Description                                                                                  |
| ---------------- | -------------------------------------------------------------------------------------------- |
| `task_id`        | UUID                                                                                         |
| `tool`           | tool ID                                                                                      |
| `arguments`      | Positional argument list after preprocess resolution (see tool arg order in `models/irm.py`) |
| `task_status`    | Execution status                                                                             |
| `depends_on`     | Task IDs that must complete first                                                            |
| `task_type`      | `primary` or `rollback`                                                                      |
| `rollback_tasks` | Linked rollback task IDs                                                                     |




### Example IRM

Natural-language intent:

```text
Deny write access for the devs group on <project>/test_folder/test1.txt
```

Representative IRM structure:

```json
{
intent_id: "65eec757-3c4b-4ff2-8d42-cf58c676ba34"
intent_status: "provisioning"
action: "deny"
scope:

    [0]:
        type: "path"
        value: "<project>/test_folder/test1.txt"
    [1]:
        type: "group"
        value: "devs"

conditions:

    combiner: "AND"
    rules:

owner: "user_01"
parent_id: null
depends_on:

sub_intents:

metadata:

    raw_intent_in_NL: "Deny write access for the devs group on <project>/test_folder/test1.txt"
    version: "1.0"
    timestamp: "2025-05-22T10:00:00Z"

associated_tasks:

    [0]:
        task_id: "si_1_t_1"
        tool: "setfacl"
        arguments:
            [0]: "<project>/test_folder/test1.txt"
            [1]: "g:devs:---"
            [2]: "False"
        task_status: "pending"
        depends_on:
        reasoning_id: "6930599b-863a-48cf-92f0-867db97d7949"
        task_type: "primary"
        rollback_tasks:
            [0]: "si_1_t_1_rollback"
    [1]:
        task_id: "si_1_t_1_rollback"
        tool: "setfacl"
        arguments:
            [0]: "<project>/test_folder/test1.txt"
            [1]: "# file: /proc/self/fd/21 # owner: ubuntu # group: admins user::rw- group::r-- other::--- "
            [2]: "true"
        task_status: "pending"
        depends_on:
        reasoning_id: "b42c294c-4eec-4560-98bb-7d54bf93ef36"
        task_type: "rollback"
        rollback_tasks: null

reasoning_id: "b42c294c-4eec-4560-98bb-7d54bf93ef36"
}
```

---



## System Architecture


| Component                | File(s)                                                                                                                          | Responsibility                                                                         |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| Web UI                   | [`apps/ui/`](apps/ui/), [`templates/`](templates/), [`static/`](static/)                                                         | Intent submission, session workflow, audit views                                       |
| Session API              | [`apps/intents/session_views.py`](apps/intents/session_views.py)                                                                 | REST endpoints and workflow orchestration                                              |
| Intent interpreter       | [`modules/intent_processing.py`](modules/intent_processing.py)                                                                   | LLM pipeline: clarify → decompose → tasks → map → IRM                                  |
| IRM model                | [`models/irm.py`](models/irm.py)                                                                                                 | Structured security intent representation                                              |
| Neo4j IRM mapping        | [`models/irm_neo4j.py`](models/irm_neo4j.py)                                                                                     | Reconstruct IRM instances from Neo4j graph results                                     |
| Output validation        | [`llm/output_parser.py`](llm/output_parser.py)                                                                                   | JSON parsing, schema checks, argument sanitization                                     |
| Readiness / satisfaction | [`helpers/intent/readiness.py`](helpers/intent/readiness.py), [`helpers/intent/satisfaction.py`](helpers/intent/satisfaction.py) | Deterministic pre-checks before full pipeline                                          |
| Execution validator      | `validate_execution_plan()` in [`modules/task_deployment.py`](modules/task_deployment.py)                                        | Fail-closed checks before privileged execution                                         |
| Executor                 | [`modules/task_deployment.py`](modules/task_deployment.py)                                                                       | Task ordering, execution, rollback, deletion                                           |
| Tool manifest            | [`tools/tool_docs.yaml`](tools/tool_docs.yaml)                                                                                   | YAML manifest loading, startup validation, LLM docs, args order, invoke specs          |
| Tool whitelist           | [`tools/registry.py`](tools/registry.py)                                                                                         | Allowed tool IDs and executable lookup (`DEFAULT_ALLOWED` from manifest)               |
| Common invoker           | [`tools/common_invoker.py`](tools/common_invoker.py)                                                                             | Manifest-driven dispatch for tools                                                     |
| Argument resolvers       | [`tools/argument_resolvers.py`](tools/argument_resolvers.py)                                                                     | Manifest-driven `permission_changes` / `acl_changes` resolution and rollback injection |
| Permission merging       | [`tools/permission_utils.py`](tools/permission_utils.py)                                                                         | POSIX mode and ACL partial-change merging                                              |
| Sandbox primitives       | [`tools/fs_tools.py`](tools/fs_tools.py)                                                                                         | Path validation, fd-based opens, shared subprocess helpers                             |
| State / metadata         | [`tools/path_metadata.py`](tools/path_metadata.py), [`tools/user_metadata.py`](tools/user_metadata.py)                           | Path and identity context for LLM prompts                                              |
| Data router              | [`modules/logger_retriever.py`](modules/logger_retriever.py)                                                                     | Unified access to Neo4j, MongoDB, ChromaDB                                             |
| MongoDB models           | [`datastores/mongo_store.py`](datastores/mongo_store.py)                                                                         | mongoengine documents for reasoning, interaction, and execution logs                   |
| User interaction / audit | [`modules/user_interaction.py`](modules/user_interaction.py)                                                                     | Interaction and audit log persistence                                                  |
| LLM clients              | [`llm/client.py`](llm/client.py), [`llm/base.py`](llm/base.py), [`llm/gemini_client.py`](llm/gemini_client.py), [`llm/openai_client.py`](llm/openai_client.py), [`llm/anthropic_client.py`](llm/anthropic_client.py) | Async HTTP clients for configured provider                                             |
| Session store            | [`apps/core/container.py`](apps/core/container.py)                                                                               | In-memory ephemeral session state                                                      |


```mermaid
flowchart LR
    UI[UI] --> SV[session_views]
    SV --> IP[IntentProcessingModule]
    SV --> TD[TaskDeploymentModule]
    IP --> LLM[LLMClient]
    IP --> LR[LoggerRetrieverModule]
    TD --> LR
    TD --> REG[Tool Registry]
    REG --> INV[common_invoker]
    LR --> NEO[Neo4j]
    LR --> MON[MongoDB]
    LR --> CHR[ChromaDB]
```



---



## Project Structure

```text
ibss/
├── apps/
│   ├── core/                    # In-memory session container
│   ├── intents/                 # REST API, session orchestration, seed command
│   └── ui/                      # HTML UI views
├── config/                      # Django settings, ASGI entry (uvicorn)
├── datastores/                  # Neo4j, MongoDB (mongo_store), ChromaDB clients
├── deploy/
│   └── ibss.service.example     # systemd unit with Linux capabilities
├── docker/
│   ├── mongo-init/              # MongoDB bootstrap script
│   └── neo4j-init/              # Neo4j import mount (optional)
├── helpers/
│   ├── exceptions.py            # Intent-processing and LLM error types
│   └── intent/                  # Readiness and satisfaction checks
├── llm/                         # LLM clients, prompts, output parsing
├── models/                      # IRM Pydantic models, serialization, Neo4j mapping
├── modules/                     # Intent processing, deployment, logging, user interaction
├── static/                      # JavaScript and CSS for web UI
├── templates/                   # HTML templates
├── tests/                       # pytest suite (24 modules, 350+ tests)
├── tools/                       # Associted filesystem tools, manifest YAML, permission utils
├── test_folder/                 # Sandbox fixtures (created by scripts/setup_test_environment.py)
├── docker-compose.yml           # Neo4j, MongoDB, ChromaDB services
├── manage.py                    # Django management CLI
├── pytest.ini
├── requirements.txt
└── .env.example                 # Environment variable template
```

---



## Requirements



### Mandatory


| Requirement           | Details                                                                                                                                                                 |
| --------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Operating system      | **Linux** (uses POSIX permissions and ACLs)                                                                                                                             |
| Python                | Python 3 with dependencies in [`requirements.txt`](requirements.txt) (Django 6, Pydantic 2.13, httpx, neo4j-driver, mongoengine, chromadb-client, networkx, uvicorn)    |
| System utilities      | `chmod`, `chown`, `setfacl`, `getfacl` available on the host                                                                                                            |
| Docker / Compose      | For Neo4j, MongoDB, and ChromaDB ([`docker-compose.yml`](docker-compose.yml))                                                                                           |
| LLM access            | API key or local endpoint for the configured `LLM_PROVIDER`                                                                                                             |
| Filesystem privileges | Service account needs permission to modify files under `SANDBOX_ROOT`; see [`deploy/ibss.service.example`](deploy/ibss.service.example) for capability-based deployment |


Default sandbox path roots (from [`config/settings.py`](config/settings.py)):

- `/srv`
- `/srv/data`
- `/opt/sandbox`
- `<project>/test_folder`

Override with `ALLOWED_PATHS` (LLM argument validation) and `SANDBOX_ROOT` (tool execution boundary).

The application **refuses to start as root** unless `ALLOW_PRIVILEGED_PROCESS=true`.

---



## Installation

```bash
# 1. Clone and enter the repository
git clone https://github.com/<org>/ibss.git
cd ibss

# 2. Configure environment
cp .env.example .env
# Edit .env: set LLM_PROVIDER and the matching API key

# 3. Python virtual environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 4. Start database services
docker compose up -d

# 5. Seed ChromaDB (first run, or after tool doc changes)
python manage.py seed_vector_store

# 6. (Optional) Create filesystem test fixtures for sandbox/ACL development
sudo IBSS_ROOT="$(pwd)" python3 scripts/setup_test_environment.py

# 7. Start the application
uvicorn config.asgi:application --host 0.0.0.0 --port 8000
```

On startup, the application validates path configuration (`validate_path_configuration`) and the tool manifest (`validate_tool_manifest`), refuses to run as root unless explicitly allowed, connects to MongoDB and Neo4j, probes ChromaDB, and quarantines persisted intents that no longer pass execution policy. Under uvicorn, an ASGI lifespan task expires stale in-memory sessions every 60 seconds. Set `SEED_VECTOR_STORE_ON_STARTUP=true` to seed ChromaDB automatically on each startup instead of running the management command manually.

---



## Configuration

Copy [`.env.example`](.env.example) to `.env` and adjust values. Never commit real credentials.

### Django

```bash
SECRET_KEY=change-me-generate-with-django-get-random-secret-key
DJANGO_DEBUG=true
ALLOWED_HOSTS=localhost,127.0.0.1
```



### LLM provider

```bash
LLM_PROVIDER=gemini          # gemini | ollama | openai | anthropic
GOOGLE_AI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-3.1-flash-lite
OPENAI_API_KEY=your_api_key_here
OPENAI_MODEL=gpt-4o
ANTHROPIC_API_KEY=your_api_key_here
ANTHROPIC_MODEL=claude-3-5-sonnet-20240620
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=gemma4:latest
LLM_POST_WALL_TIMEOUT=120
MAX_LLM_RESPONSE_BYTES=262144
```



### Filesystem sandbox and limits

```bash
# ALLOWED_PATHS=/srv,/srv/data,/opt/sandbox,/path/to/ibss/test_folder
# SANDBOX_ROOT=/srv,/srv/data,/opt/sandbox,/path/to/ibss/test_folder
MAX_JSON_BODY_BYTES=65536
MAX_INTENT_CHARS=8192
MAX_USER_ID_CHARS=128
MAX_SUB_INTENTS=20
MAX_GENERATED_TASKS=50
MAX_IRM_DEPTH=3
MAX_CONCURRENT_PIPELINES=4
SESSION_TTL_SECONDS=86400
START_RATE_LIMIT_PER_MINUTE=10
APPROVAL_RATE_LIMIT_PER_MINUTE=60
ALLOW_PRIVILEGED_PROCESS=false
```



### Datastores (defaults match `docker-compose.yml`)

```bash
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password_here
NEO4J_HTTP_PORT=7474
NEO4J_BOLT_PORT=7687

MONGODB_URI=mongodb://intent_app:your_password_here@localhost:27017/intent_system?authSource=intent_system
MONGO_PORT=27017
MONGO_ROOT_USER=admin
MONGO_ROOT_PASSWORD=your_password_here
MONGO_DB=intent_system
MONGO_APP_USER=intent_app
MONGO_APP_PASSWORD=your_password_here

CHROMA_HOST=localhost
CHROMA_PORT=8001
```



### Startup behavior

```bash
SKIP_DATASTORE_INIT=false
SEED_VECTOR_STORE_ON_STARTUP=false
```

---



## Quick Start



### Web UI

1. Start data services and the application (see [Installation](#installation)).
2. Open `http://127.0.0.1:8000/` in a browser.
3. Enter a natural-language intent and submit.
4. Follow the session page at `/session/{session_id}/` to clarify, review the generated IRM, approve or revise, and observe execution results.



### REST API

Start an intent:

```bash
curl -s -X POST http://127.0.0.1:8000/api/intents/start/ \
  -H "Content-Type: application/json" \
  -d '{"raw_intent":"Allow user alice to read /opt/sandbox/reports.txt","user_id":"demo_user"}'
```

Poll session status:

```bash
curl -s http://127.0.0.1:8000/api/intents/{session_id}/status/
```

If clarification is required, respond:

```bash
curl -s -X POST http://127.0.0.1:8000/api/intents/{session_id}/clarify/ \
  -H "Content-Type: application/json" \
  -d '{"user_response":"The file is /opt/sandbox/reports.txt"}'
```

When status is `irm_ready`, approve the IRM (which triggers execution on the primary approval path):

```bash
curl -s -X POST http://127.0.0.1:8000/api/intents/{session_id}/approve-irm/ \
  -H "Content-Type: application/json" \
  -d '{"approved": true}'
```

View audit logs for a deployed intent:

```bash
curl -s http://127.0.0.1:8000/api/intents/{intent_id}/audit/
```

---



## Example Workflow

```text
User Intent
    ↓
Generated IRM
    ↓
User Approval
    ↓
Execution
    ↓
Active intents
```

**User intent** 

```text
Deny write access for the devs group on <project>/test_folder/test1.txt
```

**Generated task** 

```text
setfacl <project>/test_folder/test1.txt g:devs:---
```

**Resulting ACL excerpt**

```text
user::rw-
group::r--
group:devs:---
mask::r--
other::---
```

For this intent, the system chose `setfacl` because `devs` is a named group that is not the file's owning group (`admins`), so POSIX `chmod` group bits alone cannot express the intent.

---



## Execution Flow

1. **Submit intent** — `POST /api/intents/start/` creates an in-memory session and starts background processing.
2. **Clarify** — `IntentProcessingModule.clarify_intent()` uses LLM output plus deterministic readiness/satisfaction checks. Up to **5** clarification rounds (`CLARIFICATION_LIMIT`).
3. **Process** — `process_intent()` runs `decompose_intent()` → `generate_tasks()` → `map_tools()` → `generate_irm()`.
4. **Validate structure** — `validate_irm_structure()` and `validate_execution_plan()` check schemas, tool whitelist, and sandbox paths.
5. **Present IRM** — Session moves to `irm_ready`; user reviews the plan via UI
6. **Approve or revise** — Approval calls `session_approve_irm`, which computes an execution-plan digest, prepares tasks, and executes. Rejection with feedback triggers `revise_irm()` (up to **3** rounds, `REVISION_LIMIT`).
7. **Execute** — `TaskDeploymentModule.execute_intent()` orders tasks topologically (NetworkX), runs each task and records results in MongoDB.
8. **Rollback on failure** — Failed primary tasks trigger rollback tasks where defined; session may enter `pending_rollback` for user confirmation.
9. **Complete** — Successful deployment sets intent status to `active`. Logs available at `/api/intents/{intent_id}/logs/` and `/audit/`.

---



## Security Assurance / Validation

The system performs several distinct checks:


| Check              | Where                                                       | What it verifies                                                                                           |
| ------------------ | ----------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| LLM output schema  | `llm/output_parser.py`                                      | JSON shape, allowed fields, shell metacharacter rejection                                                  |
| IRM structure      | `validate_irm_structure()`                                  | Pydantic model constraints, condition shape, depth limits                                                  |
| Path authorization | `validate_mapping_paths()`, `_validate_allowed_path()`      | Paths under `ALLOWED_PATHS` / `SANDBOX_ROOT`; symlink-safe file open                                       |
| Execution plan     | `validate_execution_plan()`                                 | Tool whitelist, duplicate task IDs, argument schemas                                                       |
| Approval digest    | `execution_plan_digest()`                                   | Plan unchanged between approval and execution                                                              |
| Startup validation | `validate_path_configuration()`, `validate_tool_manifest()` | Sandbox roots contain `ALLOWED_PATHS`; manifest fields, invoke kinds, and resolver names are valid         |
| Readiness          | `helpers/intent/readiness.py`                               | Missing who/what/where dimensions                                                                          |
| Satisfaction       | `helpers/intent/satisfaction.py`                            | Best-effort check whether intent is already satisfied (conservative; skips compound and default-ACL cases) |


---



## Deterministic Execution

After user approval, execution is fully deterministic:

1. `TaskDeploymentModule.prepare_for_execution()` builds an ordered task queue from the IRM.
2. Each task's `tool` field must appear in `DEFAULT_ALLOWED` (derived from [`tools/tool_docs.yaml`](tools/tool_docs.yaml)).
3. `WhitelistRegistry.get_executable(tool_id)` returns a bound call to [`tools/common_invoker.py`](tools/common_invoker.py) `invoke()`, which reads `invoke.kind` from the tool manifest.
4. Arguments are converted from positional lists to keyword args, re-validated, and passed to the invoker.
5. The invoker enforces sandbox roots via [`tools/fs_tools.py`](tools/fs_tools.py), refuses symlink escapes (`O_NOFOLLOW`), and invokes system utilities only through fixed code paths.

---



## Output and Logs


| Output                                      | Location                                                                                      |
| ------------------------------------------- | --------------------------------------------------------------------------------------------- |
| Session API responses                       | JSON from `/api/intents/{session_id}/status/`                                                 |
| Audit trail                                 | `GET /api/intents/{intent_id}/audit/` (reasoning + interactions)                              |
| Execution logs                              | `GET /api/intents/{intent_id}/logs/`                                                          |
| Active intents                              | `GET /api/intents/active/`                                                                    |
| Intent graph                                | Neo4j (loaded via `LoggerRetrieverModule`)                                                    |
| Reasoning / interaction / execution records | MongoDB collections (initialized by [`docker/mongo-init/init.js`](docker/mongo-init/init.js)) |


---



## Command Reference



### Application server

```bash
uvicorn config.asgi:application --host 0.0.0.0 --port 8000
```



### Django management

```bash
python manage.py seed_vector_store
```

Idempotently seeds ChromaDB with tool docs from `tools/tool_docs.yaml`, few-shot examples, and domain policies.

### REST API

Base path: `/api/`


| Method | Path                                      | Body / notes                                                          |
| ------ | ----------------------------------------- | --------------------------------------------------------------------- |
| POST   | `/intents/start/`                         | `{"raw_intent": "...", "user_id": "..."}`                             |
| GET    | `/intents/active/`                        | List active intents                                                   |
| GET    | `/intents/{session_id}/status/`           | Session workflow state                                                |
| POST   | `/intents/{session_id}/clarify/`          | `{"user_response": "..."}`                                            |
| POST   | `/intents/{session_id}/approve-irm/`      | `{"approved": true}` or `{"approved": false, "feedback": "..."}`      |
| POST   | `/intents/{session_id}/approve-queue/`    | `{"approved": true}` (secondary path; primary approval auto-executes) |
| POST   | `/intents/{session_id}/approve-rollback/` | `{"approved": true}`                                                  |
| GET    | `/intents/{intent_id}/audit/`             | Audit logs                                                            |
| GET    | `/intents/{intent_id}/logs/`              | Execution logs                                                        |
| DELETE | `/intents/{intent_id}/`                   | Initiate intent deletion                                              |
| POST   | `/intents/{intent_id}/confirm-delete/`    | Confirm deletion with rollback                                        |




### Web UI routes


| Path                          | Page              |
| ----------------------------- | ----------------- |
| `/`                           | Intent submission |
| `/session/{session_id}/`      | Session workflow  |
| `/intents/`                   | Active intents    |
| `/intents/{intent_id}/audit/` | Audit view        |




### Rate limits (configurable)


| Setting                          | Default |
| -------------------------------- | ------- |
| `START_RATE_LIMIT_PER_MINUTE`    | 10      |
| `APPROVAL_RATE_LIMIT_PER_MINUTE` | 60      |
| `MAX_CONCURRENT_PIPELINES`       | 4       |


---



## Tests

Configuration: [`pytest.ini`](pytest.ini)

```bash
SKIP_DATASTORE_INIT=true pytest
```

By default, tests skip live datastore initialization (`SKIP_DATASTORE_INIT=true` under pytest). Neo4j integration tests in [`tests/test_neo4j_irm_graph.py`](tests/test_neo4j_irm_graph.py) are marked with `pytest.mark.neo4j` and require a running Neo4j instance.

## Evaluation harness

The optional end-to-end evaluation script in [`evaluation.py`](evaluation.py) drives a running IBSS instance against filesystem fixtures and uses a configurable LLM judge (same providers as the main app: gemini, ollama, openai, anthropic).

Requirements:

- Linux host with ACL tools (`setfacl`, `getfacl`)
- Running IBSS app and backing services
- Fixture users/groups created by the setup script
- API credentials in `.env` for the judge provider you select in `evaluation.py`

Configure the judge in `evaluation.py`:

```python
JUDGE_LLM_PROVIDER = "gemini"  # gemini | ollama | openai | anthropic
JUDGE_LLM_MODEL = ""           # optional override; empty = provider default from .env
```

Required `.env` variables per judge provider (same as the main app):

| Provider   | Required env vars                          |
|------------|--------------------------------------------|
| `gemini`   | `GOOGLE_AI_API_KEY` (or `GEMINI_API_KEY`)  |
| `openai`   | `OPENAI_API_KEY`                           |
| `anthropic`| `ANTHROPIC_API_KEY`                        |
| `ollama`   | `OLLAMA_BASE_URL` (optional)               |

Install eval dependencies:

```bash
pip install -r requirements-eval.txt
```

Reset fixtures before each case:

```bash
sudo IBSS_ROOT=/path/to/ibss python3 scripts/setup_test_environment.py
```

Run the harness:

```bash
IBSS_ROOT=/path/to/ibss python3 evaluation.py
```

Results are written to `evaluation_results.json` (gitignored).

**Test modules** (24 files under [`tests/`](tests/), 350+ collected tests) cover:

- IRM model validation (`test_irm.py`)
- Intent processing pipeline with mocked LLM (`test_intent_processing.py`)
- Task deployment and rollback (`test_task_deployment.py`)
- Tool manifest and docs (`test_tool_docs.py`)
- Argument resolvers (`test_argument_resolvers.py`)
- Common invoker and sandbox (`test_common_invoker.py`, `test_fs_tools.py`)
- Permission utilities (`test_permission_utils.py`)
- LLM clients (`test_openai_client.py`, `test_gemini_client.py`, `test_anthropic_client.py`)
- Session workflow and store (`test_session_ui.py`, `test_session_store.py`)
- Security settings and remediation (`test_settings_security.py`, `test_security_remediation.py`)
- Readiness and satisfaction (`test_intent_readiness.py`, `test_satisfaction.py`)

---



## Troubleshooting



### Permission denied during tool execution

**Cause:** The service user lacks ownership or ACL modification rights on the target path.

**Solution:** Run under a dedicated service account with access to paths under `SANDBOX_ROOT`. For production, see capability settings in [`deploy/ibss.service.example`](deploy/ibss.service.example) (`CAP_CHOWN`, `CAP_FOWNER`, `CAP_DAC_READ_SEARCH`) and align `ReadWritePaths` with configured sandbox roots.

### Refusing to run as root

**Cause:** Startup check in [`apps/intents/apps.py`](apps/intents/apps.py) blocks root unless explicitly allowed.

**Solution:** Use a non-root service account. Only set `ALLOW_PRIVILEGED_PROCESS=true` if you intentionally accept running as root.

### Sandbox violation / path not allowed

**Cause:** Intent targets a path outside `ALLOWED_PATHS` or `SANDBOX_ROOT`.

**Solution:** Add the path prefix to both `ALLOWED_PATHS` and `SANDBOX_ROOT` in `.env`, or rephrase the intent to use an allowed location.

### Missing `setfacl` or `getfacl`

**Cause:** ACL utilities not installed (common on minimal images).

**Solution:** Install the ACL package for your distribution (e.g. `acl` on Debian/Ubuntu).

### LLM API errors or timeouts

**Cause:** Missing or invalid API key, wrong `LLM_PROVIDER`, or slow responses exceeding `LLM_POST_WALL_TIMEOUT`.

**Solution:** Verify `.env` credentials and provider setting. Increase `LLM_POST_WALL_TIMEOUT` if needed.

### Neo4j / MongoDB / ChromaDB connection failures

**Cause:** Docker services not running or URI mismatch.

**Solution:**

```bash
docker compose ps
docker compose logs -f neo4j mongodb chromadb
```

Ensure `.env` URIs and ports match `docker-compose.yml`.

### ChromaDB empty or stale tool docs

**Cause:** Vector store not seeded.

**Solution:**

```bash
python manage.py seed_vector_store
```



### Clarification or revision limit reached

**Cause:** More than 5 clarification rounds or 3 IRM revision rounds.

**Solution:** Start a new session with a clearer intent, or increase limits only by changing code constants (`CLARIFICATION_LIMIT`, `REVISION_LIMIT` in `intent_processing.py`).

### Malformed IRM / validation errors

**Cause:** LLM output failed schema validation.

**Solution:** Retry with a clearer intent. Check application logs for `LLMParseError` or `SecurityError` details.

---



## Limitations

Based on the current implementation:

- **Linux filesystem only** — POSIX permissions and ACLs; no network, service, database, or user-account management
- **LLM dependence** — Interpretation quality depends on the configured model and prompts
- **Conservative satisfaction checks** — Compound allow/deny intents, default ACLs, wildcard paths, and exclusive-access patterns are not fully checked deterministically
- **Ephemeral sessions** — Workflow state is in-memory and lost on restart
- **Clarification and revision caps** — 5 and 3 rounds respectively
- **No dedicated conflict detector** — Overlapping intents on the same resource are not automatically reconciled
- **Research prototype** — Not hardened for unattended production deployment

---



## Security Considerations

- Treat this software as a **research prototype**. Test in an isolated environment or VM.
- **Review the generated IRM and execution plan** before approving deployment.
- Do not commit `.env` files or API keys to version control.
- Grant elevated Linux capabilities or broad filesystem write access only to the dedicated service account and only for configured sandbox paths.

---



## Research Context

Intent-based systems let users express desired outcomes at a higher level while the platform maps those outcomes to concrete actions. IBSS applies this idea to **host-level security configuration**: administrators state access requirements in natural language, the system interprets them into a structured IRM, validates and presents an execution plan, and applies changes through deterministic filesystem tools. Separating LLM interpretation from privileged execution reduces the blast radius of model errors and makes security changes reviewable before they take effect.

## License

The Clear BSD License

**Copyright (c) 2026 Nokia Bell Labs**
All rights reserved.

Redistribution and use in source and binary forms, with or without modification, are permitted (subject to the limitations in the disclaimer below) provided that the following conditions are met:

- Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
- Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.
- Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission.

**NO EXPRESS OR IMPLIED LICENSES TO ANY PARTY'S PATENT RIGHTS ARE GRANTED BY THIS LICENSE.** 
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

---
