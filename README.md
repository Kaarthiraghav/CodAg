# CodAg — Local Personal AI Agent

**CodAg** is a privacy-first, local personal assistant and coding agent built for macOS. It pairs a **hybrid model orchestrator** (Gemini for lightweight reasoning and planning + local Ollama for heavy tool loops and code execution) with a **tiered safety permission gate**, **two-stage dynamic skill routing**, **long-term memory + user profiling**, and **autonomous custom skill synthesis**.

## Key Features

- **Hybrid Model Orchestrator (`auto` / `local` / `gemini`):** Uses Gemini (`gemini-3.5-flash` with multi-model fallback via `google-genai`) for lightweight conversational turns, fallback routing, and software planning (`code_plan`), while keeping heavy multi-step tool calling, project building, and background memory/profile extraction private and local on Ollama (`qwen3.5:9b`). Switch modes live with `/model`.
- **Dynamic Skill Routing:** A two-stage router (fast deterministic keyword matching + structured LLM fallback across all 11 skills) selects only the relevant skill per turn (up to 16 tools), keeping context clean and latency low.
- **Tiered Safety Gate & Taint Tracking:** Every tool invocation passes through a policy engine (`READ`, `SAFE_WRITE`, `CONFIRM`, `FORBIDDEN`) with shell allowlists/blocklists, strict path sandboxing (`~/CodAg/workspace`, `~/Documents`, `~/Desktop`, `~/Downloads`, `/Volumes`), untrusted-content taint escalation, pre-modification undo snapshots, and SQLite audit logging.
- **11 Modular Skills + Autonomous Custom Skills:**
  - `files`: Read text/PDF/PPTX, list, search, create, edit, move, batch-organize real directories (`files.create_directory`, `files.batch_move`), generate formatted PDFs (`files.create_pdf`), and approve external folders.
  - `code`: Test-first project planner and incremental builder with git-per-task commits.
  - `web`: DuckDuckGo search, readable page extraction via `trafilatura`, multi-source cross-verified research (`web.research_and_verify`), file downloads (`web.download_file`), and batch academic paper downloads from arXiv/OpenAlex (`web.download_papers`).
  - `knowledge`: Local folder indexing and citation-backed retrieval.
  - `memory`: SQLite fact & episode persistence, ChromaDB/cosine vector similarity retrieval, and implicit user-profile reflection (`ProfileEngine`).
  - `custom_skills`: Create, validate, register, and invoke custom Python `@tool` skills at runtime (`~/.codag/skills/`).
  - `tasks`, `notes`, `shell`, `system` (macOS notifications, clipboard, app control), and `scheduler` (APScheduler reminders & daily briefings).
- **Rich Terminal REPL & Token Observability:** Live human-readable tool status updates, interactive approval prompts, `/pdf` export directly to Preview, multi-project chat sessions, and per-turn token usage summaries (`input | output | thinking | total` + models used).

---

## Requirements

- **OS:** macOS (Apple Silicon recommended)
- **Python:** 3.12+ with [`uv`](https://docs.astral.sh/uv/)
- **Local Runtime:** [Ollama](https://ollama.com) with:
  ```bash
  ollama pull qwen3.5:9b
  ollama pull nomic-embed-text
  ```
- **Optional Cloud Planner:** A Google AI Studio / Gemini API key stored in `~/.codag/.env`:
  ```bash
  GEMINI_API_KEY=your_key_here
  ```
  *(CodAg runs 100% locally via Ollama even if `GEMINI_API_KEY` is not set.)*

---

## Installation & Setup

```bash
git clone https://github.com/Kaarthiraghav/CodAg.git
cd CodAg

# Install dependencies in .venv
uv sync

# Optional: install editable global `codag` CLI command
uv tool install --editable .

# Verify Ollama, models, config, and directories
uv run codag doctor
```

---

## CLI Usage

```bash
# Start interactive chat (auto-detects current working directory if inside a project)
codag chat

# Resume or create a named session linked to a specific folder
codag chat "Web Mining Study" --project ~/Documents/WebMining

# Ask a single one-shot question
codag ask "What tasks are pending right now?"

# Manage multi-project chat sessions
codag chats list
codag chats new "Backend API" --project ~/Documents/backend
codag chats show <session_id>
codag chats delete <session_id>

# Manage long-term memory & learned user profile
codag memory list
codag memory profile
codag memory forget <id_or_key>
codag memory export --format markdown

# Inspect or remove autonomous custom skills
codag skills list
codag skills delete <skill_name>

# Inspect audit log or undo a file change
codag audit --limit 20
codag undo [token]

# Run deterministic evaluation suites (router, safety, scenarios, memory, code)
codag eval --suite all
```

### In-Chat Slash Commands

| Command | Action |
| :--- | :--- |
| `/help` | Show all interactive slash commands |
| `/model [auto\|local\|gemini]` | View orchestrator routing status or switch model mode |
| `/chats` | List all saved chat sessions |
| `/switch <name\|id>` | Switch to another saved session |
| `/new <title>` | Create and switch to a new session |
| `/project [path]` | View or change the active project workspace |
| `/profile` | View learned user preferences and habits |
| `/skills` | List built-in and custom skills |
| `/pdf [title]` | Export the last assistant response as a PDF and open in Preview |
| `/undo` | Undo the last file modification or restore deleted file |
| `/clear` | Clear the terminal screen |
| `/exit` / `/quit` | Exit chat |

---

## Architecture Overview

```text
CodAg/
├── config/
│   ├── codag.toml          # Model, Gemini, orchestrator, limits, and web config
│   └── policy.toml         # Sandbox roots, shell allowlist, forbidden rules
├── evals/
│   └── run_evals.py        # Router, safety, scenarios, memory, and code eval suites
├── src/codag/
│   ├── cli.py              # Typer CLI & Rich interactive terminal REPL
│   ├── config.py           # Pydantic configuration & ~/.codag/.env loader
│   ├── llm.py              # Unified Ollama + google-genai client with token tracking
│   ├── prompts.py          # Core system prompt
│   ├── adapters/           # Console & macOS voice adapters
│   ├── core/
│   │   ├── agent.py        # Core ReAct tool loop, memory retrieval, safety gate hooks
│   │   ├── orchestrator.py # Hybrid Gemini + Ollama routing & fallback logic
│   │   ├── router.py       # Two-stage skill router (fast keywords + LLM fallback)
│   │   ├── chats.py        # Multi-project SQLite session manager
│   │   └── types.py        # Pydantic types, risk tiers, turn context, events
│   ├── memory/
│   │   ├── store.py        # SQLite episodes & durable facts
│   │   ├── vectors.py      # ChromaDB / cosine vector search
│   │   ├── extract.py      # Post-turn fact extraction
│   │   └── profile.py      # Implicit user-profile reflection engine
│   ├── safety/
│   │   ├── permissions.py  # Tier evaluation & taint escalation
│   │   ├── policy.py       # TOML policy & argument size/rate escalation
│   │   ├── sandbox.py      # Path boundary & canonical containment checks
│   │   ├── snapshots.py    # Pre-modification backups & trash undo
│   │   ├── confirm.py      # Interactive terminal [y/n/a] approval prompt
│   │   └── audit.py        # Append-only SQLite audit log
│   └── skills/             # Modular built-in skills + autonomous custom_skills
└── tests/                  # Pytest unit & integration test suite
```

---

## Testing & Verification

```bash
# Unit and integration tests
uv run pytest

# Deterministic evaluation harness (router, safety, scenarios, memory, code)
uv run codag eval --suite all
```

---

## License

Open source under the [MIT License](LICENSE).
