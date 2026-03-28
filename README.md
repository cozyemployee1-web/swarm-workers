# 🐝 Swarm Workers

**Serverless agent swarm with shared intelligence.**

A distributed AI agent system that combines [Modal](https://modal.com) GPU compute, [Upstash](https://upstash.com) coordination, and [Pydantic AI](https://ai.pydantic.dev) agents. Inspired by [Upstash Box](https://upstash.com/docs/box)'s design patterns — durable containers, fan-out/fan-in orchestration, typed output — but running local LLMs on GPU for zero per-token cost.

## What It Does

Spawn multiple AI agents in parallel, each with a specialized role (researcher, coder, reviewer, etc.), execute tasks simultaneously, and synthesize their results. Every agent shares a semantic memory via Upstash Vector — so knowledge compounds across runs.

```
You: "Research TurboQuant, write a benchmark, and review the approach"

        ┌──────────────┐
        │  Orchestrator │
        └──────┬───────┘
               │ fan-out
     ┌─────────┼─────────┐
     ▼         ▼         ▼
┌─────────┐ ┌─────────┐ ┌─────────┐
│Researcher│ │  Coder  │ │Reviewer │
│  (A10G)  │ │  (A10G) │ │ (A10G)  │
└────┬─────┘ └────┬────┘ └────┬────┘
     │            │           │
     └────────────┼───────────┘
                  │ fan-in
                  ▼
          ┌─────────────┐
          │  Synthesis   │
          │   Agent      │
          └──────┬──────┘
                 │
                 ▼
        ┌────────────────┐
        │ Upstash Vector │  ← shared brain
        │  (swarm memory)│
        └────────────────┘
```

## Why Not Just Use API Models?

| | API (Claude/GPT) | Swarm (Modal + Local LLM) |
|---|---|---|
| Cost per token | $3-15/M | **$0** |
| 10-agent orchestration | $0.50-2.00 | **~$0.05** |
| Rate limits | Yes | None |
| Model choice | Their models | Any model |
| Data privacy | Sent to provider | Stays on your GPU |
| Cold start | N/A | ~5s (GPU snapshot) |

## Architecture

### Stack

- **[Modal](https://modal.com)** — Serverless GPU compute (A10G). Persistent containers with memory snapshots.
- **[Upstash Vector](https://upstash.com/docs/vector)** — Shared swarm brain. Semantic memory across all agents. Built-in BGE embeddings.
- **[Upstash Redis](https://upstash.com/docs/redis)** — State, caching, rate limiting.
- **[Upstash QStash](https://upstash.com/docs/qstash)** — Task queue with guaranteed delivery and auto-retries.
- **[Upstash Workflow](https://upstash.com/docs/workflow)** — Durable execution. Each step auto-retries on failure.
- **[Pydantic AI](https://ai.pydantic.dev)** — Agent framework. Structured output, tool use.
- **[Ollama](https://ollama.com)** — Local LLM serving (Qwen 2.5 3B by default).

### How It Works

1. **Task arrives** via HTTP API or Upstash QStash trigger
2. **Orchestrator** queries Upstash Vector for relevant context from past runs
3. **Fan-out**: N agents spun up in parallel, each with a specialized role and system prompt
4. **Agents execute** on Modal GPU with local Ollama (structured output via Pydantic AI)
5. **Fan-in**: Results synthesized by a final agent
6. **Learnings written** back to Upstash Vector — knowledge compounds

### Key Design Decisions

- **Local LLM on GPU** instead of API calls → 10-40x cheaper per orchestration
- **Upstash Vector as shared brain** → agents benefit from every previous task
- **GPU memory snapshots** → model stays in VRAM, cold start ~5s not ~60s
- **Durable execution via Workflow** → guaranteed delivery, auto-retry, long-running tasks
- **Typed output via Pydantic** → structured, programmatically consumable results

## Setup

### Prerequisites

1. [Modal](https://modal.com) account with GPU access
2. [Upstash](https://console.upstash.com) account (free tier works)
3. Python 3.12+

### 1. Install Dependencies

```bash
pip install modal upstash-redis upstash-vector upstash-workflow pydantic-ai fastapi uvicorn
```

### 2. Configure Credentials

Copy `.env.example` to `.env` and fill in your Upstash credentials:

```bash
cp .env.example .env
```

Then create a Modal secret:

```bash
modal secret create upstash-swarm \
  QSTASH_TOKEN="your-qstash-token" \
  QSTASH_CURRENT_SIGNING_KEY="your-signing-key" \
  QSTASH_NEXT_SIGNING_KEY="your-next-key" \
  UPSTASH_VECTOR_REST_URL="https://your-vector-url.upstash.io" \
  UPSTASH_VECTOR_REST_TOKEN="your-vector-token"
```

### 3. Deploy

```bash
modal deploy swarm/app.py --name swarm-workers
```

### 4. Test

```bash
# Health check
curl https://your-endpoint.modal.run/health

# Run a single agent
curl -X POST https://your-endpoint.modal.run/api/run \
  -H "Content-Type: application/json" \
  -d '{"task": "Explain KV cache compression in 3 bullet points", "role": "researcher"}'

# Run orchestration (fan-out/fan-in)
curl -X POST https://your-endpoint.modal.run/api/orchestrate \
  -H "Content-Type: application/json" \
  -d '{"task": "Research and implement a TurboQuant benchmark", "roles": ["researcher", "coder", "reviewer"]}'
```

## Usage

### Direct API

```python
import httpx

# Single agent
result = httpx.post("https://your-endpoint.modal.run/api/run", json={
    "task": "Analyze the tradeoffs of FP8 vs FP16 KV cache",
    "role": "analyst",
}).json()

# Orchestration
result = httpx.post("https://your-endpoint.modal.run/api/orchestrate", json={
    "task": "Design a serverless inference pipeline",
    "roles": ["researcher", "coder", "planner"],
}).json()

print(result["synthesis"]["answer"])
```

### Via QStash (Durable)

```python
from swarm.queue import dispatch_workflow

# Durable execution with auto-retry
result = dispatch_workflow(
    task="Benchmark TurboQuant across 5 GPU types",
    modal_endpoint="https://your-endpoint.modal.run",
    roles=["researcher", "coder", "reviewer"],
)
```

### Via Upstash Workflow (Durable + Steps)

The `/workflow/orchestrate` endpoint uses Upstash Workflow for step-level durability:
- Each agent call is a durable step with auto-retry
- Fan-out runs in parallel with guaranteed delivery
- Results persist even if a container crashes mid-execution

## Cost Model

| Resource | Cost | Notes |
|----------|------|-------|
| Modal A10G | $1.10/hr | Only when active, scales to zero |
| Local LLM (Ollama) | $0/token | No API costs |
| Upstash Vector | Free | 10K queries/day |
| Upstash Redis | Free | 10K commands/day |
| Upstash QStash | Free | 500 messages/day |

**Example**: 10-agent orchestration, each running 15s
- Modal cost: 10 × 15s × $1.10/hr = **$0.046**
- Equivalent with Claude API: **$0.50-2.00**

## Project Structure

```
swarm/
├── app.py          # Modal app — AgentServer + Web endpoint + Orchestrator
├── brain.py        # Swarm brain — Upstash Vector integration
├── config.py       # Configuration and credential loading
├── queue.py        # QStash task dispatch
├── schemas.py      # Pydantic models for typed output
├── .env.example    # Credential template
└── README.md       # This file
```

## Roadmap

- [ ] Fix Pydantic AI + Ollama connectivity after GPU snapshot restore
- [ ] End-to-end orchestration test
- [ ] Upstash Workflow integration for multi-step durable execution
- [ ] Streaming responses via SSE
- [ ] Custom model support (fine-tuned models via Ollama)
- [ ] Role-specific tools (file access, web search, code execution)
- [ ] OpenClaw integration as dispatch target
- [ ] PicoClaw worker option for edge/cost-optimized deployments

## Status

🚧 **Early development.** Core infrastructure deployed. Debugging Pydantic AI integration with Ollama on Modal GPU containers. Direct Ollama API calls work — issue is specific to Pydantic AI's async client after GPU memory snapshot restore.

## License

MIT
