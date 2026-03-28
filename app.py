"""Swarm Workers — Modal + Pydantic AI + Upstash Workflow. v5"""

import modal
import json
import subprocess
import time
import hashlib
import os
from pathlib import Path
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field

# ─── Config ───
MODAL_APP_NAME = "swarm-workers"
DEFAULT_MODEL = "qwen2.5:3b"
DEFAULT_GPU = "A10G"
WORKER_TIMEOUT = 300
SCALEDOWN_WINDOW = 600

# ─── Modal App ───
app = modal.App(MODAL_APP_NAME)

# ─── Image ───
image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.0-devel-ubuntu22.04",
        add_python="3.12",
    )
    .apt_install("curl", "wget", "zstd")
    .run_commands("curl -fsSL https://ollama.com/install.sh | sh")
    .pip_install(
        "ollama",
        "pydantic-ai",
        "upstash-vector",
        "upstash-workflow",
        "fastapi[standard]",
        "uvicorn",
        "openai",
    )
    .env({"SWARM_VERSION": "4", "BUILD_TS": "2026-03-28T05:30:00Z"})
)

# ─── Volumes ───
swarm_volume = modal.Volume.from_name("swarm-kb", create_if_missing=True)
ollama_volume = modal.Volume.from_name("ollama-models", create_if_missing=True)

# ─── Secrets ───
upstash_secrets = modal.Secret.from_name("upstash-swarm")


# ═══════════════════════════════════════════════════════════
# Schemas (inline — no local imports)
# ═══════════════════════════════════════════════════════════

class AgentResult(BaseModel):
    answer: str = Field(description="Primary answer or result")
    learnings: list[str] = Field(
        default_factory=list,
        description="Key learnings to write to swarm brain",
    )
    confidence: float = Field(
        default=0.8, ge=0.0, le=1.0,
        description="Confidence in the answer",
    )
    tools_used: list[str] = Field(
        default_factory=list,
        description="Tools or resources consulted",
    )


class SynthesisResult(BaseModel):
    answer: str
    key_findings: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    confidence: float = 0.8


# ═══════════════════════════════════════════════════════════
# Swarm Brain (inline — Upstash Vector)
# ═══════════════════════════════════════════════════════════

class SwarmBrain:
    """Shared semantic memory via Upstash Vector."""

    def __init__(self):
        from upstash_vector import Index
        self.index = Index(
            url=os.environ["UPSTASH_VECTOR_REST_URL"],
            token=os.environ["UPSTASH_VECTOR_REST_TOKEN"],
        )

    def remember(self, content: str, agent_role: str, task_description: str,
                 confidence: float = 0.8, tags: list[str] | None = None) -> str:
        vid = hashlib.sha256(content.encode()).hexdigest()[:16]
        self.index.upsert(vectors=[{
            "id": vid,
            "data": f"{task_description}\n\n{content}",
            "metadata": {
                "agent_role": agent_role,
                "task_description": task_description,
                "confidence": confidence,
                "timestamp": datetime.utcnow().isoformat(),
                "tags": json.dumps(tags or []),
            },
        }])
        return vid

    def recall(self, query: str, top_k: int = 5) -> list[dict]:
        results = self.index.query(data=query, top_k=top_k, include_metadata=True)
        return [{
            "id": m.id,
            "score": m.score,
            "content": (m.metadata or {}).get("task_description", ""),
            "agent_role": (m.metadata or {}).get("agent_role", "unknown"),
            "confidence": (m.metadata or {}).get("confidence", 0),
        } for m in results]

    def get_context_string(self, query: str, top_k: int = 3) -> str:
        memories = self.recall(query, top_k=top_k)
        if not memories:
            return ""
        lines = ["## Relevant context from swarm brain:\n"]
        for m in memories:
            lines.append(
                f"- [{m['agent_role']}] (confidence: {m['confidence']:.0%}) "
                f"{m['content']}"
            )
        return "\n".join(lines)


# ═══════════════════════════════════════════════════════════
# Pydantic AI Agent Factory
# ═══════════════════════════════════════════════════════════

def make_agent(model_name: str = DEFAULT_MODEL, system_prompt: str = "", output_type=None):
    from pydantic_ai import Agent
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
    provider = OpenAIProvider(openai_client=client)
    model = OpenAIChatModel(model_name, provider=provider)

    kwargs = {"model": model}
    if system_prompt:
        kwargs["system_prompt"] = system_prompt
    if output_type:
        kwargs["output_type"] = output_type
    return Agent(**kwargs)


# ═══════════════════════════════════════════════════════════
# Agent Server (persistent GPU container)
# ═══════════════════════════════════════════════════════════

@app.cls(
    image=image,
    gpu=DEFAULT_GPU,
    volumes={"/workspace": swarm_volume, "/root/.ollama": ollama_volume},
    scaledown_window=SCALEDOWN_WINDOW,
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
    timeout=WORKER_TIMEOUT,
    secrets=[upstash_secrets],
)
class AgentServer:
    @modal.enter(snap=True)
    def load_model(self):
        subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(2)
        subprocess.run(["ollama", "pull", DEFAULT_MODEL], check=True, stdout=subprocess.DEVNULL)

    @modal.enter(snap=False)
    def resume(self):
        import httpx
        # Kill any leftover Ollama processes
        subprocess.run(["pkill", "-f", "ollama serve"], capture_output=True)
        time.sleep(0.5)
        
        # Start Ollama fresh
        subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        
        # Wait for Ollama to be ready
        for i in range(30):
            try:
                r = httpx.get("http://localhost:11434/api/tags", timeout=2)
                if r.status_code == 200:
                    models = r.json().get("models", [])
                    print(f"Ollama ready with {len(models)} models")
                    break
            except Exception:
                pass
            time.sleep(1)
        else:
            print("WARNING: Ollama may not be ready after 30s")
        
        self.history_path = Path("/workspace/history.jsonl")

    @modal.method()
    def run_agent(self, task: str, role: str = "assistant", context: str = "",
                  system_prompt: str = "", model_name: str = DEFAULT_MODEL) -> dict:
        import httpx as hx
        
        # Quick Ollama health check
        try:
            tags = hx.get("http://localhost:11434/api/tags", timeout=5)
            print(f"Ollama tags: {tags.status_code}")
        except Exception as e:
            print(f"Ollama health check failed: {e}")
        
        # Try direct Ollama API first (bypass Pydantic AI for debugging)
        try:
            resp = hx.post(
                "http://localhost:11434/api/chat",
                json={
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": f"You are a {role}. Be concise."},
                        {"role": "user", "content": task},
                    ],
                    "stream": False,
                },
                timeout=60,
            )
            data = resp.json()
            answer = data.get("message", {}).get("content", "no response")
            print(f"Ollama direct response: {answer[:100]}")
            return {
                "answer": answer,
                "learnings": [],
                "confidence": 0.8,
                "tools_used": ["ollama-direct"],
                "role": role,
                "model": model_name,
                "_version": "v6-direct",
            }
        except Exception as e:
            print(f"Ollama direct call failed: {e}")
            return {
                "answer": f"Ollama error: {str(e)}",
                "learnings": [],
                "confidence": 0.0,
                "tools_used": [],
                "role": role,
                "model": model_name,
                "_version": "v6-error",
            }

        self._log(task, output)
        return output

    @modal.method()
    def run_orchestration(self, task: str, roles: list[str] | None = None,
                          model_name: str = DEFAULT_MODEL) -> dict:
        start = time.time()
        if roles is None:
            roles = ["researcher", "coder", "reviewer"]

        role_prompts = {
            "researcher": "You are a research agent. Gather and analyze information. Provide well-sourced findings.",
            "coder": "You are a coding agent. Write clean, tested, well-documented code. Prefer Python.",
            "reviewer": "You are a critical reviewer. Identify issues, edge cases, and suggest improvements.",
            "analyst": "You are a data analyst. Find patterns, trends, and actionable insights.",
            "planner": "You are a planning agent. Break complex tasks into concrete, ordered steps.",
        }

        try:
            brain = SwarmBrain()
            context = brain.get_context_string(task, top_k=3)
        except Exception:
            context = ""

        worker_results = []
        for role in roles:
            sys_prompt = role_prompts.get(role, f"You are a {role} agent.")
            result = self.run_agent.local(
                task=f"[{role}] {task}",
                role=role,
                context=context,
                system_prompt=sys_prompt,
                model_name=model_name,
            )
            worker_results.append(result)

        # Fan-in: synthesize
        synthesis_agent = make_agent(
            model_name=model_name,
            system_prompt="You are a synthesis agent. Combine multiple perspectives into a coherent, actionable answer.",
            output_type=SynthesisResult,
        )

        perspectives = "\n\n".join(
            f"### {r.get('role', 'agent')}:\n{r.get('answer', '')}"
            for r in worker_results
        )

        try:
            s = synthesis_agent.run_sync(
                f"Synthesize these perspectives on: {task}\n\n{perspectives}",
                model_settings={"timeout": 60},
            )
            synthesis = {
                "answer": s.output.answer,
                "key_findings": s.output.key_findings,
                "recommendations": s.output.recommendations,
                "confidence": s.output.confidence,
            }
        except Exception as e:
            synthesis = {"answer": f"Synthesis error: {str(e)}", "key_findings": [], "recommendations": [], "confidence": 0.0}

        # Write learnings to brain
        try:
            for r in worker_results:
                for learning in r.get("learnings", []):
                    brain.remember(
                        content=learning,
                        agent_role=r.get("role", "unknown"),
                        task_description=task,
                        confidence=r.get("confidence", 0.5),
                    )
        except Exception:
            pass

        return {
            "task": task,
            "roles": roles,
            "worker_results": worker_results,
            "synthesis": synthesis,
            "duration_ms": int((time.time() - start) * 1000),
        }

    def _log(self, task: str, result: dict):
        entry = {"timestamp": datetime.utcnow().isoformat(), "task": task, "result": result}
        with open(self.history_path, "a") as f:
            f.write(json.dumps(entry) + "\n")


# ═══════════════════════════════════════════════════════════
# FastAPI + Upstash Workflow Endpoint
# ═══════════════════════════════════════════════════════════

web_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("fastapi[standard]", "uvicorn", "upstash-workflow", "pydantic", "upstash-vector")
)

@app.function(image=web_image, max_containers=10, secrets=[upstash_secrets])
@modal.asgi_app()
def web():
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
    from upstash_workflow.fastapi import Serve

    api = FastAPI(title="Swarm Workers")
    serve = Serve(api)

    @serve.post("/workflow/orchestrate")
    async def orchestrate_workflow(ctx):
        payload = ctx.payload
        task = payload.get("task", "")
        roles = payload.get("roles", ["researcher", "coder", "reviewer"])

        async def query_brain():
            brain = SwarmBrain()
            return brain.get_context_string(task, top_k=3)

        context = await ctx.run("query-swarm-brain", query_brain)

        async def run_agents():
            worker = AgentServer()
            return await worker.run_orchestration.remote.aio(task=task, roles=roles)

        final = await ctx.run("run-orchestration", run_agents)

        async def write_brain():
            brain = SwarmBrain()
            brain.remember(
                content=final.get("synthesis", {}).get("answer", ""),
                agent_role="orchestrator",
                task_description=task,
                confidence=final.get("synthesis", {}).get("confidence", 0.5),
                tags=["workflow", "orchestration"],
            )

        await ctx.run("write-to-brain", write_brain)

    @api.post("/api/run")
    async def run_task(request: Request):
        body = await request.json()
        worker = AgentServer()
        result = await worker.run_agent.remote.aio(
            task=body.get("task", ""),
            role=body.get("role", "assistant"),
        )
        return JSONResponse(content=result)

    @api.post("/api/orchestrate")
    async def orchestrate_task(request: Request):
        body = await request.json()
        worker = AgentServer()
        result = await worker.run_orchestration.remote.aio(
            task=body.get("task", ""),
            roles=body.get("roles"),
        )
        return JSONResponse(content=result)

    @api.get("/health")
    async def health():
        return {"status": "ok", "service": "swarm-workers"}

    return api


# ═══════════════════════════════════════════════════════════
# Local entrypoint
# ═══════════════════════════════════════════════════════════

@app.local_entrypoint()
def main(task: str = "Explain the benefits of serverless agent swarms", orchestrate: bool = True):
    print(f"🐝 Swarm: {task}\n")
    worker = AgentServer()
    if orchestrate:
        result = worker.run_orchestration.remote(task=task)
        print(f"{'='*60}")
        print(f"📋 Synthesis: {result['synthesis']['answer'][:200]}...")
        print(f"⏱  Duration: {result['duration_ms']}ms")
    else:
        result = worker.run_agent.remote(task=task, role="assistant")
        print(f"📋 Result: {result['answer'][:200]}...")
