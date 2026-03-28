"""Pydantic schemas for typed agent output."""

from __future__ import annotations
from pydantic import BaseModel, Field
from datetime import datetime
from typing import Optional


class TaskResult(BaseModel):
    """Standard typed output from any swarm worker."""
    answer: str = Field(description="The primary answer or result")
    learnings: list[str] = Field(
        default_factory=list,
        description="Key learnings to write back to the swarm brain",
    )
    confidence: float = Field(
        default=0.8, ge=0.0, le=1.0,
        description="Confidence in the answer (0-1)",
    )
    tools_used: list[str] = Field(
        default_factory=list,
        description="Tools or resources consulted",
    )


class SynthesisResult(BaseModel):
    """Combined output from orchestrator."""
    answer: str
    key_findings: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    confidence: float = 0.8


class SwarmMemory(BaseModel):
    """An entry stored in the swarm brain (Upstash Vector)."""
    id: str
    content: str
    agent_role: str
    task_description: str
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    confidence: float = 0.8
    tags: list[str] = Field(default_factory=list)


class OrchestratorResult(BaseModel):
    """Output from the fan-out orchestrator."""
    task: str
    roles: list[str]
    worker_results: list[TaskResult]
    synthesis: SynthesisResult
    duration_ms: int = 0


class WorkerConfig(BaseModel):
    """Configuration for a swarm worker."""
    role: str = Field(description="Worker role (researcher, coder, reviewer, etc.)")
    model: str = "qwen2.5:3b"
    gpu: str = "A10G"
    system_prompt: Optional[str] = None


# Default swarm roles
DEFAULT_ROLES = [
    WorkerConfig(
        role="researcher",
        system_prompt="You are a research agent. Gather information, analyze sources, and provide well-sourced findings.",
    ),
    WorkerConfig(
        role="coder",
        system_prompt="You are a coding agent. Write clean, tested, well-documented code. Prefer Python.",
    ),
    WorkerConfig(
        role="reviewer",
        system_prompt="You are a critical reviewer. Identify issues, edge cases, and suggest improvements.",
    ),
]
