"""Swarm Brain — shared semantic memory via Upstash Vector.

Every agent reads from and writes to this shared knowledge base.
Intelligence lives here, not in any single agent.
"""

from __future__ import annotations
import hashlib
import json
from datetime import datetime
from typing import Optional

from upstash_vector import Index

from config import VECTOR_URL, VECTOR_TOKEN
from schemas import SwarmMemory, TaskResult


class SwarmBrain:
    """Shared semantic memory for the agent swarm."""

    def __init__(self):
        self.index = Index(url=VECTOR_URL, token=VECTOR_TOKEN)

    def remember(
        self,
        content: str,
        agent_role: str,
        task_description: str,
        confidence: float = 0.8,
        tags: list[str] | None = None,
    ) -> str:
        """Write a memory to the swarm brain.

        Returns the vector ID.
        """
        memory = SwarmMemory(
            id=self._make_id(content),
            content=content,
            agent_role=agent_role,
            task_description=task_description,
            confidence=confidence,
            tags=tags or [],
        )

        self.index.upsert(
            vectors=[
                {
                    "id": memory.id,
                    "data": f"{task_description}\n\n{content}",
                    "metadata": {
                        "agent_role": agent_role,
                        "task_description": task_description,
                        "confidence": confidence,
                        "timestamp": memory.timestamp,
                        "tags": json.dumps(tags or []),
                    },
                }
            ]
        )
        return memory.id

    def recall(
        self,
        query: str,
        top_k: int = 5,
        min_confidence: float = 0.0,
        role_filter: Optional[str] = None,
    ) -> list[dict]:
        """Query the swarm brain for relevant context.

        Returns list of {content, confidence, agent_role, timestamp}.
        """
        filter_str = None
        if role_filter:
            filter_str = f"agent_role = '{role_filter}'"

        results = self.index.query(
            data=query,
            top_k=top_k,
            filter=filter_str,
            include_metadata=True,
        )

        memories = []
        for match in results:
            meta = match.metadata or {}
            if meta.get("confidence", 0) >= min_confidence:
                memories.append({
                    "id": match.id,
                    "score": match.score,
                    "content": meta.get("task_description", ""),
                    "agent_role": meta.get("agent_role", "unknown"),
                    "confidence": meta.get("confidence", 0),
                    "timestamp": meta.get("timestamp", ""),
        })

        return memories

    def remember_result(
        self,
        task: str,
        result: TaskResult,
        agent_role: str,
        tags: list[str] | None = None,
    ) -> str:
        """Convenience: store a TaskResult in the brain."""
        return self.remember(
            content=result.answer,
            agent_role=agent_role,
            task_description=task,
            confidence=result.confidence,
            tags=(tags or []) + result.tags,
        )

    def get_context_string(
        self,
        query: str,
        top_k: int = 3,
    ) -> str:
        """Get relevant context as a formatted string for prompts."""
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

    @staticmethod
    def _make_id(content: str) -> str:
        """Deterministic ID from content."""
        return hashlib.sha256(content.encode()).hexdigest()[:16]
