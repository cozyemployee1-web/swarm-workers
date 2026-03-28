"""Task Queue — trigger Upstash Workflow from OpenClaw.

Usage from OpenClaw:
    from swarm.queue import dispatch_task
    result = dispatch_task("Research TurboQuant", roles=["researcher"])
"""

from __future__ import annotations
import httpx
from datetime import datetime
from typing import Optional

from config import QSTASH_URL, QSTASH_TOKEN


def dispatch_workflow(
    task: str,
    modal_endpoint: str,
    roles: list[str] | None = None,
    retries: int = 3,
) -> dict:
    """Trigger a durable workflow via QStash.

    Args:
        task: The task to execute
        modal_endpoint: The Modal web endpoint URL
        roles: Worker roles for fan-out
        retries: Auto-retries on failure
    """
    body = {
        "task": task,
        "roles": roles or ["researcher", "coder", "reviewer"],
        "timestamp": datetime.utcnow().isoformat(),
    }

    headers = {
        "Authorization": f"Bearer {QSTASH_TOKEN}",
        "Content-Type": "application/json",
        "Upstash-Retry": str(retries),
    }

    with httpx.Client() as client:
        resp = client.post(
            f"{QSTASH_URL or 'https://qstash.upstash.io'}/v2/publish/{modal_endpoint}/workflow/orchestrate",
            headers=headers,
            json=body,
        )
        resp.raise_for_status()
        return resp.json()


def dispatch_direct(
    task: str,
    modal_endpoint: str,
    roles: list[str] | None = None,
) -> dict:
    """Direct API call (no workflow durability)."""
    body = {
        "task": task,
        "roles": roles or ["researcher", "coder", "reviewer"],
    }

    with httpx.Client() as client:
        resp = client.post(
            f"{modal_endpoint}/api/orchestrate",
            json=body,
        )
        resp.raise_for_status()
        return resp.json()


def schedule_recurring(
    task: str,
    modal_endpoint: str,
    cron: str = "0 */6 * * *",
    roles: list[str] | None = None,
) -> dict:
    """Schedule a recurring swarm task via QStash cron.

    Examples:
        "0 */6 * * *"  — every 6 hours
        "0 9 * * 1"     — every Monday 9am
    """
    body = {
        "task": task,
        "roles": roles or ["researcher", "coder", "reviewer"],
    }

    headers = {
        "Authorization": f"Bearer {QSTASH_TOKEN}",
        "Content-Type": "application/json",
        "Upstash-Cron": cron,
    }

    with httpx.Client() as client:
        resp = client.post(
            f"{QSTASH_URL or 'https://qstash.upstash.io'}/v2/schedules/{modal_endpoint}/workflow/orchestrate",
            headers=headers,
            json=body,
        )
        resp.raise_for_status()
        return resp.json()
