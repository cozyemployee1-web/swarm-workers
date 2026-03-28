"""Swarm configuration — credentials and defaults."""

import os
from pathlib import Path

# Load from .env if running locally
ENV_PATH = Path(__file__).parent.parent / ".env"
if ENV_PATH.exists():
    for line in ENV_PATH.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip('"'))


# ─── Upstash Redis ───
REDIS_URL = os.environ["UPSTASH_REDIS_REST_URL"]
REDIS_TOKEN = os.environ["UPSTASH_REDIS_REST_TOKEN"]

# ─── Upstash Vector (swarm brain) ───
VECTOR_URL = os.environ["UPSTASH_VECTOR_REST_URL"]
VECTOR_TOKEN = os.environ["UPSTASH_VECTOR_REST_TOKEN"]

# ─── Upstash QStash (task queue) ───
QSTASH_URL = os.environ.get("QSTASH_URL", "")
QSTASH_TOKEN = os.environ.get("QSTASH_TOKEN", "")
QSTASH_CURRENT_SIGNING_KEY = os.environ.get("QSTASH_CURRENT_SIGNING_KEY", "")
QSTASH_NEXT_SIGNING_KEY = os.environ.get("QSTASH_NEXT_SIGNING_KEY", "")

# ─── Modal ───
MODAL_APP_NAME = "swarm-workers"

# ─── Model Config ───
DEFAULT_MODEL = "qwen2.5:3b"
DEFAULT_GPU = "A10G"
WORKER_TIMEOUT = 300  # seconds
SCALEDOWN_WINDOW = 600  # keep warm 10min after last request
