"""Explicit working-memory and output-space guards for bounded full-corpus jobs."""

import logging
import math
from pathlib import Path
import shutil

logger = logging.getLogger(__name__)


def check_memory(required_bytes, budget_mb=None):
    logger.info("Estimated working buffers: %.1f MiB (model/FAISS scratch are additional)", required_bytes / 2**20)
    if budget_mb is not None:
        if isinstance(budget_mb, bool) or not isinstance(budget_mb, (int, float)) or not math.isfinite(budget_mb) or budget_mb <= 0:
            raise ValueError("memory_budget_mb must be positive")
        if required_bytes > budget_mb * 2**20:
            raise ValueError("working buffers exceed memory budget; reduce embedding file/shard/query batch size")


def check_disk(path, required_bytes):
    existing = Path(path).resolve()
    while not existing.exists():
        existing = existing.parent
    if shutil.disk_usage(existing).free < required_bytes:
        raise OSError(f"insufficient disk space: need at least {required_bytes / 2**30:.2f} GiB for pending vector payloads")
