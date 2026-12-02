#!/usr/bin/env python3
"""SoCLaaS Subagent Parallel Researcher.

Dispatches parallel research subagents where each subagent handles:
- Exactly one channel ('consensus', 'ntu_library', 'nus_library', 'verified_web')
- Exactly one query

Subagents can be invoked via:
1. Headless SoCLaaS Codex (`qwen3.8:27b` at `xhigh` reasoning effort)
2. Concurrent subagent runner with SQLite WAL transaction isolation

Both modes enforce:
- Deduplication against central `corpus.db` (URL, DOI, slug, title)
- Dense proposition extraction and graph ingestion into `corpus_synthesis.db`
- Verifiable output logs and metrics
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from .config import HOME, TASKS_DIR

from .frontier_expander import ActiveFrontierExpander, SearchQuery

logger = logging.getLogger("soclaas_researcher")


@dataclass
class SoCLaaSResearchTask:
    """Represents a single query + single channel task assigned to one subagent."""
    task_id: str
    query: str
    channel: str
    domain: str
    iteration: int
    output_file: str
    created_at: str
    status: str = "pending"
    new_docs_count: int = 0
    duplicates_count: int = 0
    claims_count: int = 0
    error_message: Optional[str] = None
    execution_time_s: float = 0.0


def run_single_subagent(
    task: SoCLaaSResearchTask,
    expander: Optional[ActiveFrontierExpander] = None,
    use_codex: bool = False,
    timeout_s: int = 90,
) -> SoCLaaSResearchTask:
    """Executes a research assignment for a single channel and single query."""
    start_t = time.time()
    task.status = "running"
    out_path = Path(task.output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if use_codex:
        # Launch SoCLaaS Codex subagent
        brief = (
            f"You are a SoCLaaS Research Subagent. Your assignment is to research a single channel "
            f"for a single query.\n"
            f"Query: {task.query}\n"
            f"Channel: {task.channel}\n"
            f"Domain: {task.domain}\n"
            f"Run command: python -m corpus_synthesis research-task --query \"{task.query}\" "
            f"--channel \"{task.channel}\" --domain \"{task.domain}\" --output \"{task.output_file}\"\n"
            f"Verify that {task.output_file} exists, verify claims extracted, and summarize findings."
        )
        TASKS_DIR.mkdir(parents=True, exist_ok=True)
        task_handover = TASKS_DIR / f"{task.task_id}_brief.txt"
        task_handover.write_text(brief, encoding="utf-8")

        cmd = [
            "codex", "exec",
            "-m", "qwen3.8:27b",
            "-c", 'model_reasoning_effort="xhigh"',
            "-c", "sandbox_workspace_write.network_access=true",
            "-s", "workspace-write",
            "--approve-for-me",
            "--skip-git-repo-check",
            brief,
        ]
        try:
            # On Windows, pass stdin=subprocess.DEVNULL to avoid stdin blocking
            proc = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=str(HOME),
            )
            if out_path.exists():
                res_data = json.loads(out_path.read_text(encoding="utf-8"))
                task.status = "completed"
                task.new_docs_count = res_data.get("new_docs_count", 0)
                task.duplicates_count = res_data.get("duplicates_count", 0)
                task.claims_count = res_data.get("claims_extracted", 0)
            else:
                # Fallback to direct Python runner if Codex did not write output
                logger.warning(f"Codex subagent did not write output file; falling back to direct runner: {proc.stderr[:200]}")
                _run_direct_research(task, expander)
        except Exception as e:
            logger.warning(f"Codex subagent execution encountered error; falling back to direct runner: {e}")
            _run_direct_research(task, expander)
    else:
        # Direct concurrent subagent execution
        _run_direct_research(task, expander)

    task.execution_time_s = round(time.time() - start_t, 2)
    return task


def _run_direct_research(task: SoCLaaSResearchTask, expander: Optional[ActiveFrontierExpander]) -> None:
    """Executes the research task directly via ActiveFrontierExpander."""
    eng = expander or ActiveFrontierExpander()
    try:
        res = eng.research_single_task(
            query=task.query,
            channel=task.channel,
            domain=task.domain,
            limit=2,
            output_path=task.output_file,
        )
        task.status = "completed"
        task.new_docs_count = res.get("new_docs_count", 0)
        task.duplicates_count = res.get("duplicates_count", 0)
        task.claims_count = res.get("claims_extracted", 0)
    except Exception as e:
        task.status = "failed"
        task.error_message = str(e)
        logger.error(f"Direct research failed for '{task.query}' on '{task.channel}': {e}")


def dispatch_parallel_soclaas_research(
    queries: List[SearchQuery],
    expander: Optional[ActiveFrontierExpander] = None,
    max_workers: int = 5,
    use_codex: bool = False,
) -> Tuple[List[SoCLaaSResearchTask], Dict[str, Any]]:
    """Dispatches a batch of queries across parallel subagents (one subagent per channel & query)."""
    now_iso = datetime.now(timezone.utc).isoformat()
    tasks: List[SoCLaaSResearchTask] = []

    for i, q in enumerate(queries, 1):
        tid = f"soclaas_task_{int(time.time())}_{i}_{q.channel}"
        out_f = str(TASKS_DIR / f"{tid}_result.json")
        tasks.append(SoCLaaSResearchTask(
            task_id=tid,
            query=q.query_text,
            channel=q.channel,
            domain=q.domain,
            iteration=q.iteration,
            output_file=out_f,
            created_at=now_iso,
        ))

    logger.info(f"Dispatching {len(tasks)} parallel subagent tasks (concurrency limit: {max_workers})...")
    active_expander = expander or ActiveFrontierExpander()

    results: List[SoCLaaSResearchTask] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {
            executor.submit(run_single_subagent, t, active_expander, use_codex): t
            for t in tasks
        }
        for future in concurrent.futures.as_completed(future_map):
            completed_task = future.result()
            results.append(completed_task)

    # Aggregate metrics
    total_new = sum(t.new_docs_count for t in results)
    total_dupes = sum(t.duplicates_count for t in results)
    total_claims = sum(t.claims_count for t in results)
    completed_count = sum(1 for t in results if t.status == "completed")

    summary = {
        "tasks_dispatched": len(tasks),
        "tasks_completed": completed_count,
        "total_new_docs": total_new,
        "total_duplicates_skipped": total_dupes,
        "total_claims_extracted": total_claims,
    }
    return results, summary
