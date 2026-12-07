import json
import multiprocessing
import os
import time
from datetime import datetime, timezone
from functools import lru_cache

from chris_adiat_adapter import __version__
from chris_adiat_adapter.analysis import (
    _fit_response_to_byte_limit,
    _max_observations_per_batch,
    _max_observations_per_source,
    _max_result_bytes,
    run_batch,
)
from chris_adiat_adapter.schemas import DETECTOR_CONTROLS_CONTRACT_VERSION

PROGRESS_TOPIC = "adiat-analysis-progress"
DETECTION_SIZING_CONTRACT_VERSION = 1


def run(payload):
    if multiprocessing.current_process().daemon:
        result = _fit_response_to_byte_limit(
            _isolation_failure(payload), _max_result_bytes()
        )
        result["detection_sizing_contract_version"] = DETECTION_SIZING_CONTRACT_VERSION
        result["detector_controls_contract_version"] = (
            DETECTOR_CONTROLS_CONTRACT_VERSION
        )
        return result
    started_at = time.time()
    worker = _dask_worker()
    # Preserve the complete domain-bounded logical result at the public worker
    # boundary. Dask progress carries source chunks, while CHRIS owns downstream
    # encoding, transport, checkpoint acceptance, and durable persistence.
    result = run_batch(
        payload,
        progress_callback=_progress_callback(worker, payload),
        apply_result_byte_limit=False,
        cancellation_check=_cancellation_check(worker),
    )
    result.setdefault("metadata", {}).update(
        _worker_metadata(
            started_at,
            time.time() - started_at,
            worker,
            parquet_persistence=_uses_parquet_persistence(payload),
        )
    )
    result["detection_sizing_contract_version"] = DETECTION_SIZING_CONTRACT_VERSION
    result["detector_controls_contract_version"] = DETECTOR_CONTROLS_CONTRACT_VERSION
    return result


def _cancellation_check(worker):
    """Stop the isolated child when Dask releases this exact executing task.

    Cancelling a Dask Future cannot interrupt a Python worker thread. The
    parent polls its owning TaskState and terminates the separate computation
    process; it never cancels a different task or the whole worker.
    """
    if worker is None:
        return None
    task_key = worker.get_current_task()

    def cancelled():
        task = worker.state.tasks.get(task_key)
        return task is None or task.state not in {
            "executing",
            "long-running",
            "resumed",
        }

    return cancelled


def _uses_parquet_persistence(payload):
    request = payload.get("request") if isinstance(payload, dict) else None
    persistence = request.get("persistence") if isinstance(request, dict) else None
    return isinstance(persistence, dict) and persistence.get("mode") == "parquet"


def _dask_worker():
    try:
        from distributed import get_worker

        return get_worker()
    except (ImportError, ValueError):
        return None


def _noop_progress(_event):
    return None


@lru_cache(maxsize=1)
def _progress_client():
    import boto3
    from botocore.config import Config

    return boto3.client(
        "sqs",
        config=Config(
            connect_timeout=2,
            read_timeout=3,
            retries={"total_max_attempts": 2},
            ignore_configured_endpoint_urls=True,
        ),
    )


def _progress_callback(worker, payload):
    if worker is None:
        return _noop_progress

    queue_url = os.environ.get("CHRIS_ADIAT_SQS_PROGRESS_QUEUE_URL")
    generation = payload.get("lease_generation") if isinstance(payload, dict) else None

    def callback(event):
        if queue_url and type(generation) is int and generation > 0:
            try:
                if (
                    event["task_id"] == payload["task_id"]
                    and event["attempt_id"] == payload["attempt_id"]
                ):
                    _publish_checkpoint(queue_url, generation, event)
                    return
            except Exception:
                # The existing scheduler publisher can retry a checkpoint.
                # PostgreSQL rejects duplicate sequence numbers after an ambiguous send.
                pass
        worker.log_event(PROGRESS_TOPIC, event)

    return callback


def _publish_checkpoint(queue_url, generation, event):
    total = int(event.get("total_algorithm_runs") or 0)
    processed = int(event.get("processed_algorithm_runs") or 0)
    if not processed:
        processed = int(event.get("completed_algorithm_runs") or 0) + int(
            event.get("failed_algorithm_runs") or 0
        )
    percent = max(0, min(100, round(processed * 100 / total))) if total > 0 else None
    summary = [str(event.get("event") or "progress")[:128]]
    for field, label in (("source_media_id", "source"), ("algorithm", "algorithm")):
        if event.get(field):
            summary.append(f"{label}={str(event[field])[:128]}")
    _progress_client().send_message(
        QueueUrl=queue_url,
        MessageBody=json.dumps(
            {
                "task_id": event["task_id"],
                "attempt_id": event["attempt_id"],
                "lease_generation": generation,
                "sequence": event["checkpoint_sequence"],
                "stage": "execute_analysis",
                "percent": percent,
                "summary": " ".join(summary),
                "occurred_at": datetime.now(timezone.utc).isoformat(),
            }
        ),
    )


def _worker_metadata(
    started_at,
    duration_seconds,
    worker=None,
    *,
    parquet_persistence=False,
):
    metadata = {
        "worker_started_at_epoch": started_at,
        "worker_duration_seconds": duration_seconds,
        "result_transport": "parquet" if parquet_persistence else "source_chunks",
        "observations_streamed": not parquet_persistence,
        "result_byte_limit_applied": False,
        "max_observations_per_source": _max_observations_per_source(),
        "max_observations_per_batch": _max_observations_per_batch(),
        "max_result_bytes": _max_result_bytes(),
    }
    if worker is None:
        return metadata
    metadata.update(
        {
            "worker_address": str(worker.address),
            "worker_nthreads": int(worker.nthreads),
            "worker_resources": dict(worker.state.total_resources),
        }
    )
    return metadata


def _isolation_failure(payload):
    return {
        "detector_controls_contract_version": DETECTOR_CONTROLS_CONTRACT_VERSION,
        "status": "failed",
        "reason": "isolation_unavailable",
        "result": {
            "service_version": f"chris-adiat-gpl-worker-{__version__}",
            "observations": [],
        },
        "details": {
            "raw_observation_count": 0,
            "normalized_observation_count": 0,
            "processed_sources": [],
            "source_failures": [],
            "algorithm_failures": [],
            "truncations": [],
        },
        "metadata": {
            "source_count": 0,
            "processed_source_count": 0,
            "task_id": (
                str(payload.get("task_id"))[:128]
                if isinstance(payload, dict) and payload.get("task_id") is not None
                else None
            ),
            "attempt_id": (
                str((payload.get("metadata") or {}).get("attempt_id"))[:128]
                if isinstance(payload, dict)
                and isinstance(payload.get("metadata"), dict)
                and (payload.get("metadata") or {}).get("attempt_id") is not None
                else None
            ),
        },
        "error": "ADIAT worker requires a non-daemonic Dask worker process",
    }
