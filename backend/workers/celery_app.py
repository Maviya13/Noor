"""
Celery application — configured to use Redis as broker and result backend.

Start the worker:
  celery -A workers.celery_app worker -Q research --loglevel=info

The worker must be started from the backend/ directory so that
app.* imports resolve correctly.
"""

from celery import Celery

from app.core.config import settings

celery_app = Celery(
    "noor",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["workers.tasks"],
)

celery_app.conf.update(
    # Serialisation
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],

    # Timezone
    timezone="UTC",
    enable_utc=True,

    # Reliability
    task_track_started=True,
    task_acks_late=True,          # ack after the task completes (not on receipt)
    worker_prefetch_multiplier=1, # one task at a time per worker — prevents starvation

    # Routing
    task_routes={
        "workers.tasks.generate_report_task": {"queue": "research"},
    },

    # Result expiry — keep results for 24 hours
    result_expires=86400,
)
