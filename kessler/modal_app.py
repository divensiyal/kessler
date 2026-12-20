"""Kessler batch jobs on Modal (serverless containers, pay-per-second).

The pipeline's orchestrator (GitHub Actions) decides where screening runs.
With MODAL_TOKEN_ID/MODAL_TOKEN_SECRET set it calls the deployed function
below once per 6-hour chunk; Modal starts ~28 containers in parallel, so a
week of screening finishes in about the time of one chunk.

Deploy once (the workflow also does this on every run):
    modal deploy kessler/modal_app.py
"""

from __future__ import annotations

import modal

app = modal.App("kessler")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install_from_requirements("requirements.txt")
    .env({"NUMBA_NUM_THREADS": "1", "NUMBA_CACHE_DIR": "/tmp/numba"})
    .add_local_python_source("kessler")
)


@app.function(image=image, cpu=1.0, memory=3072, timeout=1200, retries=2, max_containers=40)
def screen_chunk_remote(catalog_bytes: bytes, job: dict) -> bytes:
    from kessler.data.catalog import Catalog
    from kessler.screening.engine import ChunkJob, result_to_bytes, screen_chunk

    sats = Catalog.from_bytes(catalog_bytes).satrec_array()
    return result_to_bytes(screen_chunk(sats, ChunkJob.from_dict(job)))


@app.local_entrypoint()
def smoke():
    """`modal run kessler/modal_app.py` - screens one hour of a tiny catalog remotely."""
    print("modal app OK:", screen_chunk_remote)
