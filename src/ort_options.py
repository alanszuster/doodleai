"""Shared onnxruntime session options.

onnxruntime picks its own thread count by default (``intra_op_num_threads = 0``). The models
here are tiny (64x64 input), so extra threads cost more than they save: on the shared 2 vCPU
Space the same inference was seen taking anywhere from 11 ms to ~950 ms. One intra-op thread per
session keeps latency predictable, and requests still run side by side because the server
serves them from several threads.

Override with ``ORT_INTRA_OP_THREADS`` (a positive integer; ``0`` restores onnxruntime's choice).
"""

import logging
import os

import onnxruntime as ort

logger = logging.getLogger(__name__)

DEFAULT_INTRA_OP_THREADS = 1


def intra_op_threads():
    raw = os.getenv("ORT_INTRA_OP_THREADS", "").strip()
    if not raw:
        return DEFAULT_INTRA_OP_THREADS
    try:
        value = int(raw)
    except ValueError:
        value = -1
    if value < 0:
        logger.warning("Ignoring invalid ORT_INTRA_OP_THREADS=%r", raw)
        return DEFAULT_INTRA_OP_THREADS
    return value


def session_options():
    options = ort.SessionOptions()
    options.intra_op_num_threads = intra_op_threads()
    return options
