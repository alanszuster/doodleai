"""Gunicorn settings.

One worker on purpose: the rate limiter keeps its counters in memory, so more
workers would each get their own budget. The model is loaded in the worker (no
``preload_app``), so no inference session crosses a fork.

Several threads in that one worker, so a slow request or an idle connection never blocks the
others (health probes included). The limiter's memory storage is lock-protected, the classifier
only reads shared state while predicting, and each onnxruntime session runs on one thread (see
``ort_options.py``). The ``gthread`` worker also supports keep-alive, which ``sync`` ignores.
"""

bind = "0.0.0.0:8080"
workers = 1
worker_class = "gthread"
threads = 4
timeout = 30
graceful_timeout = 20
keepalive = 5
limit_request_line = 4094
limit_request_fields = 50
accesslog = None  # the app logs every request itself (with request id and duration)
errorlog = "-"
