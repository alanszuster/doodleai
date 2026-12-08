"""Latency and resilience settings: onnxruntime threads, warm OIDC keys, /health logging, server."""

import logging
import runpy
from pathlib import Path

import pytest

import auth
import ort_options
from app import app, limiter
from oidc import AUDIENCE, ISSUER, SUBJECT


class StopLoop(Exception):
    """Raised by the fake sleep to leave the refresher's endless loop."""


class FakeKeys:
    def __init__(self, failures=0):
        self.calls = []
        self.failures = failures

    def get_signing_keys(self, refresh=False):
        self.calls.append(refresh)
        if self.failures:
            self.failures -= 1
            raise auth.jwt.PyJWKClientConnectionError("network down")
        return []


@pytest.fixture
def client():
    app.config["TESTING"] = True
    previous = limiter.enabled
    limiter.enabled = False
    try:
        with app.test_client() as test_client:
            yield test_client
    finally:
        limiter.enabled = previous


# --- onnxruntime threads ---------------------------------------------------------------------


def test_sessions_use_one_intra_op_thread_by_default(monkeypatch):
    monkeypatch.delenv("ORT_INTRA_OP_THREADS", raising=False)
    assert ort_options.session_options().intra_op_num_threads == 1


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("2", 2), ("0", 0), (" 3 ", 3), ("", 1), ("-1", 1), ("many", 1)],
)
def test_intra_op_threads_can_be_overridden_and_bad_values_fall_back(monkeypatch, raw, expected):
    monkeypatch.setenv("ORT_INTRA_OP_THREADS", raw)
    assert ort_options.session_options().intra_op_num_threads == expected


def test_the_loaded_model_session_really_got_the_options():
    from app import get_classifier

    session = get_classifier().model
    assert session.get_session_options().intra_op_num_threads == 1


# --- OIDC keys stay warm ---------------------------------------------------------------------


def test_refresher_fetches_with_refresh_and_waits_the_long_interval(monkeypatch):
    keys, waits = FakeKeys(), []
    monkeypatch.setattr(auth, "_get_jwks_client", lambda _issuer: keys)

    def fake_sleep(seconds):
        waits.append(seconds)
        if len(waits) == 2:
            raise StopLoop

    monkeypatch.setattr(auth.time, "sleep", fake_sleep)
    with pytest.raises(StopLoop):
        auth._refresh_jwks_forever(ISSUER)
    assert keys.calls == [True, True]  # refresh=True: it must really hit the network
    assert waits == [auth.JWKS_REFRESH_SECONDS] * 2


def test_refresher_survives_a_failed_fetch_and_retries_soon(monkeypatch, caplog):
    keys, waits = FakeKeys(failures=1), []
    monkeypatch.setattr(auth, "_get_jwks_client", lambda _issuer: keys)

    def fake_sleep(seconds):
        waits.append(seconds)
        if len(waits) == 2:
            raise StopLoop

    monkeypatch.setattr(auth.time, "sleep", fake_sleep)
    with caplog.at_level(logging.WARNING, logger="auth"), pytest.raises(StopLoop):
        auth._refresh_jwks_forever(ISSUER)
    assert waits == [auth.JWKS_RETRY_SECONDS, auth.JWKS_REFRESH_SECONDS]
    assert "Could not refresh the OIDC signing keys" in caplog.text


def test_refresh_happens_well_before_the_cache_expires():
    assert auth.JWKS_RETRY_SECONDS < auth.JWKS_REFRESH_SECONDS < auth.JWKS_CACHE_SECONDS


def test_refresher_does_not_start_without_oidc_configuration(monkeypatch):
    for name in ("OIDC_ISSUER", "OIDC_AUDIENCE", "OIDC_ALLOWED_SUBJECTS"):
        monkeypatch.delenv(name, raising=False)
    assert auth.start_jwks_refresher() is None


def test_refresher_starts_as_a_daemon_thread_when_oidc_is_configured(monkeypatch):
    monkeypatch.setenv("OIDC_ISSUER", ISSUER)
    monkeypatch.setenv("OIDC_AUDIENCE", AUDIENCE)
    monkeypatch.setenv("OIDC_ALLOWED_SUBJECTS", SUBJECT)
    started = []
    monkeypatch.setattr(auth, "_refresh_jwks_forever", lambda issuer: started.append(issuer))
    thread = auth.start_jwks_refresher()
    thread.join(timeout=5)
    assert thread.daemon and started == [ISSUER]


# --- /health is visible in the log when it comes from outside ---------------------------------


def health_lines(caplog):
    return [r.getMessage() for r in caplog.records if "path=/health" in r.getMessage()]


def test_external_health_requests_are_logged(client, caplog):
    with caplog.at_level(logging.INFO, logger="doodleai"):
        response = client.get("/health", environ_overrides={"REMOTE_ADDR": "203.0.113.7"})
    assert response.status_code == 200
    assert len(health_lines(caplog)) == 1 and "duration_ms=" in health_lines(caplog)[0]


def test_the_containers_own_healthcheck_is_only_logged_at_debug(client, caplog):
    with caplog.at_level(logging.INFO, logger="doodleai"):
        client.get("/health", environ_overrides={"REMOTE_ADDR": "127.0.0.1"})
    assert health_lines(caplog) == []
    with caplog.at_level(logging.DEBUG, logger="doodleai"):
        client.get("/health", environ_overrides={"REMOTE_ADDR": "127.0.0.1"})
    assert len(health_lines(caplog)) == 1


def test_every_other_request_is_logged_at_info(client, caplog):
    with caplog.at_level(logging.INFO, logger="doodleai"):
        client.get("/status", environ_overrides={"REMOTE_ADDR": "127.0.0.1"})  # 401, local
        client.get("/no-such-route")  # 404
    lines = [r.getMessage() for r in caplog.records if "request_id=" in r.getMessage()]
    assert any("path=/status" in line and "status=401" in line for line in lines)
    assert any("path=/no-such-route" in line and "status=404" in line for line in lines)


# --- server settings ------------------------------------------------------------------------


def test_gunicorn_serves_requests_from_threads_in_a_single_worker():
    path = Path(__file__).resolve().parents[1] / "src" / "gunicorn.conf.py"
    settings = runpy.run_path(str(path))
    assert settings["workers"] == 1  # the rate limiter's counters live in this one process
    assert settings["worker_class"] == "gthread"
    assert settings["threads"] > 1
