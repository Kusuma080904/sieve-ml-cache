"""Unit, concurrency, TTL, and HTTP API round-trip tests for ProductionCache & demo_server."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import threading
import time
from urllib.request import Request, urlopen

from cache_sim.production import ProductionCache
from demo_server import create_server


def test_production_cache_crud_and_ttl() -> None:
    c = ProductionCache(capacity=20, policy="sieve_ml_v2")
    assert c.get("missing") is None
    c.put("k1", {"name": "alpha"}, ttl=0.15)
    assert c.get("k1") == {"name": "alpha"}
    time.sleep(0.20)
    assert c.get("k1") is None
    assert c.expired_count >= 1
    assert c.delete("k1") is False
    c.put("k2", "val2")
    assert c.delete("k2") is True
    assert c.get("k2") is None


def test_production_cache_decorator() -> None:
    c = ProductionCache(capacity=32, policy="sieve_ml_v2")
    calls = 0

    @c.cached(ttl=10.0)
    def compute(x: int) -> int:
        nonlocal calls
        calls += 1
        return x * x

    assert compute(5) == 25
    assert compute(5) == 25
    assert calls == 1


def test_production_cache_thread_safety() -> None:
    c = ProductionCache(capacity=60, policy="sieve_ml_v2")

    def worker(tid: int) -> None:
        for i in range(150):
            k = f"item:{(i + tid * 7) % 80}"
            if c.get(k) is None:
                c.put(k, f"v-{tid}-{i}")

    with ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(worker, range(6)))

    st = c.stats()
    assert st["requests"] >= 900
    assert st["cached_objects"] <= 60


def test_demo_server_http_round_trip() -> None:
    srv = create_server(host="127.0.0.1", port=0, capacity=40)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}"
        # 1. Dashboard HTML
        with urlopen(base + "/", timeout=5) as r:
            assert r.status == 200
            assert b"SIEVE-ML v2" in r.read()

        # 2. PUT -> GET -> DELETE
        req_put = Request(
            base + "/api/item",
            data=json.dumps({"key": "demo:1", "value": "ok", "ttl": 30}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_put, timeout=5) as r:
            assert json.loads(r.read())["stored"] is True

        with urlopen(base + "/api/item?key=demo:1", timeout=5) as r:
            body = json.loads(r.read())
            assert body["hit"] is True and body["value"] == "ok"

        req_del = Request(base + "/api/item?key=demo:1", method="DELETE")
        with urlopen(req_del, timeout=5) as r:
            assert json.loads(r.read())["deleted"] is True

        # 3. Simulate small burst & verify stats
        req_sim = Request(
            base + "/api/simulate",
            data=json.dumps({"workload": "zipf", "count": 300}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_sim, timeout=15) as r:
            sim_body = json.loads(r.read())
            assert sim_body["stats"]["sieve_ml_v2"]["requests"] >= 300
    finally:
        srv.shutdown()
        srv.server_close()
