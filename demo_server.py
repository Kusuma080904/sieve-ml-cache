"""Zero-dependency live web demo server for Production SIEVE-ML v2 cache.

Launch:
    python demo_server.py --port 8080 --capacity 140
Then open http://localhost:8080 in your browser.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import time
from typing import Dict
from urllib.parse import parse_qs, urlparse

import numpy as np

from cache_sim.production import ProductionCache


class DemoCacheCluster:
    """Runs SIEVE-ML v2 side-by-side against SIEVE, W-TinyLFU, and LRU on live traffic."""

    def __init__(self, capacity: int = 140) -> None:
        self.capacity = int(capacity)
        self.caches: Dict[str, ProductionCache] = {
            "sieve_ml_v2": ProductionCache(capacity, policy="sieve_ml_v2", window_size=200, seed=42),
            "wtinylfu": ProductionCache(capacity, policy="wtinylfu", window_size=200, seed=42),
            "sieve": ProductionCache(capacity, policy="sieve", window_size=200, seed=42),
            "lru": ProductionCache(capacity, policy="lru", window_size=200, seed=42),
        }
        self._rng = np.random.default_rng(42)
        self._scan_id = 100_000
        self._loop_cur = 0
        self._phase_offset = 0

    def all_stats(self) -> dict:
        return {k: c.stats() for k, c in self.caches.items()}

    def reset(self) -> None:
        for c in self.caches.values():
            c.clear()
        self._rng = np.random.default_rng(42)
        self._scan_id = 100_000
        self._loop_cur = 0
        self._phase_offset = 0

    def simulate_burst(self, workload: str, count: int) -> dict:
        count = max(1, min(10_000, int(count)))
        rng = self._rng
        n_obj = 1_000
        ranks = np.arange(1, n_obj + 1, dtype=np.float64)
        probs = np.power(ranks, -0.92)
        probs /= probs.sum()

        keys = []
        if workload == "zipf":
            keys = rng.choice(n_obj, size=count, replace=True, p=probs).tolist()
        elif workload == "loop":
            for _ in range(count):
                if rng.random() < 0.10:
                    keys.append(self._scan_id)
                    self._scan_id += 1
                else:
                    keys.append(50_000 + (self._loop_cur % 180))
                    self._loop_cur += 1
        elif workload == "scan":
            hot = rng.choice(n_obj, size=count, replace=True, p=probs)
            for i in range(count):
                if rng.random() < 0.60:
                    keys.append(self._scan_id)
                    self._scan_id += 1
                else:
                    keys.append(int(hot[i]))
        elif workload == "drift":
            self._phase_offset += 10_000
            perm = rng.permutation(n_obj) + self._phase_offset
            raw = rng.choice(n_obj, size=count, replace=True, p=probs)
            keys = perm[raw].tolist()
        else:
            keys = rng.choice(n_obj, size=count, replace=True, p=probs).tolist()

        t0 = time.perf_counter()
        for k in keys:
            key_str = f"obj:{k}"
            for cache in self.caches.values():
                cache.get_or_set(key_str, lambda _k=k: f"payload_{_k}", size_bytes=4096)
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        return {"workload": workload, "count": count, "elapsed_ms": round(elapsed_ms, 1), "stats": self.all_stats()}


def make_handler(cluster: DemoCacheCluster, html_bytes: bytes):
    class CacheHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args) -> None:
            return  # Keep console clean

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return
            if parsed.path == "/api/stats":
                self._send_json(200, cluster.all_stats())
                return
            if parsed.path == "/api/item":
                qs = parse_qs(parsed.query)
                key = qs.get("key", [""])[0]
                if not key:
                    self._send_json(400, {"error": "key query param required"})
                    return
                t0 = time.perf_counter_ns()
                val = cluster.caches["sieve_ml_v2"].get(key, default=None)
                lat_us = (time.perf_counter_ns() - t0) * 1e-3
                self._send_json(200, {"key": key, "hit": val is not None, "value": val, "latency_us": round(lat_us, 2)})
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}

            if parsed.path == "/api/item":
                key = body.get("key")
                value = body.get("value")
                ttl = body.get("ttl")
                if not key:
                    self._send_json(400, {"error": "key is required"})
                    return
                was_hit = cluster.caches["sieve_ml_v2"].put(key, value, ttl=ttl)
                self._send_json(200, {"key": key, "stored": True, "was_hit": was_hit, "ttl": ttl})
                return
            if parsed.path == "/api/simulate":
                res = cluster.simulate_burst(body.get("workload", "zipf"), body.get("count", 1000))
                self._send_json(200, res)
                return
            if parsed.path == "/api/reset":
                cluster.reset()
                self._send_json(200, {"reset": True})
                return
            self._send_json(404, {"error": "not found"})

        def do_DELETE(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/api/item":
                qs = parse_qs(parsed.query)
                key = qs.get("key", [""])[0]
                removed = cluster.caches["sieve_ml_v2"].delete(key) if key else False
                self._send_json(200, {"key": key, "deleted": removed})
                return
            self._send_json(404, {"error": "not found"})

    return CacheHandler


def create_server(host: str = "127.0.0.1", port: int = 8080, capacity: int = 140) -> ThreadingHTTPServer:
    html_path = Path(__file__).resolve().parent / "web" / "index.html"
    html_bytes = html_path.read_bytes()
    cluster = DemoCacheCluster(capacity=capacity)
    return ThreadingHTTPServer((host, port), make_handler(cluster, html_bytes))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the live SIEVE-ML v2 Web Demo Server.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--capacity", type=int, default=140)
    args = parser.parse_args()

    server = create_server(host=args.host, port=args.port, capacity=args.capacity)
    print(f"SIEVE-ML v2 Live Web Demo running at http://{args.host}:{args.port} (capacity={args.capacity})")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down demo server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
