"""Production WSGI entry point. Run one process behind the supplied HTTPS proxy."""
from __future__ import annotations

import argparse
from collections import OrderedDict
from http import HTTPStatus
from ipaddress import ip_address
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Callable

from infra.history_artifacts import engine_digest, sha256
from play.server import CombinedTable, PlayServer, TableFull, WEB

# Check trusted files before torch deserialization. B is also the permanent partner.
FINAL = {
    "lemma.pt": "5e159f561c3bde2f2fbb877eff9fdd62ce74f7eeea5d7976217f30b9ecd02932",
    "theorem.pt": "152c4131333c4dbd0f9c03f8e41b0379dfaf82c95b1ce37fd39c6d3661ad7e21",
}
ASSETS = {"/": "text/html", "/app.js": "text/javascript", "/style.css": "text/css",
          "/borel.svg": "image/svg+xml"}
POSTS = {"/api/" + name for name in ("new", "state", "play", "next", "hint", "insight", "mark", "continue")}


class Limits:
    """Bound both per-client bursts and the memory occupied by counters."""
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.clients = OrderedDict()

    def allow(self, address: str, new: bool) -> bool:
        ip = ip_address(address)
        key = (ip.version, int(ip) >> (64 if ip.version == 6 else 0))
        with self.lock:
            now = time.monotonic()
            last, requests, deals = self.clients.pop(key, (now, 24, 4))
            requests = min(24, requests + (now - last) * 5)
            deals = min(4, deals + (now - last) / 15)
            ok = requests >= 1 and (not new or deals >= 1)
            self.clients[key] = (now, requests - int(ok), deals - int(ok and new))
            if len(self.clients) > 8192:
                self.clients.popitem(last=False)
            return ok


class Application:
    def __init__(self, table: CombinedTable, host: str) -> None:
        if not re.fullmatch(r"[a-z0-9][a-z0-9.-]*[a-z0-9](:[0-9]{1,5})?", host):
            raise ValueError("Expected a hostname, without scheme or path")
        self.host = host
        self.table = table
        self.limits = Limits()
        self.files = {path: (WEB / (path[1:] or "index.html")).read_bytes() for path in ASSETS}
        self.files["/"] = b"\n".join(line for line in self.files["/"].splitlines() if b"https://" not in line)

    def __call__(self, env: dict, start_response: Callable) -> list[bytes]:
        path = env["PATH_INFO"]
        method = env["REQUEST_METHOD"]

        def reply(code: int, data: dict | bytes, kind: str = "application/json") -> list[bytes]:
            if isinstance(data, dict):
                data = json.dumps(data, ensure_ascii=True, allow_nan=False).encode()
            headers = [("Content-Type", kind + "; charset=utf-8"), ("Content-Length", str(len(data))),
                       ("Cache-Control", "no-store" if kind == "application/json" else "no-cache"),
                       ("Referrer-Policy", "no-referrer"), ("X-Content-Type-Options", "nosniff"),
                       ("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                        "frame-ancestors 'none'; base-uri 'none'; object-src 'none'; form-action 'none'")]
            if code == 429:
                headers.append(("Retry-After", "15"))
            start_response(f"{code} {HTTPStatus(code).phrase}", headers)
            return [data]

        if env.get("HTTP_HOST") != self.host:
            return reply(403, {"error": "Invalid host"})
        if method == "GET":
            if path == "/index.html":
                path = "/"
            if path in ASSETS:
                return reply(200, self.files[path], ASSETS[path])
            if path == "/api/info":
                return reply(200, {**self.table.info(), "limited": True})
            if path == "/healthz":
                return reply(200, {"ready": True})
        if method != "POST" or path not in POSTS:
            return reply(404, {"error": "Unknown endpoint"})
        if (env.get("HTTP_ORIGIN") != "https://" + self.host
                or env.get("CONTENT_TYPE", "").partition(";")[0].strip() != "application/json"):
            return reply(403, {"error": "Same-origin JSON required"})
        try:
            # Caddy replaces this header; never use a caller-supplied forwarding chain.
            if not self.limits.allow(env.get("HTTP_X_TABLE_CLIENT", ""), path == "/api/new"):
                return reply(429, {"error": "请求过于频繁，请稍后再试"})
            size = int(env.get("CONTENT_LENGTH") or 0)
            if not 0 < size <= 16384:
                return reply(413, {"error": "Invalid body size"})
            body = json.loads(env["wsgi.input"].read(size))
            if not isinstance(body, dict):
                raise ValueError
        except (ValueError, RecursionError):
            return reply(400, {"error": "Invalid request"})
        try:
            data, code = self.table.request(path, body)
        except TableFull as exc:
            return reply(429, {"error": str(exc)})
        except ValueError as exc:
            return reply(400, {"error": str(exc)})
        return reply(code, data)


def build_table(models: Path, records: Path, workers: int, tables: int) -> CombinedTable:
    from play.inference import BlindInference

    for name, expected in FINAL.items():
        if sha256(models / name) != expected:
            raise ValueError(f"Checkpoint mismatch: {name}")
    partner = str(models / "theorem.pt")
    folder = records / ("theorem-lemma-theorem-68722-" + engine_digest())
    if folder.resolve().is_relative_to(WEB):
        raise ValueError("Records must stay outside the web root")
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not os.access(folder, os.W_OK):
        raise PermissionError("Replay directory is not writable")
    blind = PlayServer(partner, trial=(str(models / "lemma.pt"), partner), records=folder, tables=tables)
    practice = PlayServer(partner, share_partner=blind)
    practice.model_name = "u068722"
    practice.strict_capacity = True
    practice.tables = 1
    practice.idle_seconds = blind.idle_seconds = 600
    table = CombinedTable(practice, blind, workers=workers)
    blind.inference = BlindInference([blind.policy, blind.rivals[0]],
                                     [models / "theorem.pt", models / "lemma.pt"], workers)
    return table


def main() -> None:
    from waitress import serve

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, help="external HTTPS authority")
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tables", type=int, default=32)
    parser.add_argument("--port", type=int, default=18700)
    args = parser.parse_args()
    os.umask(0o077)
    table = build_table(args.models, args.records, args.workers, args.tables)
    try:
        serve(Application(table, args.host), host="127.0.0.1", port=args.port,
              threads=args.workers + 4, connection_limit=64, channel_timeout=30,
              max_request_body_size=16385, max_request_header_size=16384, expose_tracebacks=False)
    finally:
        table.blind.inference.close()


if __name__ == "__main__":
    main()
