"""Serve the built NexusRoute app and its localhost-only inference API."""

import argparse
import json
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from app.ollama_client import STRONG_MODEL, OllamaError, check_ollama, stream_reply
from app.routing import RouterUnavailableError, route, router_issue


DIST = Path(__file__).resolve().parents[1] / "web" / "dist"
TARGET_SHARES = (0.10, 0.25, 0.50, 0.75, 0.90)
MAX_BODY = 96_000
MAX_PROMPT = 12_000
GENERATION = threading.Lock()
MAX_HISTORY_ITEMS = 16


def valid_history(history) -> bool:
    """Earlier turns from the browser: a short list of {role, content} strings, oldest first."""
    return (
        isinstance(history, list)
        and len(history) <= MAX_HISTORY_ITEMS
        and all(
            isinstance(item, dict)
            and item.get("role") in ("user", "assistant")
            and isinstance(item.get("content"), str)
            and len(item["content"]) <= MAX_PROMPT
            for item in history
        )
    )


class LayaHandler(SimpleHTTPRequestHandler):
    def log_message(self, _format, *_args):
        # Requests and conversations stay out of server logs.
        return

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
            "base-uri 'none'; frame-ancestors 'self'",
        )
        super().end_headers()

    def json_response(self, status, value):
        body = json.dumps(value, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def valid_host(self):
        port = self.server.server_address[1]
        return self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}

    def send_head(self):
        if urlsplit(self.path).path in {"/console", "/console/"}:
            self.path = "/index.html"
        return super().send_head()

    def do_GET(self):
        if not self.valid_host():
            self.json_response(403, {"message": "Open NexusRoute at its localhost address."})
            return
        path = urlsplit(self.path).path
        if path == "/api/status":
            issue = router_issue()
            try:
                models, service_issue = sorted(check_ollama()), None
            except OllamaError as error:
                models, service_issue = [], str(error)
            self.json_response(200, {
                "models": models, "serviceIssue": service_issue, "routerIssue": issue,
            })
            return
        if path.startswith("/assets/") or path in {"/", "/console", "/console/", "/laya.svg", "/routing-knot.webp"}:
            super().do_GET()
            return
        self.send_error(404)

    def do_POST(self):
        origin = self.headers.get("Origin")
        if not self.valid_host() or (origin and origin != f'http://{self.headers.get("Host")}'):
            self.json_response(403, {"message": "Open NexusRoute at its localhost address."})
            return
        if self.path != "/api/chat":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
            if not 0 < length <= MAX_BODY or self.headers.get_content_type() != "application/json":
                raise ValueError
            raw = json.loads(self.rfile.read(length))
            prompt = raw["message"]
            share = raw["targetShare"]
            retry = raw.get("retry", False)
            history = raw.get("history", [])
            if (
                not isinstance(prompt, str) or not prompt.strip() or len(prompt) > MAX_PROMPT
                or type(share) not in (int, float) or share not in TARGET_SHARES or type(retry) is not bool
                or not valid_history(history)
            ):
                raise ValueError
        except (ValueError, TypeError, KeyError, AttributeError):
            self.json_response(400, {"message": "Enter a message of up to 12,000 characters and choose a routing target."})
            return

        if issue := router_issue():
            self.json_response(503, {"message": issue})
            return
        if not GENERATION.acquire(blocking=False):
            self.json_response(409, {"message": "NexusRoute is finishing a response. Try again in a moment."})
            return

        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.end_headers()
            self.answer(prompt, share, retry, history)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass
        finally:
            GENERATION.release()

    def event(self, kind, **fields):
        line = json.dumps({"type": kind, **fields}, ensure_ascii=False).encode() + b"\n"
        self.wfile.write(line)
        self.wfile.flush()

    def answer(self, prompt, target_share, retry, history):
        try:
            self.event("phase", phase="retry" if retry else "routing")
            if retry:
                model = STRONG_MODEL
                self.event("route", model=model, reason="retry")
            else:
                decision = route(prompt, target_share)
                model = decision["model"]
                self.event("route", model=model, reason=decision["reason"],
                           score=decision["p_strong_needed"], latency=decision["latency_ms"])
                if decision["reason"] == "non_english":
                    self.event("delta", text="Only English is supported in this version.")
            if not model:
                self.event("done")
                return
            self.event("phase", phase="waiting")
            metadata = {}
            with_chunks = False
            for text in stream_reply(prompt, model, metadata, history):
                if not with_chunks:
                    self.event("phase", phase="generating")
                    with_chunks = True
                self.event("delta", text=text)
            if not with_chunks:
                self.event("error", message="Ollama returned an empty reply. Try again.")
                return
            self.event("done", **metadata)
        except (OllamaError, RouterUnavailableError) as error:
            self.event("error", message=str(error))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8502)
    args = parser.parse_args()
    if not (DIST / "index.html").is_file():
        parser.error("Build the React app with npm ci and npm run build from web/ first.")
    handler = partial(LayaHandler, directory=str(DIST))
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"NexusRoute is ready at http://127.0.0.1:{server.server_address[1]}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
