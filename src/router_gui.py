"""Route questions with RouteLLM 0.2.0 BERT and answer with local Ollama models."""

import argparse
import json
import os
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HTML_PATH = ROOT / "gui" / "index.html"
MAX_REQUEST_BYTES = 8_192
MAX_QUERY_CHARS = 4_000
ROUTER_NAME = "bert"
DEFAULT_CHECKPOINT = "routellm/bert_gpt4_augmented"
DEFAULT_WEAK_MODEL = "Qwen2.5-1.5B-Instruct"
DEFAULT_STRONG_MODEL = "Qwen2.5-7B-Instruct"
DEFAULT_WEAK_ANSWER_MODEL = "qwen2.5:1.5b"
DEFAULT_STRONG_ANSWER_MODEL = "qwen2.5:7b"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434/api/generate"


def build_controller(checkpoint, weak_model, strong_model, allow_download):
    """Instantiate the package's Controller and native BERT router."""
    try:
        installed_version = version("routellm")
    except PackageNotFoundError as exc:
        raise RuntimeError(
            "RouteLLM is missing. Start this app with "
            "~/routellm-clone/.venv/bin/python."
        ) from exc
    if installed_version != "0.2.0":
        raise RuntimeError(
            f"This interface is pinned to RouteLLM 0.2.0; found {installed_version}."
        )

    # routers.py imports a shared OpenAI client even for BERT. Route-only mode
    # never uses that client, so provide a local placeholder only when absent.
    os.environ.setdefault("OPENAI_API_KEY", "local-router-placeholder-not-used")
    if not allow_download:
        # Transformers/Hugging Face can only use files already in cache or a
        # local checkpoint path unless the operator explicitly opts in.
        os.environ["HF_HUB_OFFLINE"] = "1"
    else:
        os.environ.pop("HF_HUB_OFFLINE", None)

    from routellm.controller import Controller

    config = {"bert": {"checkpoint_path": checkpoint}}
    return Controller(
        routers=[ROUTER_NAME],
        weak_model=weak_model,
        strong_model=strong_model,
        config=config,
    )


def generate_local_answer(query, answer_model, ollama_url=DEFAULT_OLLAMA_URL):
    """Generate a response through the local Ollama server; never use a cloud API."""
    payload = json.dumps(
        {
            "model": answer_model,
            "prompt": query,
            "stream": False,
            "keep_alive": "5m",
            "options": {"temperature": 0, "num_predict": 512},
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        ollama_url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise RuntimeError(
                f"Ollama model `{answer_model}` is not installed. Run `ollama pull {answer_model}`."
            ) from exc
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"Local Ollama request failed ({exc.code}): {detail}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(
            "Cannot reach the local Ollama service at 127.0.0.1:11434. Start Ollama and retry."
        ) from exc
    answer = result.get("response", "")
    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError("Ollama returned an empty answer.")
    return answer.strip()


def make_handler(
    controller,
    weak_model,
    strong_model,
    weak_answer_model,
    strong_answer_model,
    ollama_url,
):
    class RouterHandler(BaseHTTPRequestHandler):
        def _write_json(self, status, payload):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path not in {"/", "/index.html"}:
                self._write_json(404, {"error": "Not found"})
                return
            try:
                body = HTML_PATH.read_bytes()
            except OSError:
                self._write_json(500, {"error": "GUI page is unavailable"})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != "/api/route":
                self._write_json(404, {"error": "Not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._write_json(400, {"error": "Invalid request length"})
                return
            if length < 1 or length > MAX_REQUEST_BYTES:
                self._write_json(413, {"error": "Request is empty or too large"})
                return
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._write_json(400, {"error": "Request must be valid JSON"})
                return

            query = payload.get("query", "") if isinstance(payload, dict) else ""
            if not isinstance(query, str) or not query.strip():
                self._write_json(400, {"error": "Enter a question first"})
                return
            query = query.strip()
            if len(query) > MAX_QUERY_CHARS:
                self._write_json(
                    413,
                    {"error": f"Question must be {MAX_QUERY_CHARS} characters or fewer"},
                )
                return
            try:
                threshold = float(payload.get("threshold", 0.5))
            except (AttributeError, TypeError, ValueError):
                self._write_json(400, {"error": "Threshold must be a number from 0 to 1"})
                return
            if not 0 <= threshold <= 1:
                self._write_json(400, {"error": "Threshold must be a number from 0 to 1"})
                return

            try:
                # Use RouteLLM's own Controller.route path; its BERT router
                # computes the native score and applies score >= threshold.
                selected_model = controller.route(
                    query, router=ROUTER_NAME, threshold=threshold
                )
            except Exception as exc:
                self._write_json(500, {"error": f"RouteLLM routing failed: {exc}"})
                return

            selected_answer_model = (
                strong_answer_model if selected_model == strong_model else weak_answer_model
            )
            try:
                answer = generate_local_answer(
                    query, selected_answer_model, ollama_url=ollama_url
                )
                answer_error = None
            except Exception as exc:
                answer = None
                answer_error = str(exc)

            self._write_json(
                200,
                {
                    "route": "strong" if selected_model == strong_model else "weak",
                    "selected_model": selected_model,
                    "weak_model": weak_model,
                    "strong_model": strong_model,
                    "answer_model": selected_answer_model,
                    "answer": answer,
                    "answer_error": answer_error,
                    "router": ROUTER_NAME,
                    "threshold": threshold,
                    "score_rule": "RouteLLM selects strong when BERT score >= threshold.",
                },
            )

        def log_message(self, _format, *_args):
            # Avoid writing user questions or request paths to the terminal.
            return

    return RouterHandler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--weak-model", default=DEFAULT_WEAK_MODEL)
    parser.add_argument("--strong-model", default=DEFAULT_STRONG_MODEL)
    parser.add_argument("--weak-answer-model", default=DEFAULT_WEAK_ANSWER_MODEL)
    parser.add_argument("--strong-answer-model", default=DEFAULT_STRONG_ANSWER_MODEL)
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument(
        "--allow-checkpoint-download",
        action="store_true",
        help="Allow Hugging Face to download the selected RouteLLM checkpoint.",
    )
    args = parser.parse_args()

    try:
        controller = build_controller(
            args.checkpoint,
            args.weak_model,
            args.strong_model,
            args.allow_checkpoint_download,
        )
    except Exception as exc:
        print(f"Could not load RouteLLM BERT router: {exc}")
        if not args.allow_checkpoint_download and args.checkpoint == DEFAULT_CHECKPOINT:
            print(
                "The default checkpoint is not cached. After approving its download, "
                "restart with --allow-checkpoint-download."
            )
        raise SystemExit(1) from exc

    server = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(
            controller,
            args.weak_model,
            args.strong_model,
            args.weak_answer_model,
            args.strong_answer_model,
            args.ollama_url,
        ),
    )
    print(f"RouteLLM 0.2.0 BERT router with local answers: http://{args.host}:{args.port}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Model pair: weak={args.weak_model}; strong={args.strong_model}")
    print(
        f"Local answer models: weak={args.weak_answer_model}; "
        f"strong={args.strong_answer_model} (Ollama at {args.ollama_url})"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping local router GUI.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
