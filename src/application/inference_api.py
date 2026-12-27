"""Small authenticated HTTP bridge for remote Streamlit UI inference.

Run this on the GPU machine that has the HalluciDetect model and artifacts.
The process listens only on localhost; expose it through a Cloudflare Tunnel.
"""
from __future__ import annotations

import hmac
import json
import logging
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from src.application.inference import HalluciDetectService, InferenceUnavailable


log = logging.getLogger("hallucidetect.inference_api")
MAX_BODY_BYTES = 64 * 1024
_service: HalluciDetectService | None = None
_service_lock = threading.Lock()


def get_service() -> HalluciDetectService:
    """Load the project model once and share it across API requests."""
    global _service
    with _service_lock:
        if _service is None:
            _service = HalluciDetectService()
        return _service


class InferenceHandler(BaseHTTPRequestHandler):
    server_version = "HalluciDetectInference/1.0"
    api_token = ""

    def _send_json(self, status: int, payload: dict) -> None:
        encoded = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(200, {"status": "ok"})
        else:
            self._send_json(404, {"error": "Not found."})

    def do_POST(self) -> None:
        if self.path != "/analyze":
            self._send_json(404, {"error": "Not found."})
            return

        provided = self.headers.get("Authorization", "")
        expected = f"Bearer {self.api_token}"
        if not hmac.compare_digest(provided, expected):
            self._send_json(401, {"error": "Invalid inference API token."})
            return

        try:
            body_size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length."})
            return
        if body_size <= 0 or body_size > MAX_BODY_BYTES:
            self._send_json(413, {"error": "Request body is empty or too large."})
            return

        try:
            payload = json.loads(self.rfile.read(body_size).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("Request body must be a JSON object.")
            result = get_service().analyze(
                str(payload.get("method", "")),
                str(payload.get("question", "")),
                str(payload.get("answer", "")),
            )
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            self._send_json(400, {"error": str(exc)})
            return
        except InferenceUnavailable as exc:
            log.warning("Inference unavailable: %s", str(exc))
            self._send_json(503, {"error": str(exc)})
            return
        except Exception as exc:
            log.exception("Unhandled inference API error (%s)", type(exc).__name__)
            self._send_json(500, {"error": "Inference failed. Check the local backend log."})
            return

        self._send_json(200, result)

    def log_message(self, format: str, *args) -> None:
        log.info("client=%s %s", self.client_address[0], format % args)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    api_token = os.environ.get("INFERENCE_API_TOKEN", "")
    if len(api_token) < 32:
        raise SystemExit("Set INFERENCE_API_TOKEN to a random value with at least 32 characters.")

    host = os.environ.get("INFERENCE_API_HOST", "127.0.0.1")
    port = int(os.environ.get("INFERENCE_API_PORT", "8502"))
    InferenceHandler.api_token = api_token
    get_service()
    log.info("HalluciDetect model and saved detector artifacts loaded")
    server = ThreadingHTTPServer((host, port), InferenceHandler)
    log.info("Inference API listening at http://%s:%s", host, port)
    server.serve_forever()


if __name__ == "__main__":
    main()
