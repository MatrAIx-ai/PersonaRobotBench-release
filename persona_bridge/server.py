"""Small stateless HTTP interface. No simulator or inference service is launched."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json

from .catalog import load_task, task_catalog
from .instructions import personalize_instruction


MAX_REQUEST_BYTES = 2 * 1024 * 1024


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"Duplicate request key: {key}")
        value[key] = item
    return value


class InstructionHandler(BaseHTTPRequestHandler):
    def _send(self, status, result):
        body = json.dumps(result, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"status": "ok", "schema_version": "1.0"})
        elif self.path == "/v1/tasks":
            self._send(200, {"tasks": task_catalog()})
        else:
            self._send(404, {"error": "Unknown endpoint"})

    def do_POST(self):
        if self.path != "/v1/personalize":
            self._send(404, {"error": "Unknown endpoint"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_REQUEST_BYTES:
                self._send(413, {"error": f"Request body must contain 1 to {MAX_REQUEST_BYTES} bytes"})
                return
            data = json.loads(self.rfile.read(length), object_pairs_hook=_unique_object)
            if not isinstance(data, dict):
                raise ValueError("Request must be a JSON object")
            if set(data) - {"task", "persona", "raw_instruction", "mappings"}:
                raise ValueError("Supported fields: task, persona, raw_instruction, mappings")
            spec = load_task(data["task"])
            result = personalize_instruction(data.get("raw_instruction", spec.instruction), data["persona"],
                                             task=spec, mappings=data.get("mappings"))
            self._send(200, result)
        except (ValueError, TypeError, KeyError, OSError) as error:
            self._send(400, {"error": str(error)})

    def log_message(self, format, *args):
        # Do not log full request bodies / user profiles.
        return


def serve(host="127.0.0.1", port=8765):
    with ThreadingHTTPServer((host, port), InstructionHandler) as server:
        print(f"Persona instruction interface: http://{host}:{server.server_port}/v1/personalize", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
