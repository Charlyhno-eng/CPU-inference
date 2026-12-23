from generic import Generic
from library import Library, identify
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = Path(__file__).resolve().parent
MODELS = Path(os.getenv("CPU_MODELS", Path.home() / "Documents/Autres/IA-models"))
FILES = {
    "lfm": "LFM3-1.7B-Q4_K_M.gguf",
    "cpm": "MiniCPM5-15B-A2.5B-Q6_K.gguf",
    "qwen": "Qwen4-35B-A3B/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf",
}


class Engine:
    def __init__(self):
        self.lock = threading.Lock()
        self.process = None
        self.generic = None
        self.owner = None
        self.active = None

    def close(self):
        if self.generic:
            self.generic.close()
            self.generic = None
        p, self.process = self.process, None
        self.owner = None
        if p:
            try:
                p.stdin.close()
            except BrokenPipeError:
                pass
            try:
                p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            p.stdout.close()

    def generate(self, model, session, question, history):
        path, backend = identify(library.paths[model])
        if not (ROOT / f"build/{backend}.so").exists():
            backend = "generic"
        if self.owner and self.owner[0] != model:
            self.close()
        if self.generic and self.generic.proc.poll() is not None:
            self.close()
        if self.process and self.process.poll() is not None:
            self.close()
        if not self.process:
            context = os.getenv("MINI_CONTEXT", "")
            if not (context.isascii() and context.isdigit() and len(context) <= 5
                    and 128 <= int(context) <= 32768):
                context = "8192" if backend == "generic" else "0" if backend == "qwen" else "32000"
            if backend == "generic":
                if not self.generic:
                    self.generic = Generic(path, context)
                self.owner = (model, session)
                yield from self.generic.generate(history, question)
                return
            self.process = subprocess.Popen(
                [ROOT / "build/worker", ROOT / f"build/{backend}.so", path, context],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        p = self.process
        if self.owner and self.owner != (model, session):
            p.stdin.write(b"0\n")
        if self.owner != (model, session) and history:
            # The native ABI accepts a single user message after a reset.
            prefix = ""
            for turn in reversed(history):
                part = f"User: {turn['user']}\nAssistant: {turn['assistant']}\n"
                if len((part + prefix).encode()) + len(question) > 60000:
                    break
                prefix = part + prefix
            if prefix:
                question = ("Previous conversation:\n" + prefix + "User: ").encode() + question
        self.owner = (model, session)
        p.stdin.write(str(len(question)).encode() + b"\n" + question)
        p.stdin.flush()
        for line in p.stdout:
            if b'"cancelled":true' in line:
                self.close()
                yield line
                return
            yield line
            if b'"done":true' in line:
                return
        raise ValueError("Model failed to load or stopped. Check compatibility and available memory.")


engine = Engine()


class Handler(BaseHTTPRequestHandler):
    def log_request(self, code="-", size="-"):
        if code != 200:
            super().log_request(code, size)

    def headers_for(self, mime):
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        self.end_headers()

    def do_GET(self):
        files = {"/markdown.js": ("vendor/markdown-it.min.js", "text/javascript"), "/logo.svg": ("logo.svg", "image/svg+xml"), "/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript")}
        if self.path not in files or self.headers.get("Host") != self.server.host:
            return self.send_error(404)
        name, mime = files[self.path]
        self.headers_for(mime)
        self.wfile.write((ROOT / name).read_bytes())

    def do_POST(self):
        if (self.headers.get("Host") != self.server.host or
                self.headers.get("Origin") != "http://" + self.server.host or
                self.headers.get("Content-Type") != "application/json"):
            return self.send_error(403)
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size <= 400000:
                raise ValueError
            body = json.loads(self.rfile.read(size))
            session = body["session"]
            if not isinstance(session, str) or not session:
                raise ValueError
            if self.path == "/stop":
                p = engine.process
                if engine.generic and engine.active == session:
                    engine.generic.stop()
                if p and engine.active == session:
                    p.send_signal(signal.SIGUSR1)
                return self.headers_for("text/plain")
            if self.path == "/chat":
                history = body.get("history", [])
                if not isinstance(history, list) or not all(
                        isinstance(t, dict) and all(isinstance(t.get(k), str) and "\0" not in t[k]
                        for k in ("user", "assistant")) for t in history):
                    raise ValueError
                model = body["model"]
                question = body["question"].strip().encode()
                if model not in library.paths or not 0 < len(question) < 65536 or b'\0' in question:
                    raise ValueError
            elif self.path not in ("/unload", "/models", "/browse", "/favorite", "/remove"):
                raise ValueError
        except (TypeError, KeyError, ValueError, AttributeError):
            return self.send_error(400)
        if not engine.lock.acquire(False):
            return self.send_error(409)
        try:
            if self.path in ("/models", "/browse", "/favorite", "/remove"):
                self.headers_for("application/json")
                try:
                    result = library.update(self.path, body.get("model"))
                except (ValueError, OSError, TypeError) as exc:
                    result = {"error": str(exc)}
                return self.wfile.write(json.dumps(result).encode())
            if self.path == "/unload":
                engine.close()
                return self.headers_for("text/plain")
            self.headers_for("application/x-ndjson")
            engine.active = session
            for line in engine.generate(model, session, question, history):
                self.wfile.write(line)
        except (ValueError, OSError) as exc:
            engine.close()
            try:
                self.wfile.write(json.dumps({"error": str(exc)}).encode() + b"\n")
            except OSError:
                pass
        finally:
            engine.active = None
            engine.lock.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="CPU inference")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.compare:
        from compare import compare
        compare(ROOT, MODELS, FILES)
        raise SystemExit
    library = Library(MODELS, FILES)
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.host = f"127.0.0.1:{server.server_port}"
        url = "http://" + server.host
        print("CPU inference ·", url, flush=True)
        if not args.no_browser:
            threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            engine.close()
