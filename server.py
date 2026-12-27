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
    "dory": "NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf",
    "lfm": "LFM3-1.7B-Q4_K_M.gguf",
    "cpm": "MiniCPM5-15B-A2.5B-Q6_K.gguf",
    "qwen": "Qwen4-35B-A3B/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf",
}
LIBRARY_ROUTES = {"/models", "/browse", "/favorite", "/remove"}


def worker_command(backend, path, context=""):
    if not (context.isascii() and context.isdigit() and len(context) <= 5
            and 128 <= int(context) <= 32768):
        context = "0" if backend == "qwen" else "32000"
    return [ROOT / "build/cpu-worker", backend, path, context]


def ensure_worker():
    result = subprocess.run(["make", "-s", "build/cpu-worker"], cwd=ROOT, stdout=subprocess.DEVNULL)
    if result.returncode:
        raise ValueError("CPU engine compilation failed. Check the server terminal.")
    return (ROOT / "build/cpu-worker").stat()


def compare():
    print("W = warm-up, A = direct output, B = CPU inference stream", flush=True)
    for key in ("qwen", "cpm", "lfm", "dory"):
        print(key, flush=True)
        command = worker_command(key, MODELS / FILES[key])
        subprocess.run([*command, "--compare"], stdout=subprocess.DEVNULL, check=True)


class Engine:
    def __init__(self):
        self.lock = threading.Lock()
        self.process = None
        self.loaded_model = None
        self.loaded_files = None
        self.owner = None
        self.active = None

    def close(self):
        p, self.process = self.process, None
        self.loaded_model = None
        self.loaded_files = None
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

    def prepare(self, model, *, background=False):
        # Under engine.lock, between turns only. A replacement worker starts
        # without an owner so generate() restores the browser's history.
        binary = ensure_worker()
        path, backend = identify(library.paths[model])
        files = [binary, path.stat()]
        if backend == "qwen" and path.name.endswith("-00001-of-00002.gguf"):
            files.append(path.with_name(path.name.replace("-00001-of-", "-00002-of-")).stat())
        identity = tuple((f.st_dev, f.st_ino, f.st_mtime_ns, f.st_size) for f in files)
        proc = self.process
        if proc and (proc.poll() is not None or self.loaded_model != model or self.loaded_files != identity):
            self.close()
        if not self.process:
            command = worker_command(backend, path, os.getenv("MINI_CONTEXT", ""))
            if background:
                command.append("--prepare")
            self.process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            self.loaded_model = model
            self.loaded_files = identity

    def generate(self, model, session, question, history):
        self.prepare(model)
        previous, self.owner = self.owner, (model, session)
        p = self.process
        if previous and previous != self.owner:
            p.stdin.write(b"0\n")
        if previous != self.owner and history:
            # The worker accepts a single user message after a reset.
            prefix = b""
            for turn in reversed(history):
                part = f"User: {turn['user']}\nAssistant: {turn['assistant']}\n".encode()
                if len(part) + len(prefix) + len(question) > 60000:
                    break
                prefix = part + prefix
            if prefix:
                question = b"Previous conversation:\n" + prefix + b"User: " + question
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


def worker_ticks():
    p = engine.process
    if p is None:
        return None
    try:
        # Everything after the process name starts with field 3 (state).
        fields = Path(f"/proc/{p.pid}/stat").read_text().rsplit(")", 1)[1].split()
        return [p.pid, int(fields[11]) + int(fields[12])]
    except (OSError, ValueError, IndexError):
        return None


class Handler(BaseHTTPRequestHandler):
    disable_nagle_algorithm = True

    def log_request(self, code="-", size="-"):
        if code != 200:
            super().log_request(code, size)

    def headers_for(self, mime):
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("X-Content-Type-Options", "nosniff")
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
            if self.path == "/resources":
                with open("/proc/stat") as stat:
                    ticks = list(map(int, stat.readline().split()[1:9]))
                with open("/proc/meminfo") as mem:
                    ram = {k: int(v) for k, v, *_ in map(str.split, mem)
                           if k in ("MemTotal:", "MemAvailable:")}
                self.headers_for("application/json")
                return self.wfile.write(json.dumps(dict(total=sum(ticks), idle=sum(ticks[3:5]),
                    worker=worker_ticks(), cores=os.cpu_count(),
                    used=ram["MemTotal:"] - ram["MemAvailable:"], capacity=ram["MemTotal:"])).encode())
            if self.path == "/stop":
                p = engine.process
                if engine.active == session:
                    if p:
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
            elif self.path == "/prepare":
                model = body["model"]
                if model not in library.paths:
                    raise ValueError
            elif self.path != "/unload" and self.path not in LIBRARY_ROUTES:
                raise ValueError
        except (TypeError, KeyError, ValueError, AttributeError):
            return self.send_error(400)
        if not engine.lock.acquire(False):
            return self.send_error(409)
        try:
            if self.path in LIBRARY_ROUTES:
                self.headers_for("application/json")
                try:
                    result = library.update(self.path, body.get("model"))
                except (ValueError, OSError, TypeError) as exc:
                    result = {"error": str(exc)}
                return self.wfile.write(json.dumps(result).encode())
            if self.path == "/prepare":
                try:
                    engine.prepare(model, background=True)
                except (ValueError, OSError):
                    return self.send_error(400)
                return self.headers_for("text/plain")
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
    # Direct Python launches need the same physical-core placement as the launcher.
    if not os.getenv("CPU_NO_PIN"):
        os.environ.setdefault("OMP_PLACES", "cores")
        os.environ.setdefault("OMP_PROC_BIND", "close")
    ensure_worker()
    if args.compare:
        compare()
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
