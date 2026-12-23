"""Loopback transport for a local llama-server process."""
from contextlib import contextmanager
import http.client
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import threading
import tempfile
import time

BIN = Path(__file__).resolve().parent / "build/generic"


class Generic:
    def __init__(self, path, context):
        self.context = int(context)
        self.stopped = threading.Event()
        self.token = secrets.token_hex(24)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = str(BIN) + ":" + env.get("LD_LIBRARY_PATH", "")
        self.work = tempfile.TemporaryDirectory()
        self.proc = subprocess.Popen([
            os.getenv("CPU_LLAMA_SERVER") or BIN / "llama-server",
            "-m", path, "--host", "127.0.0.1", "--port", str(self.port),
            "--api-key", self.token, "-np", "1", "-t", "4", "-c", context,
        ], env=env, cwd=self.work.name, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.ready = False

    def stop(self):
        self.stopped.set()
        self.proc.terminate()

    def close(self):
        self.stop()
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.work.cleanup()

    @contextmanager
    def request(self, method, path, data=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=300)
        try:
            conn.request(method, path, data, {"Authorization": "Bearer " + self.token,
                                              "Content-Type": "application/json"})
            with conn.getresponse() as response:
                yield response
        finally:
            conn.close()

    def resources(self):
        base = Path(f"/proc/{self.proc.pid}")
        fields = (base / "stat").read_text().rsplit(")", 1)[1].split()
        cpu = (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
        ram = int((base / "statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1048576
        return cpu, ram

    def generate(self, history, question):
        try:
            yield from self.stream(history, question)
        except (OSError, ValueError, http.client.HTTPException) as exc:
            if not self.stopped.is_set():
                raise ValueError("GGUF inference failed. Check model support and available RAM.") from exc
        if self.stopped.is_set():
            yield b'{"done":true,"cancelled":true}\n'

    def stream(self, history, question):
        deadline = time.monotonic() + 300
        while not self.ready:
            if self.proc.poll() is not None or time.monotonic() > deadline:
                raise ValueError("Load failed")
            try:
                with self.request("GET", "/health") as response:
                    self.ready = response.status == 200
            except ConnectionRefusedError:
                pass
            if not self.ready:
                time.sleep(.15)
        messages = [{"role": role, "content": turn[role]} for turn in history
                    for role in ("user", "assistant")]
        messages.append({"role": "user", "content": question.decode()})
        data = json.dumps(dict(messages=messages, stream=True, max_tokens=1024,
                               stream_options={"include_usage": True}))
        start = sample = time.monotonic()
        initial, ram = self.resources()
        stats = dict(tokens=0, rate=0, ttft=0, used=0, context=self.context, cpu=0,
                     ram=ram, status=0, reset=False)
        with self.request("POST", "/v1/chat/completions", data) as response:
            if response.status != 200:
                raise ValueError("Chat failed")
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                if line.strip() == b"data: [DONE]":
                    if self.stopped.is_set():
                        return
                    yield (json.dumps(dict(stats, done=True), separators=(",", ":")) + "\n").encode()
                    return
                event = json.loads(line[6:])
                if "error" in event:
                    raise ValueError("Generation failed")
                choice = (event.get("choices") or [{}])[0]
                delta = choice.get("delta", {})
                text = delta.get("content") or delta.get("reasoning_content") or ""
                now = time.monotonic()
                if choice.get("finish_reason") == "length":
                    stats["status"] = 1
                if text:
                    stats["tokens"] += 1
                    stats["ttft"] = stats["ttft"] or now - start
                    stats["rate"] = (stats["tokens"]-1) / max(.001, now-start-stats["ttft"])
                if now-sample >= .9 or stats["tokens"] == 1 or event.get("usage"):
                    cpu, stats["ram"] = self.resources()
                    stats["cpu"] = round(100*(cpu-initial)/max(.001, now-sample))
                    initial, sample = cpu, now
                if event.get("usage"):
                    usage, timing = event["usage"], event.get("timings", {})
                    stats.update(tokens=usage["completion_tokens"], used=usage["total_tokens"],
                                 rate=timing.get("predicted_per_second") or stats["rate"],
                                 context=timing.get("n_ctx") or self.context)
                if text:
                    yield (json.dumps(dict(stats, hex=text.encode().hex())) + "\n").encode()
            raise ValueError("Incomplete response")
