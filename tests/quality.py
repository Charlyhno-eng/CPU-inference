"""Small end-to-end checks for the native chat protocol with real weights."""
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server import FILES, MODELS, ROOT

models = {**FILES, "ad": "LFM3-1.7B-Uncensored-AD-Q4_K_M.gguf"}
checks = [
    ("Quelle est la capitale du Portugal ? Réponds uniquement par le nom.", r"\bLisbonne\b"),
    ("Dans quel pays se trouve cette ville ? Un seul mot.", r"\bPortugal\b"),
    ("Calcule 17 × 6. Réponds avec le résultat seul.", r"\b102\b"),
    ("Translate the word 'chat' from French to English. One word.", r"\bcat\b"),
]


def check(key):
    args = [ROOT / "build/cpu-worker", "lfm" if key == "ad" else key, MODELS / models[key], "4096"]
    failed = 0
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        for question, pattern in checks:
            data = question.encode()
            proc.stdin.write(str(len(data)).encode() + b"\n" + data)
            proc.stdin.flush()
            answer = bytearray()
            cancelled = False
            for line in proc.stdout:
                msg = json.loads(line)
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                answer.extend(bytes.fromhex(msg.get("hex", "")))
                if msg.get("tokens", 0) >= 64 and not msg.get("done") and not cancelled:
                    proc.send_signal(signal.SIGUSR1)
                    cancelled = True
                if msg.get("done"):
                    break
            else:
                raise RuntimeError("Worker closed early")
            reply = answer.decode(errors="replace")
            passed = bool(re.search(pattern, reply, re.I)) and not msg["status"] and "think>" not in reply
            failed += not passed
            print(key, "PASS" if passed else "FAIL", repr(reply), flush=True)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Worker failed")
    return failed


if __name__ == "__main__":
    subprocess.run(["make", "-s", "build/cpu-worker"], cwd=ROOT, check=True)
    os.environ.setdefault("OMP_PROC_BIND", "close")
    os.environ.setdefault("OMP_PLACES", "cores")
    sys.exit(bool(sum(check(k) for k in (sys.argv[1:] or models))))
