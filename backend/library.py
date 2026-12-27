"""Local GGUF catalog. Only the desktop picker can add paths."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile

ARCH = {"lfm3": "lfm", "minicpm5_moe": "cpm", "qwen4exp": "qwen", "dory2": "dory"}
CONFIG = Path(os.getenv("XDG_CONFIG_HOME") or Path.home() / ".config") / "cpu-inference/models.json"


def identify(path):
    if path.suffix.lower() != ".gguf" or not path.is_file():
        raise ValueError("Select an existing GGUF file.")
    with path.open("rb") as stream:
        header = stream.read(1024 * 1024)
    if header[:4] != b"GGUF":
        raise ValueError("Invalid GGUF header.")
    key = b"general.architecture"
    marker = struct.pack("<Q", len(key)) + key + struct.pack("<I", 8)
    data = header.partition(marker)[2]
    size = int.from_bytes(data[:8], "little")
    arch = data[8:8+size].decode("ascii", "replace")
    split = re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})\.gguf", path.name, re.I)
    if split:
        base, part, total = split.groups()
        if not 1 <= int(part) <= int(total) <= 1024:
            raise ValueError("Invalid shard number.")
        for n in range(1, int(total)+1):
            shard = path.with_name(f"{base}-{n:05}-of-{total}{path.suffix}")
            if not shard.is_file():
                raise ValueError(f"Missing shard {shard.name}")
            if n == 1:
                path = shard
    if arch not in ARCH:
        raise ValueError("This native build supports LFM3, MiniCPM5 MoE, Qwen4Exp and Dory2.")
    return path, ARCH[arch]


def pick():
    if shutil.which("zenity"):
        command = ["zenity", "--file-selection", "--title=Open model",
                   "--file-filter=GGUF | *.gguf *.GGUF"]
    elif shutil.which("kdialog"):
        command = ["kdialog", "--getopenfilename", str(Path.home()), "*.gguf *.GGUF"]
    else:
        raise ValueError("Install Zenity or KDialog to browse files.")
    result = subprocess.run(command, capture_output=True, text=True, env=dict(os.environ, LANGUAGE="en"))
    if result.returncode == 1 and not result.stderr.strip():
        return None
    if result.returncode:
        raise ValueError("Could not open the desktop file picker.")
    return Path(result.stdout.rstrip("\n"))


class Library:
    def __init__(self, directory, files):
        self.defaults = {key: (directory / name).absolute() for key, name in files.items()}
        self.paths = dict(self.defaults)
        self.stars = set(self.defaults)
        if CONFIG.exists():
            saved = json.loads(CONFIG.read_text())
            for path in saved["paths"]:
                self.add(Path(path))
            if saved.get("version") == 2:
                self.stars.clear()
            self.stars.update(saved["stars"])

    def add(self, path):
        for key, existing in self.paths.items():
            if path == existing:
                return key
        key = hashlib.sha256(os.fsencode(path)).hexdigest()
        self.paths[key] = path
        return key

    def save(self):
        CONFIG.parent.mkdir(parents=True, exist_ok=True)
        data = {"version": 2, "paths": [str(p) for k, p in self.paths.items() if k not in self.defaults],
                "stars": sorted(self.stars)}
        with tempfile.NamedTemporaryFile(dir=CONFIG.parent, mode="w", delete=False) as f:
            json.dump(data, f)
        os.replace(f.name, CONFIG)

    def update(self, action, key):
        selected = None
        if action == "/browse":
            path = pick()
            if path:
                selected = self.add(identify(path)[0])
                self.save()
        elif action == "/favorite":
            if key not in self.paths:
                raise ValueError("Unknown model.")
            self.stars.symmetric_difference_update([key])
            self.save()
        elif action == "/remove":
            if key in self.defaults or key not in self.paths:
                raise ValueError("Cannot remove this model.")
            del self.paths[key]
            self.stars.discard(key)
            self.save()
        models = [dict(id=k, name=p.stem, path=str(p), favorite=k in self.stars,
                       custom=k not in self.defaults) for k, p in self.paths.items()
                  if k not in self.defaults or p.is_file()]
        return {"models": models, "selected": selected}
