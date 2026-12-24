"""The loader must reject incomplete GGUF data before starting a conversation."""
from pathlib import Path
import struct
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
header = struct.pack("<4sIQQ", b"GGUF", 3, 1, 0)
with tempfile.TemporaryDirectory() as directory:
    model = Path(directory) / "malformed.gguf"
    for data in (b"", b"GGUF", header, header + bytes(63),
                 header + struct.pack("<Q", 2**64 - 1)):
        model.write_bytes(data)
        proc = subprocess.run([root / "build/cpu-worker", "lfm", model, "512"],
                              input=b"", capture_output=True, timeout=5)
        if proc.returncode != 1 or b"Unsupported" not in proc.stderr:
            raise RuntimeError((proc.returncode, proc.stderr))
print("Malformed GGUF checks passed")
