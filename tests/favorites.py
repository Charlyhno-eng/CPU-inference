"""Compare two duration builds on the actual favorites, in alternating order."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.server import FILES, MODELS, ROOT, Library
from backend.library import identify


def run(binary, path, context, stem):
    report = ROOT / 'build' / f'{stem}.csv'
    with report.open('w') as stream:
        output = subprocess.check_output([binary, path, str(context), '24', '1'], stderr=stream)
    with report.open() as stream:
        rows = list(csv.DictReader(stream))
    answers = []
    data = bytearray()
    for line in output.splitlines():
        event = json.loads(line)
        data.extend(bytes.fromhex(event.get('hex', '')))
        if event.get('done'):
            answers.append((bytes(data), event['tokens'], event['used']))
            data.clear()
    if len(answers) != 2 or len(rows) != 2 or any(int(r['reset']) for r in rows):
        raise ValueError(f'Incomplete conversation in {report}')
    print(stem, rows[-1], flush=True)
    return answers


if __name__ == '__main__':
    os.environ.setdefault('GOMP_SPINCOUNT', '3000')
    os.environ.setdefault('OMP_PLACES', 'cores')
    os.environ.setdefault('OMP_PROC_BIND', 'close')
    library = Library(MODELS, FILES)
    builds = ['ref-duration', 'duration']
    for key in sorted(library.stars):
        path, arch = identify(library.paths[key])
        print(path.name, flush=True)
        reference = None
        for i, binary in enumerate(builds + builds[::-1]):
            answers = run(ROOT / 'build' / binary, path, 16384 if arch == 'qwen' else 32000,
                          f'favorite-{key[:12]}-{i}')
            if reference is None:
                reference = answers
            elif answers != reference:
                raise ValueError(f'Output changed for {path.name} on run {i}')
        print('Identical responses and positions', flush=True)
