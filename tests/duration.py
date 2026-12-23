"""Run one continuing conversation per model, with the first turn as warm-up."""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server import ROOT, MODELS, FILES


def summarize(path):
    with path.open() as stream:
        rows = [{key: float(value) for key, value in row.items()}
                for row in csv.DictReader(stream) if row['turn'] != '0']
    if not rows or any(row['reset'] for row in rows):
        raise ValueError('Missing turns or context reset')
    width = max(1, len(rows) // 3)
    for name, group in [('Start', rows[:width]), ('End', rows[-width:])]:
        elapsed = sum(row['decode_s'] for row in group)
        cpu = sum(row['decode_s'] * row['decode_cpu_pct'] / 100 for row in group)
        tokens = sum(row['tokens'] - row['first_token'] for row in group)
        print(f'{name} ({len(group)} turns) · {100 * cpu / elapsed:.2f} % CPU · '
              f'{1000 * cpu / tokens:.2f} ms CPU/token · {tokens / elapsed:.2f} tok/s',
              flush=True)
    print(f"Peak idle CPU · {max(row['idle_pct'] for row in rows):.2f} %", flush=True)


parser = argparse.ArgumentParser()
parser.add_argument('models', nargs='*')
parser.add_argument('--report', nargs='+', type=Path)
parser.add_argument('--tokens', type=int, default=128)
parser.add_argument('--turns', type=int, default=9)
parser.add_argument('--out', type=Path, default=ROOT / 'build')
args = parser.parse_args()
if args.report:
    for report in args.report:
        print(report)
        summarize(report)
    sys.exit(0)
if not args.models or not all(key in FILES for key in args.models):
    parser.error('Choose from lfm, cpm, qwen')
if not 3 <= args.turns or not 8 <= args.tokens <= 1024:
    parser.error('At least 3 turns and between 8 and 1024 tokens')
args.out.mkdir(exist_ok=True, parents=True)
binary = args.out / 'duration'
subprocess.run(['cc', '-std=gnu11', '-O3', '-Wall', '-Wextra', ROOT / 'tests/duration.c',
                '-ldl', '-o', binary], check=True)
for key in args.models:
    path = args.out / f'{key}-{args.tokens}-{args.turns}.csv'
    print(path, flush=True)
    with path.open('w') as stream:
        subprocess.run([binary.resolve(), ROOT / f'build/{key}.so', MODELS / FILES[key],
                        '0' if key == 'qwen' else '32000', str(args.tokens), str(args.turns)],
                       stdout=subprocess.DEVNULL, stderr=stream, check=True)
    summarize(path)
