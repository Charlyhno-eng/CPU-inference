"""Measure the native streaming overhead with the same model and warm weights."""
import subprocess


def compare(root, models, files):
    print("W = warm-up, A = direct output, B = CPU inference stream", flush=True)
    for key in ('qwen', 'cpm', 'lfm'):
        print(key, flush=True)
        subprocess.run([root / 'build/worker', root / f'build/{key}.so',
                        models / files[key], '0' if key == 'qwen' else '32000',
                        '--compare'], stdout=subprocess.DEVNULL, check=True)
