"""Measure the native streaming overhead with the same model and warm weights."""
import subprocess


def compare(root, models, files):
    print("W = warm-up, A = direct output, B = CPU inference stream", flush=True)
    for key in ('qwen', 'cpm', 'lfm', 'dory'):
        print(key, flush=True)
        command = [root / 'build/cpu-worker', key, models / files[key],
                   '0' if key == 'qwen' else '32000']
        print(command[0], flush=True)
        subprocess.run([*command, '--compare'], stdout=subprocess.DEVNULL, check=True)
