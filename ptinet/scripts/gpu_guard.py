"""Refuse to start GPU jobs while ComfyUI/llama is running; never terminate processes."""
from pathlib import Path
import sys

busy = []
for proc in Path('/proc').iterdir():
    if not proc.name.isdigit():
        continue
    try:
        args = (proc / 'cmdline').read_bytes().decode(errors='replace').split('\0')
    except (OSError, PermissionError):
        continue
    executable = Path(args[0]).name if args and args[0] else ''
    if executable.startswith('llama-') or (executable.startswith('python') and any('ComfyUI' in a or a.endswith('/main.py') or a == 'main.py' for a in args[1:])):
        busy.append({'pid': proc.name, 'command': args})
if busy:
    print('STOP: GPU companion processes detected:', busy, flush=True)
    sys.exit(1)
print('GPU process guard passed; no ComfyUI or llama process found.', flush=True)
