"""Persistent12h deadline for the authorized component experiment."""
import json,time
from pathlib import Path
NAME='activity-qwen-alignment-factorial-2026-11-03'
DEADLINE='outputs/classification/'+NAME+'/deadline.json'
def check_deadline(root):
    d=json.loads((Path(root)/DEADLINE).read_text())
    if time.time()>=d['stop_work_unix']:raise KeyboardInterrupt('Component experiment deadline; restore saved recovery boundary, mark incomplete')
