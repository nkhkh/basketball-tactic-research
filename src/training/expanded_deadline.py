"""One persistent 12-hour deadline shared by every expanded-QA phase."""
import json,time
from pathlib import Path
DEADLINE='outputs/experiments/expanded5400-2026-11-02/deadline.json'
def check_deadline(root):
    p=Path(root)/DEADLINE
    d=json.loads(p.read_text())
    if time.time()>=d['stop_work_unix']:
        raise KeyboardInterrupt('Hard experiment deadline: retain saved boundary; work incomplete')
