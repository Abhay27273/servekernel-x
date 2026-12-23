# ServeKernel-X Kaggle bootstrap: runs the job file shipped in the private bundle dataset.
# The placeholders are filled in by servekernel.kaggle_lane.bundle; nothing else is generated here.
import glob
import os
import sys

BUNDLE = "/kaggle/input/__DATASET_SLUG__"
if not os.path.isdir(BUNDLE):                                  # Kaggle mounts datasets under a nested path on some images
    hits = glob.glob("/kaggle/input/**/job.json", recursive=True)
    if not hits:
        raise SystemExit("bundle dataset not mounted: no job.json under /kaggle/input")
    BUNDLE = os.path.dirname(hits[0])
sys.path.insert(0, os.path.join(BUNDLE, "src"))        # for THIS process; workers get a .pth file (runner.ensure_importable)
from servekernel.kaggle_lane.runner import run_job

session = run_job(os.path.join(BUNDLE, "job.json"), "/kaggle/working")
print("SERVEKERNEL_SESSION", session["session_id"], "ok" if session["ok"] else "FAILED")
