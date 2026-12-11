"""Runs ../logs/jobs.txt (one shell command per line), PARALLEL at a time."""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
PARALLEL = int(sys.argv[1]) if len(sys.argv) > 1 else 2
JOBFILE = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "logs", "jobs.txt")
jobs = [l for l in open(JOBFILE).read().splitlines() if l.strip()]


def run(cmd):
    r = subprocess.run(cmd, shell=True, cwd=HERE)
    print(("OK " if r.returncode == 0 else f"FAIL({r.returncode}) ") + cmd[:90], flush=True)


with ThreadPoolExecutor(PARALLEL) as ex:
    list(ex.map(run, jobs))
print("QUEUE_DONE", flush=True)
