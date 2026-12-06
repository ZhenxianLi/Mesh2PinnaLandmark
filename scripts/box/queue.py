"""Run a list of jobs with a fixed number of concurrent slots; rerunning skips the jobs that are done.

    python scripts/box/queue.py JOBFILE [--slots 4] [--threads 4] [--dry-run]

JOBFILE holds one job per line, `<name> <marker> <command ...>`; blank lines and lines starting with # are
ignored. A job is done when its marker file exists (every training script writes its results file last), so
an interrupted queue is resumed by running it again; a job that exits without writing its marker has failed. Each job gets OMP_NUM_THREADS and MKL_NUM_THREADS =
--threads and writes its output to RUNS_DIR/logs/<name>.log; RUNS_DIR/logs/queue_<jobfile>.json records the
state of every job. On SIGINT or SIGTERM the running jobs are terminated through their own process groups, so
nothing else on the machine is touched. The exit code is 1 when a job failed.

Jobs share the GPU, and the memory they take is known only once they run. A job whose log ends in a CUDA
out-of-memory error is queued again, at the front, up to MAX_OOM_RETRIES times; each such error lowers the number
of jobs at a time by one, and it comes back by one with a job that ends well at least OOM_HOLD seconds after the
last such error, up to --slots. Jobs get PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (unless set), which
leaves less memory reserved and unused beside the other jobs. The slots so adapt to the
memory, and one tight moment does not fail the jobs that would start after it.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

from pinna205.config import RUNS_DIR
from pinna205.provenance import now

LOG_DIR = RUNS_DIR / "logs"
MAX_OOM_RETRIES = 5
OOM_HOLD = 1800                          # s after an out-of-memory error before a slot is given back
OOM_SIGNS = ("CUDA out of memory", "OutOfMemoryError")


def out_of_memory(log_path: Path) -> bool:
    """Whether the last attempt in a job log (after its last "=== " header) ended in a CUDA out-of-memory error;
    earlier attempts of the same job, appended to the same log, do not count."""
    try:
        with open(log_path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 65536))
            tail = f.read().decode(errors="replace")
    except OSError:
        return False
    last = tail.rsplit("\n=== ", 1)[-1]
    return any(s in last for s in OOM_SIGNS)


def read_jobs(path) -> list[dict]:
    jobs, seen = [], set()
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(maxsplit=2)
        if len(parts) < 3:
            raise ValueError(f"{path}:{n}: expected <name> <marker> <command>")
        name, marker, command = parts
        if name in seen:
            raise ValueError(f"{path}:{n}: job name {name} used twice")
        seen.add(name)
        jobs.append({"name": name, "marker": Path(marker).expanduser(), "command": command})
    return jobs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("jobfile", type=Path)
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    jobs = read_jobs(a.jobfile)
    todo = [j for j in jobs if not j["marker"].exists()]
    print(f"{a.jobfile.name}: {len(jobs)} jobs, {len(jobs) - len(todo)} done, {len(todo)} to run on "
          f"{a.slots} slots", flush=True)
    if a.dry_run:
        for j in todo:
            print(f"  {j['name']}: {j['command']}")
        return 0
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    status_file = LOG_DIR / f"queue_{a.jobfile.stem}.json"
    status = {j["name"]: {"state": "done" if j["marker"].exists() else "waiting", "command": j["command"]}
              for j in jobs}
    env = {**os.environ, "OMP_NUM_THREADS": str(a.threads), "MKL_NUM_THREADS": str(a.threads)}
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    running: dict[str, tuple[subprocess.Popen, object, float]] = {}

    def save() -> None:
        status_file.write_text(json.dumps(status, indent=1))

    def stop(signum, frame) -> None:
        for name, (proc, log, _) in running.items():
            os.killpg(proc.pid, signal.SIGTERM)
            status[name]["state"] = "stopped"
        save()
        sys.exit(130)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    queue, failed = list(todo), 0
    cap, retries, last_oom = a.slots, {}, 0.0   # jobs at a time now, out-of-memory retries, last such error
    while queue or running:
        while queue and len(running) < cap:
            j = queue.pop(0)
            log = open(LOG_DIR / f"{j['name']}.log", "a")
            log.write(f"\n=== {now()} {j['command']}\n")
            log.flush()
            proc = subprocess.Popen(shlex.split(j["command"]), stdout=log, stderr=subprocess.STDOUT, env=env,
                                    start_new_session=True)
            running[j["name"]] = (proc, log, time.time())
            status[j["name"]].update(state="running", started=now())
            print(f"  start {j['name']}", flush=True)
            save()
        time.sleep(2)
        for name in [n for n, (p, _, _) in running.items() if p.poll() is not None]:
            proc, log, t0 = running.pop(name)
            log.close()
            job = next(j for j in jobs if j["name"] == name)
            ok = proc.returncode == 0 and job["marker"].exists()
            if not ok and out_of_memory(LOG_DIR / f"{name}.log") and retries.get(name, 0) < MAX_OOM_RETRIES:
                retries[name] = retries.get(name, 0) + 1
                cap = max(1, cap - 1)
                last_oom = time.time()
                queue.insert(0, job)
                status[name].update(state="waiting", oom_retries=retries[name])
                print(f"  out of memory: {name}, queued again ({retries[name]}/{MAX_OOM_RETRIES}); "
                      f"{cap} at a time from now", flush=True)
                save()
                continue
            if ok and cap < a.slots and time.time() - last_oom > OOM_HOLD:
                cap += 1
            failed += not ok
            status[name].update(state="done" if ok else "failed", returncode=proc.returncode, finished=now(),
                                minutes=round((time.time() - t0) / 60, 1))
            print(f"  {'done' if ok else 'FAILED'} {name} ({status[name]['minutes']} min)"
                  f"{'' if ok else ', see ' + str(LOG_DIR / (name + '.log'))}", flush=True)
            save()
    print(f"{a.jobfile.name}: {failed} failed", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
