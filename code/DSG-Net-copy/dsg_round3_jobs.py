"""Track and, at the account cutoff, stop only registered Round 3 server jobs."""
import argparse
import json
import os
from pathlib import Path
import signal
import time

ROOT = Path(__file__).resolve().parent
REGISTRY = ROOT / "runs/round3/jobs.json"


def proc(pid):
    path = Path("/proc") / str(pid)
    try:
        stat = (path / "stat").read_text().rsplit(")", 1)[1].split()
        argv = (path / "cmdline").read_bytes().split(b"\0")
        cwd = (path / "cwd").resolve(strict=True)
    except (ProcessLookupError, FileNotFoundError, PermissionError):
        return None
    return dict(pid=pid, parent=int(stat[1]), start=int(stat[19]), state=stat[0],
                command=" ".join(os.fsdecode(part) for part in argv if part),
                cwd=str(cwd))


def own(job):
    found = proc(job["pid"])
    if (found is None or found["state"] in ("Z", "X") or found["start"] != job["start"]):
        return None
    return found


def load():
    return json.loads(REGISTRY.read_text()) if REGISTRY.is_file() else []


def register(items):
    current = load()
    for value in items:
        pid, marker = value.split(":", 1)
        found = proc(int(pid))
        if found is None or found["state"] in ("Z", "X"):
            continue
        if found["cwd"] != str(ROOT) or marker not in found["command"]:
            raise ValueError(f"PID {pid} does not identify the given job in the DSG workspace")
        record = dict(**found, marker=marker)
        if not any(job["pid"] == found["pid"] and job["start"] == found["start"] for job in current):
            current.append(record)
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY.write_text(json.dumps(current, indent=2) + "\n")
    print(f"Recorded {len(current)} server jobs")


def send(job, sig):
    if own(job) is not None:
        try:
            os.kill(job["pid"], sig)
        except ProcessLookupError:
            pass


def tree(roots, freeze=False):
    group = {}
    frontier = roots
    while frontier:
        for job in frontier:
            group[job["pid"]] = job
            if freeze:
                send(job, signal.SIGSTOP)
        parents = {job["pid"] for job in frontier}
        next_level = []
        for path in Path("/proc").iterdir():
            if path.name.isdigit() and int(path.name) not in group:
                info = proc(int(path.name))
                if info and info["parent"] in parents and info["state"] not in ("Z", "X"):
                    next_level.append(info)
        frontier = next_level
    return list(group.values())


def active_roots():
    result = []
    for job in load():
        info = own(job)
        if info is None:
            continue
        if info["cwd"] == str(ROOT) and job["marker"] in info["command"]:
            result.append(info)
    return result


def stop(quota, destination, requested, keep):
    if not requested and (quota["windowDurationMins"] != 300 or quota["usedPercent"] < 90):
        raise ValueError("Expected an observed usage of at least 90% in the 300-minute window")
    # Files remain available for a post-cutoff audit.
    jobs = tree([job for job in active_roots() if job["pid"] not in keep], freeze=True)
    for job in reversed(jobs):
        send(job, signal.SIGTERM)
        send(job, signal.SIGCONT)
    for _ in range(25):
        if not any(own(job) for job in jobs):
            break
        time.sleep(0.2)
    for job in reversed(jobs):
        if own(job):
            send(job, signal.SIGKILL)
    for _ in range(10):
        if not any(own(job) for job in jobs):
            break
        time.sleep(0.2)
    active = [job for job in jobs if own(job)]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(dict(five_hour_window=quota, reason="user_requested" if requested else "quota",
                                          retained_for_verification=keep, registered=load(),
                                          stopped_verified_tree=jobs, still_alive=active), indent=2) + "\n")
    if active:
        raise RuntimeError("Verified process still running")
    print(f"Stopped {len(jobs)} registered job processes")


def main():
    global REGISTRY
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    cmds = parser.add_subparsers(dest="mode", required=True)
    add = cmds.add_parser("register")
    add.add_argument("job", nargs="+", metavar="PID:COMMAND_MARKER")
    cmds.add_parser("status")
    end = cmds.add_parser("stop")
    end.add_argument("quota", type=json.loads)
    end.add_argument("destination", type=Path)
    end.add_argument("--user-requested", action="store_true")
    end.add_argument("--keep", type=int, nargs="+", default=[])
    args = parser.parse_args()
    REGISTRY = args.registry
    if args.mode == "register":
        register(args.job)
    elif args.mode == "status":
        print(json.dumps(tree(active_roots()), indent=2))
    else:
        stop(args.quota, args.destination, args.user_requested, args.keep)


if __name__ == "__main__":
    main()
