"""Pull one job at a time. Preserve logs under the unique attempt token."""
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import time
import uuid
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

URL = os.getenv("COORDINATOR", "http://coordinator:8765")
INPUTS = Path(os.getenv("INPUTS", "/inputs")).resolve()
RESULTS = Path(os.getenv("RESULTS", "/results"))
WORKER = f"{socket.gethostname()}-{uuid.uuid4().hex[:8]}"
DELAY = float(os.getenv("START_DELAY_SECONDS", "0"))
STOP = False


def stop(*args):
    global STOP
    STOP = True


def request(route, payload):
    req = Request(URL + route, json.dumps(payload).encode(),
                  {"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=2) as response:
            return json.load(response)
    except HTTPError as exc:
        if exc.code == 409:
            raise LeaseLost from exc
        raise


class LeaseLost(Exception):
    pass


def process(claim, deadline):
    job, token = claim["job"], claim["token"]
    lease = claim["lease_seconds"]
    ref = {"id": job["id"], "token": token}
    directory = RESULTS / job["id"] / token
    directory.mkdir(parents=True, exist_ok=True)
    proc = None
    next_ping = time.monotonic()

    def heartbeat():
        nonlocal next_ping, deadline
        now = time.monotonic()
        if STOP or now >= deadline:
            raise LeaseLost
        if now >= next_ping:
            try:
                request("/heartbeat", ref)
            except OSError:
                next_ping = now + 0.5
            else:
                deadline = now + lease
                next_ping = now + lease / 3

    print(f"Started {job['id']} attempt={claim['attempt']} worker={WORKER}", flush=True)
    started = time.monotonic()
    log = directory / "scip.log"
    metrics = directory / "time.txt"
    try:
        try:
            for key in ("input", "settings"):
                path = INPUTS / job[key]
                if hashlib.sha256(path.read_bytes()).hexdigest() != job[key + "_sha256"]:
                    raise ValueError(f"Checksum changed: {path}")
            until = time.monotonic() + DELAY
            while time.monotonic() < until:
                heartbeat()
                time.sleep(0.1)
            heartbeat()
            with log.open("wb") as stream:
                proc = subprocess.Popen(
                    ["/usr/bin/time", "-v", "-o", str(metrics), "scip",
                     "-s", job["settings"], "-f", job["input"]],
                    cwd=INPUTS, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
                    env={**os.environ, "LC_ALL": "C"},
                )
                while proc.poll() is None:
                    heartbeat()
                    time.sleep(0.1)
            # Keep memory bounded even for large solver logs.
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 131072))
                output = stream.read().decode(errors="replace")
            statuses = re.findall(r"^SCIP Status\s*:\s*(.+)$", output, re.M)
            bounds = re.findall(r"^\s*Primal Bound\s*:\s*(\S+)", output, re.M)
            rss = re.findall(r"Maximum resident set size \(kbytes\):\s*(\d+)",
                             metrics.read_text() if metrics.exists() else "")
            result = {
                "returncode": proc.returncode, "scip_status": statuses[-1] if statuses else None,
                "objective": bounds[-1] if statuses and "optimal solution found" in statuses[-1] and bounds else None,
                "peak_rss_kib": int(rss[-1]) if rss else None,
                "success": proc.returncode == 0 and bool(statuses)
                and statuses[-1].startswith("problem is solved"),
            }
        except (OSError, ValueError) as exc:
            result = {"success": False, "error": str(exc)}
        result.update(worker=WORKER, attempt=claim["attempt"], elapsed_seconds=time.monotonic() - started,
                      artifacts=f"{job['id']}/{token}")
        tmp = directory / "result.tmp"
        tmp.write_text(json.dumps(result, indent=2) + "\n")
        tmp.replace(directory / "result.json")
        while not STOP and time.monotonic() < deadline:
            try:
                request("/complete", {**ref, "result": result})
            except OSError:
                time.sleep(0.5)
            else:
                print(f"Accepted {job['id']} success={result['success']}", flush=True)
                return
        raise LeaseLost
    except LeaseLost:
        print(f"Stopped attempt for {job['id']} (shutdown or expired lease)", flush=True)
    finally:
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()


def main():
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    while not STOP:
        started = time.monotonic()
        try:
            claim = request("/claim", {"worker": WORKER})
        except OSError:
            time.sleep(1)
            continue
        if claim["job"] is not None:
            process(claim, started + claim["lease_seconds"])
        elif claim["finished"]:
            return
        else:
            time.sleep(0.5)


if __name__ == "__main__":
    main()
