"""Persistent queue with one SQLite writer and expiring attempt tokens."""
import hashlib
import json
import os
import sqlite3
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

INPUTS = Path(os.getenv("INPUTS", "/inputs"))
STATE = Path(os.getenv("STATE", "/state"))
LEASE = float(os.getenv("LEASE_SECONDS", "30"))


def setup():
    manifest = json.loads((INPUTS / "manifest.json").read_text())
    jobs = {}
    for job in manifest:
        job_id = job["id"]
        if not job_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in job_id):
            raise ValueError(f"Invalid job ID: {job_id}")
        if job_id in jobs:
            raise ValueError(f"Duplicate job ID: {job_id}")
        for key in ("input", "settings"):
            name = job[key]
            path = INPUTS / name
            if Path(name).name != name or not path.resolve().is_relative_to(INPUTS.resolve()):
                raise ValueError(f"Invalid input path: {name}")
            job[key + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        jobs[job_id] = json.dumps(job, sort_keys=True)
    if not jobs or LEASE < 3:
        raise ValueError("Expected a nonempty manifest and a lease of at least 3 seconds")
    STATE.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(STATE / "queue.sqlite")
    db.row_factory = sqlite3.Row
    db.executescript("""
        CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY, spec TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'pending',
            attempt INTEGER NOT NULL DEFAULT 0, token TEXT, worker TEXT, expires REAL,
            result TEXT
        );
    """)
    with db:
        previous = dict(db.execute("SELECT id, spec FROM jobs"))
        if previous and previous != jobs:
            raise ValueError("Inputs or manifest changed. Use a new Compose project for a new series.")
        db.executemany("INSERT OR IGNORE INTO jobs(id, spec) VALUES (?, ?)", jobs.items())
    return db


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, value):
        body = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/status":
            return self.reply(404, {})
        with self.server.db as db:
            rows = [dict(row) for row in db.execute(
                "SELECT id, state, attempt, worker, expires, result FROM jobs ORDER BY id"
            )]
        for row in rows:
            if row["result"]:
                row["result"] = json.loads(row["result"])
        self.reply(200, {"jobs": rows})

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with self.server.db as db:
                status, result = self.update(db, body)
        except (KeyError, TypeError, ValueError) as exc:
            return self.reply(400, {"error": str(exc)})
        self.reply(status, result)

    def update(self, db, body):
        now = time.time()
        if self.path == "/claim":
            worker = body["worker"]
            current = db.execute(
                "SELECT * FROM jobs WHERE state='running' AND worker=? AND expires>?",
                (worker, now),
            ).fetchone()
            if current is not None:
                return 200, {"job": json.loads(current["spec"]), "token": current["token"],
                             "lease_seconds": LEASE, "attempt": current["attempt"]}
            row = db.execute("""
                SELECT * FROM jobs WHERE state='pending' OR (state='running' AND expires<=?)
                ORDER BY id LIMIT 1
            """, (now,)).fetchone()
            if row is None:
                active = db.execute("SELECT 1 FROM jobs WHERE state='running' LIMIT 1").fetchone()
                return 200, {"job": None, "finished": active is None}
            token = uuid.uuid4().hex
            db.execute("""
                UPDATE jobs SET state='running', worker=?, token=?, expires=?, attempt=attempt+1
                WHERE id=?
            """, (worker, token, now + LEASE, row["id"]))
            return 200, {"job": json.loads(row["spec"]), "token": token,
                         "lease_seconds": LEASE, "attempt": row["attempt"] + 1}

        if self.path not in ("/heartbeat", "/complete"):
            return 404, {}
        row = db.execute("SELECT * FROM jobs WHERE id=?", (body["id"],)).fetchone()
        if row is None or row["token"] != body["token"]:
            return 409, {}
        if self.path == "/complete" and row["state"] in ("done", "failed"):
            return 200, {}
        if row["state"] != "running" or row["expires"] <= now:
            return 409, {}
        if self.path == "/heartbeat":
            db.execute("UPDATE jobs SET expires=? WHERE id=?", (now + LEASE, row["id"]))
        else:
            result = body["result"]
            db.execute("UPDATE jobs SET state=?, result=?, expires=NULL WHERE id=?",
                       ("done" if result["success"] else "failed", json.dumps(result), row["id"]))
        return 200, {}


if __name__ == "__main__":
    with HTTPServer(("0.0.0.0", int(os.getenv("PORT", "8765"))), Handler) as server:
        server.db = setup()
        print(f"Queue ready, lease {LEASE:g}s")
        server.serve_forever()
