"""Check accepted objectives and the artifact for each manifest entry."""
import argparse
import json
import math
from pathlib import Path
from urllib.request import urlopen

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--url", default="http://127.0.0.1:8765")
parser.add_argument("--inputs", type=Path, default=Path("demo"))
parser.add_argument("--results", type=Path, default=Path("results"))
args = parser.parse_args()
manifest = json.loads((args.inputs / "manifest.json").read_text())
with urlopen(args.url + "/status", timeout=5) as response:
    jobs = {row["id"]: row for row in json.load(response)["jobs"]}

errors = []
if set(jobs) != {entry["id"] for entry in manifest}:
    errors.append("Queue job IDs differ from the manifest")
for entry in manifest:
    row = jobs.get(entry["id"], {})
    result = row.get("result") or {}
    objective = result.get("objective")
    print(entry["id"], row.get("state"), f"attempt={row.get('attempt')}",
          f"objective={objective}", f"worker={row.get('worker')}")
    expected = entry.get("expected_objective")
    if row.get("state") != "done":
        errors.append(f"{entry['id']}: not done")
        continue
    if expected is not None and (objective is None or not math.isclose(
        float(objective), float(expected), rel_tol=1e-9, abs_tol=1e-8
    )):
        errors.append(f"{entry['id']}: expected {expected}, got {objective}")
    artifact = args.results / result["artifacts"]
    try:
        if json.loads((artifact / "result.json").read_text()) != result:
            errors.append(f"{entry['id']}: result artifact differs from queue")
        for filename in ("scip.log", "time.txt"):
            if (artifact / filename).stat().st_size == 0:
                errors.append(f"{entry['id']}: empty {filename}")
    except (OSError, ValueError) as exc:
        errors.append(f"{entry['id']}: {exc}")
if errors:
    raise SystemExit("\n".join(errors))
print(f"OK: {len(manifest)} jobs")
