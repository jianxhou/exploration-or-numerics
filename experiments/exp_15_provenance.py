"""Git provenance of round 3 (docs/posthoc_protocol_r3.md), written to
results/exp_15_provenance.json so that the paper's event table is generated from an
artefact and does not depend on git at build time. Run in the working repository.

Usage:  python experiments/exp_15_provenance.py
"""
import json
import subprocess
from datetime import date
from pathlib import Path

ROOT = Path(__file__).parent.parent
OUT = ROOT / "results" / "exp_15_provenance.json"
FREEZE = "fccc28a"  # phase3-prereg
JOB_NAME = {"J0": "Control re-run with the default surrogate (120 cells) complete, gates and "
                  "control gate passed",
            "J1a": "Fixed-noise cells of Exploit, EI, eps-RS and eps-PF (1200) complete, gates "
                   "passed",
            "J1b": "Fixed-noise cells of LogEI and UCB (600) complete, gates passed",
            "J2": "Cells with their surrogate settings (540) complete, gates passed",
            "J3": "Cells of EI with BoTorch's default restart rule (300) complete, gates passed"}


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()


def commit(ref: str) -> dict:
    h, d, _hm, ts = git("log", "-1", "--format=%h %ad %ct", "--date=format:%Y-%m-%d %H:%M",
                        ref).split()
    return {"commit": h, "date": d, "ts": int(ts)}


def first_commit(path: str) -> dict | None:
    out = git("log", "--diff-filter=A", "--format=%h %ad %ct",
              "--date=format:%Y-%m-%d %H:%M", "--", path)
    if not out:
        return None
    h, d, _hm, ts = out.splitlines()[-1].split()
    return {"commit": h, "date": d, "ts": int(ts)}


def main() -> None:
    f = commit(FREEZE)
    f0 = date.fromisoformat(f["date"])
    events = [
        ("Round-3 protocol, part 1 (surrogate variants, cells, gates, failure rule)",
         commit("exp15-protocol-part1"),
         "no round-3 cell; results of rounds 1 and 2 and the reviewer's table visible"),
        ("Round-3 protocol, part 2 (analyses, framing rules with their sentences)",
         commit("exp15-protocol-part2"),
         "pilot cells only (seeds 900 and above, never analysed); no production cell"),
        ("Round-3 analysis script", first_commit("experiments/exp_15_analysis.py"),
         "no round-3 result read"),
        ("Pilot summary with the decision on the noise floor",
         first_commit("results/exp_15_pilot_summary.json"),
         "pilot cells only; counts, failures, timing and effective noise read"),
    ]
    # Receipts come before the analysis output: where both share a commit, the job had
    # passed its gates before the analysis ran.
    for job, name in JOB_NAME.items():
        g = ROOT / "results" / f"exp_15_gates_{job}.json"
        if g.exists() and json.loads(g.read_text()).get("passed") is True:
            events.append((name, first_commit(str(g.relative_to(ROOT))),
                           "job enters the analysis"))
    events.append(("First round-3 analysis output", first_commit("results/exp_15_analysis.json"),
                   "analyses first computed, on the jobs complete at that time"))
    what = {"A1": ("wording of one rule corrected; presentation added",
                   "results of the jobs complete at that time and one cold read seen"),
            "A2": ("one added quantity renamed, its absolute form and the terms of the budget "
                   "measure added",
                   "the same results, the cold read and its confirming pass seen"),
            "A3": ("sentence of the restart rule for a case that part 2 did not foresee",
                   "results of all five jobs seen")}
    for tag in git("tag", "--list", "exp15-protocol-amendment-*").split():
        key = tag.split("-")[-1]
        desc, state = what.get(key, ("correction", "results of the jobs complete at that time seen"))
        events.append((f"Protocol amendment R3-{key} ({desc})", commit(tag), state))
    rows = []
    for name, c, state in events:
        if c is None:
            continue
        rows.append({"event": name, **c, "state": state,
                     "day": (date.fromisoformat(c["date"]) - f0).days})
    rows.sort(key=lambda r: r["ts"])  # commit order; the clock times are not written out
    for r in rows:
        del r["ts"]
    OUT.write_text(json.dumps({"freeze": {"commit": f["commit"], "date": f["date"]},
                               "events": rows}, indent=1))
    print(f"wrote {OUT.name}: {len(rows)} events")


if __name__ == "__main__":
    main()
