"""Git provenance of the round-2 protocol and analysis (docs/posthoc_protocol_r2.md), written
to results/exp_13_provenance.json so that the paper's event table is generated from an
artefact and does not depend on git at build time. Run in the working repository.

Usage:  python experiments/exp_13_provenance.py
"""
import json
import subprocess
from datetime import date
from pathlib import Path

ROOT = Path(__file__).parent.parent
OUT = ROOT / "results" / "exp_13_provenance.json"
FREEZE = "fccc28a"  # phase3-prereg


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()


def commit(ref: str) -> dict:
    h, d, hm, ts = git("log", "-1", "--format=%h %ad %ct", "--date=format:%Y-%m-%d %H:%M",
                       ref).split()
    return {"commit": h, "date": d, "time": hm, "ts": int(ts)}


def first_commit(path: str) -> dict:
    line = git("log", "--diff-filter=A", "--format=%h %ad %ct",
               "--date=format:%Y-%m-%d %H:%M", "--", path)
    h, d, hm, ts = line.splitlines()[-1].split()
    return {"commit": h, "date": d, "time": hm, "ts": int(ts)}


def main() -> None:
    f = commit(FREEZE)
    f0 = date.fromisoformat(f["date"])
    events = [
        ("Round-2 protocol, part 1 (arms, cells, gates)", commit("exp13-protocol-part1"),
         "no round-2 cell; results of the earlier sections visible"),
        ("Round-2 arms, runner and tests", first_commit("experiments/run_exp13_posthoc.py"),
         "pilot cells only (seeds 900 and above, never analysed)"),
        ("Round-2 protocol, analysis part: analyses, status rules, framings",
         commit("exp13-protocol-part2"),
         "no round-2 analysis computed"),
        ("Round-2 analysis script and first output", first_commit("experiments/exp_13_analysis.py"),
         "analyses first computed, on the arms of the earlier sections"),
        ("Protocol amendment R2-A2 (statuses per comparator, added measures)",
         commit("exp13-protocol-amendment-A2"),
         "interim results read; no threshold changed"),
        ("Protocol amendment R2-A3 (the measures and rules on their published runs)",
         commit("exp13-protocol-amendment-A3"),
         "a recomputation of part of the baseline seen; no rule changed"),
        ("Protocol amendment R2-A4 (change between budgets, probability by dimension group, "
         "two sensitivities of the baseline)",
         commit("exp13-protocol-amendment-A4"),
         "baseline computed and read; the added quantities already computed by readers"),
        ("Protocol amendment R2-A5 (two sensitivities of the additions of R2-A4)",
         commit("exp13-protocol-amendment-A5"),
         "additions of R2-A4 computed and read; both sensitivities already computed by readers"),
        ("Protocol amendment R2-A6 (C1 counts with two comparisons per arm; two readings of "
         "rules recorded)",
         commit("exp13-protocol-amendment-A6"),
         "all arms integrated and read; the counts already computed by readers"),
    ]
    rows = []
    for name, c, state in events:
        rows.append({"event": name, **c, "state": state,
                     "day": (date.fromisoformat(c["date"]) - f0).days})
    names = {"UCBschedNSGA2": "UCB (schedule), NSGA-II", "epsRSNSGA2": "eps-RS, NSGA-II",
             "UCBsched": "UCB (schedule), gradient-based"}
    for label in ("UCBschedNSGA2", "epsRSNSGA2", "UCBsched"):
        g = ROOT / "results" / f"exp_13_gates_{label}.json"
        if g.exists() and json.loads(g.read_text()).get("passed") is True:
            c = first_commit(str(g.relative_to(ROOT)))
            rows.append({"event": f"Cells of {names[label]} complete, gates passed", **c,
                         "state": "arm enters the analysis",
                         "day": (date.fromisoformat(c["date"]) - f0).days})
    rows.sort(key=lambda r: r["ts"])  # commit order; the clock times are not written out
    for r in rows:
        del r["ts"], r["time"]
    f = {"commit": f["commit"], "date": f["date"]}
    OUT.write_text(json.dumps({"freeze": f, "events": rows}, indent=1))
    print(f"wrote {OUT.name}: {len(rows)} events")


if __name__ == "__main__":
    main()
