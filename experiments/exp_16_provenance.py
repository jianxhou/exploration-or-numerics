"""Git provenance of round 4 (docs/posthoc_protocol_r4.md), written to
results/exp_16_provenance.json so that the paper's event table is generated from an
artefact and does not depend on git at build time. Run in the working repository.

Usage:  python experiments/exp_16_provenance.py
"""
import json
import subprocess
from datetime import date
from pathlib import Path

ROOT = Path(__file__).parent.parent
OUT = ROOT / "results" / "exp_16_provenance.json"
FREEZE = "fccc28a"  # phase3-prereg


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
        ("Round-4 protocol (job, pilot, gates, analyses, rules with their sentences)",
         commit("exp16-protocol"),
         "no round-4 cell; results of rounds 1 to 3 visible, with the fixed-noise comparisons "
         "that need no new cell"),
        ("Round-4 runner and the class that records the initialiser's fallback",
         first_commit("experiments/run_exp16_default_fixed.py"), "no round-4 cell"),
        ("Pilot summary with the decision to keep the fallback record",
         first_commit("results/exp_16_pilot_summary.json"),
         "pilot cells only (seed 900, never analysed); counts, timing, noise record and "
         "identity of inputs read"),
        ("Round-4 analysis script", first_commit("experiments/exp_16_analysis.py"),
         "no production cell read"),
    ]
    g = ROOT / "results" / "exp_16_gates_J4.json"
    if g.exists() and json.loads(g.read_text()).get("passed") is True:
        events.append(("Cells of EI with BoTorch's default restart rule and fixed noise (300) "
                       "complete, gates passed", first_commit(str(g.relative_to(ROOT))),
                       "job enters the analysis"))
    a = ROOT / "results" / "exp_16_analysis.json"
    if a.exists():
        # The first committed output holds the comparisons on round-3 cells only if it was
        # committed before the receipt; the output with J4 follows the receipt.
        hist = git("log", "--format=%h %ad %ct", "--date=format:%Y-%m-%d %H:%M", "--",
                   str(a.relative_to(ROOT))).splitlines()
        rc = first_commit(str(g.relative_to(ROOT))) if g.exists() else None
        firsts = {}
        for line in reversed(hist):
            h, d, _hm, ts = line.split()
            key = "with" if (rc is not None and int(ts) >= rc["ts"]) else "without"
            firsts.setdefault(key, {"commit": h, "date": d, "ts": int(ts)})
        if "without" in firsts:
            events.append(("Round-4 analysis output on round-3 cells (comparisons with LogEI, "
                           "probe record, check of the numbers already seen)",
                           firsts["without"], "no production cell read"))
        if "with" in firsts:
            events.append(("First round-4 analysis output with the new cells", firsts["with"],
                           "analyses with the new arm first computed"))
    what = {"A1": ("wording beside the rule sentences corrected; leave-one-problem-out values and "
                   "a bound for the failed cells added",
                   "results of the new cells and one cold read seen, with the values its readers "
                   "had computed")}
    for tag in git("tag", "--list", "exp16-protocol-amendment-*").split():
        key = tag.split("-")[-1]
        desc, state = what.get(key, ("correction", "results of the round seen"))
        events.append((f"Protocol amendment R4-{key} ({desc})", commit(tag), state))
    sens = ROOT / "results" / "exp_16_sensitivity.json"
    if sens.exists():
        events.append(("Round-4 sensitivity output of the amendment (one problem left out, "
                       "failed cells carried forward)", first_commit(str(sens.relative_to(ROOT))),
                       "computed after the amendment"))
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
