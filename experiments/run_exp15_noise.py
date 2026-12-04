"""exp_15 round-3 ablation runner (docs/posthoc_protocol_r3.md, Part 1 committed before data).

Surrogate-noise ablation on the gradient-based code path of the frozen core matrix
(exp_08): same problems, arms, strategy settings, probe, seed-to-design mapping and
paired initial designs. Only the surrogate changes, except in J3, where EI uses
BoTorch's default restart seeding.

Jobs (two workers, in this order):
  J0   S0 control re-run     Branin, GoldsteinPriceLog x Exploit, EI          120 cells
  J1a  S1                    ten problems x Exploit, EI, eps-RS, eps-PF      1200 cells
  J1b  S1                    ten problems x LogEI, UCB (beta = 2)             600 cells
  J2   S2                    six problems with d <= 2 x Exploit, EI, eps-RS   540 cells
  J3   S0, EI with BoTorch's default restart seeding, ten problems            300 cells

Surrogates: S0 frozen default (inferred noise); S1 = S0 with the noise variance fixed at
1e-6 in raw objective units; S2 = the settings of the released code of De Ath et al.
(src/al_benchmark/surrogates/gp_exp15.py, docs/exp15_surrogate_audit.md).

Failure rule (protocol Part 1): an iteration whose fit or proposal raises is repeated
once with the same data; a second failure stores the cell as failed with its trajectory
so far. A failed cell is a cell file and is never rerun or edited.

Outputs:
  results/exp_15_matrix/<job>/{problem}__{arm}__s{seed:02d}.json   (local, untracked)
  results/exp_15_pilot/<stage>/...               (seeds >= 900, never analysed)
  results/exp_15_pilot_summary.json              (counts, timing, noise floor decision)

Usage:
  python experiments/run_exp15_noise.py --pilot [--workers 2]
  python experiments/run_exp15_noise.py --run --job J1a --workers 2
  python experiments/run_exp15_noise.py --gates --job J1a [--gates-out F]
  python experiments/run_exp15_noise.py --control-gate [--gates-out F]
The gate code prints counts only.
"""
import argparse
import itertools
import json
import os
import platform
import sys
import tempfile
import time
import traceback
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent
MATRIX_DIR = PROJECT_ROOT / "results" / "exp_15_matrix"
PILOT_DIR = PROJECT_ROOT / "results" / "exp_15_pilot"
PILOT_SUMMARY = PROJECT_ROOT / "results" / "exp_15_pilot_summary.json"
JUNE_MATRIX = PROJECT_ROOT / "results" / "exp_08_matrix"
TRAINING_DATA = Path(os.path.expanduser("~/projects/egreedy/training_data"))

T_FULL = 250
N_SEEDS = 30
SNAPSHOT_AT = (50, 100, 250)
PROTOCOL = "docs/posthoc_protocol_r3.md@exp15-protocol-part1"
RECORDED_VERSIONS = {"python": "3.11.15", "torch": "2.12.0", "botorch": "0.17.2",
                     "gpytorch": "1.15.2", "numpy": "2.4.6"}

PROBLEMS = {  # our name -> (De Ath training_data stem, dimension); the ten problems of exp_08
    "WangFreitas": ("WangFreitas", 1),
    "BraninForrester": ("BraninForrester", 2),
    "Branin": ("Branin", 2),
    "Cosines": ("Cosines", 2),
    "GoldsteinPriceLog": ("logGoldsteinPrice", 2),
    "SixHumpCamelLog": ("logSixHumpCamel", 2),
    "Hartmann6Log": ("logHartmann6", 6),
    "GSobolLog": ("logGSobol", 10),
    "RosenbrockLog": ("logRosenbrock", 10),
    "StyblinskiTangLog": ("logStyblinskiTang", 10),
}
TEN = list(PROBLEMS)
LOW_D = [p for p in TEN if PROBLEMS[p][1] <= 2]

JOBS = {
    "J0": {"surrogate": "S0", "arms": ["Exploit", "EI"],
           "problems": ["Branin", "GoldsteinPriceLog"]},
    "J1a": {"surrogate": "S1", "arms": ["Exploit", "EI", "eps-RS", "eps-PF"], "problems": TEN},
    "J1b": {"surrogate": "S1", "arms": ["LogEI", "UCB"], "problems": TEN},
    "J2": {"surrogate": "S2", "arms": ["Exploit", "EI", "eps-RS"], "problems": LOW_D},
    "J3": {"surrogate": "S0", "arms": ["EIdefault"], "problems": TEN},
}
JOB_ORDER = ["J0", "J1a", "J1b", "J2", "J3"]
JOB_TOTAL = {"J0": 120, "J1a": 1200, "J1b": 600, "J2": 540, "J3": 300}
PROBE_ARMS = ("EI", "LogEI")  # as in exp_08; EIdefault runs the stock call without the probe
SEEDING = {  # how the gradient-based restarts are seeded, per arm label
    "EI": "probe: initialize_q_batch on the Sobol pool",
    "LogEI": "probe: initialize_q_batch on the Sobol pool",
    "EIdefault": "optimize_acqf default: initialize_q_batch_nonneg, redraw active",
    "Exploit": "optimize_acqf default: initialize_q_batch",
    "UCB": "optimize_acqf default: initialize_q_batch",
    "eps-RS": "optimize_acqf default: initialize_q_batch (exploit branch)",
    "eps-PF": "optimize_acqf default: initialize_q_batch (exploit branch)",
}

# Pilot stages (seeds >= 900; pilot seed 900 + k uses design run 31 + k, which no
# production seed uses). Never analysed.
PILOT_PROBLEMS_S1 = ["WangFreitas", "Branin", "GoldsteinPriceLog", "Hartmann6Log", "GSobolLog"]
PILOT_STAGES = {
    "S1_lowered": {"surrogate": "S1", "floor": "lowered",
                   "arms": ["Exploit", "EI", "eps-RS", "eps-PF"],
                   "problems": PILOT_PROBLEMS_S1, "seeds": [900, 901]},
    "S1_default": {"surrogate": "S1", "floor": "default",
                   "arms": ["Exploit", "EI", "eps-RS", "eps-PF"],
                   "problems": PILOT_PROBLEMS_S1, "seeds": [900, 901]},
    "S2": {"surrogate": "S2", "floor": None, "arms": ["Exploit", "EI", "eps-RS"],
           "problems": ["WangFreitas", "Branin", "GoldsteinPriceLog"], "seeds": [900, 901]},
    "S0": {"surrogate": "S0", "floor": None, "arms": ["Exploit", "EI"],
           "problems": ["Branin"], "seeds": [900]},
    "J3": {"surrogate": "S0", "floor": None, "arms": ["EIdefault"],
           "problems": ["Branin", "GSobolLog"], "seeds": [900]},
}
PILOT_FAIL_FRACTION = 0.05
NOISE_PROBLEM_PER_DIM = ["WangFreitas", "Branin", "Hartmann6Log", "GSobolLog"]  # d = 1, 2, 6, 10

CONTROL_BOOT_B = 10000
CONTROL_BOOT_SEED = 20261129


def _assert_contract() -> None:
    """Fail closed if this runner drifts from the frozen registries."""
    sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
    import exp_09_prereg_analysis as e9
    import run_exp08_core as r8

    for p, (stem, dim) in PROBLEMS.items():
        ref = e9.TIER2_PROBLEMS[p]
        assert (ref[0], ref[1]) == (stem, dim), f"{p} stem/dim drift vs frozen registry"
        assert r8.PROBLEMS[p] == stem
    assert list(r8.PROBLEMS) == TEN
    assert T_FULL == e9.T_FULL == r8.T_FULL and N_SEEDS == e9.N_SEEDS == r8.N_SEEDS
    assert len(LOW_D) == 6
    for j, spec in JOBS.items():
        assert len(spec["arms"]) * len(spec["problems"]) * N_SEEDS == JOB_TOTAL[j], j
    assert r8.PROBE_ARMS == PROBE_ARMS


def _floor_decision() -> str:
    """The noise floor decided by the pilot, before any production cell (protocol Part 1)."""
    with open(PILOT_SUMMARY) as f:
        d = json.load(f)
    floor = d["decision"]["floor"]
    assert floor in ("lowered", "default")
    return floor


def _dir(job: str, pilot_stage: str | None = None) -> Path:
    return (PILOT_DIR / pilot_stage) if pilot_stage else (MATRIX_DIR / job)


def _out_path(job: str, problem: str, arm: str, seed: int, pilot_stage: str | None = None) -> Path:
    return _dir(job, pilot_stage) / f"{problem}__{arm}__s{seed:02d}.json"


def _versions() -> dict:
    import botorch
    import gpytorch
    import torch

    return {"python": platform.python_version(), "torch": torch.__version__,
            "botorch": botorch.__version__, "gpytorch": gpytorch.__version__,
            "numpy": np.__version__}


def _init_worker(n_threads: int) -> None:
    import torch

    warnings.filterwarnings("ignore")
    torch.set_num_threads(n_threads)


def _make_problem(name: str):
    sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
    import run_exp08_core as r8

    return r8._make_problem(name)


def _make_strategy(arm: str):
    """The exp_08 factories, unchanged. EIdefault is EI without the probe, i.e. the stock
    ``optimize_acqf(num_restarts=10, raw_samples=64)`` call of the frozen helper, with
    BoTorch's redraw of the raw samples left active (strategies/exp15_seeding.py)."""
    sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
    import run_exp08_core as r8

    if arm == "EIdefault":
        from al_benchmark.strategies.exp15_seeding import EIDefaultSeeding

        return EIDefaultSeeding()
    return r8._make_strategy(arm)


def _make_surrogate(kind: str, floor: str | None, seed: int):
    from al_benchmark.surrogates import gp_exp15 as G

    if kind == "S0":
        return G.S0Surrogate()
    if kind == "S1":
        return G.FixedNoiseGPSurrogate(floor=floor)
    if kind == "S2":
        return G.DeAthGPSurrogate(seed=seed)
    raise ValueError(kind)


def run_one(task: tuple) -> dict:
    """Execute one cell and write its JSON atomically.

    task = (job, problem, arm, seed, pilot_stage or None, floor or None)
    """
    job, problem_name, arm, seed, pilot_stage, floor = task
    try:
        from al_benchmark.core.bo_loop_exp15 import run_bo_exp15
        from al_benchmark.problems.death import load_death_initial_design

        kind = PILOT_STAGES[pilot_stage]["surrogate"] if pilot_stage else JOBS[job]["surrogate"]
        problem = _make_problem(problem_name)
        strategy = _make_strategy(arm)
        surrogate = _make_surrogate(kind, floor, seed)
        stem, _dim = PROBLEMS[problem_name]
        design_run = (31 + seed - 900) if pilot_stage else (seed + 1)
        design = load_death_initial_design(stem, design_run)
        m = int(design.shape[0])

        t0 = time.perf_counter()
        res = run_bo_exp15(problem=problem, strategy=strategy, seed=seed, n_iter=T_FULL - m,
                           initial_design=design, surrogate=surrogate, snapshot_at=SNAPSHOT_AT)
        wall = time.perf_counter() - t0

        y = res["train_y"].squeeze(-1).tolist()
        if res["status"] == "complete":
            assert len(y) == T_FULL, f"y length {len(y)} != {T_FULL}"
        record = {
            "job": job, "pilot_stage": pilot_stage, "status": res["status"],
            "arm": arm, "problem": problem_name, "seed": seed,
            "surrogate": kind, "noise_floor": floor, "seeding": SEEDING[arm],
            "death_design_run": design_run, "design_src": f"deAth:{stem}_{design_run}",
            "n_init": m, "n_iter": int(T_FULL - m), "n_evaluated": len(y),
            "x": res["train_x"].tolist(), "y": y,
            "best_so_far": np.maximum.accumulate(np.asarray(y)).tolist(),
            "wall_time_s": round(wall, 3), "versions": _versions(),
            "torch_threads": int(__import__("torch").get_num_threads()),
            "failures": res["failures"], "jitter": res["jitter"], "hyper": res["hyper"],
            "probe": res["probe"],  # list for EI/LogEI, None otherwise
            "posthoc_protocol": PROTOCOL,
        }
        out_dir = _dir(job, pilot_stage)
        out_dir.mkdir(parents=True, exist_ok=True)
        final = _out_path(job, problem_name, arm, seed, pilot_stage)
        with tempfile.NamedTemporaryFile("w", dir=out_dir, suffix=".tmp", delete=False) as f:
            json.dump(record, f)
            tmp = f.name
        os.replace(tmp, final)
        return {"ok": True, "task": task, "wall_s": wall, "status": res["status"]}
    except Exception:
        return {"ok": False, "task": task, "error": traceback.format_exc()}


MAX_ROUNDS = 6
CHUNK_SIZE = 40
STALL_TIMEOUT_S = 1800


def _kill_pool(pool: ProcessPoolExecutor) -> None:
    for proc in list(getattr(pool, "_processes", {}).values()):
        try:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass
    pool.shutdown(wait=False, cancel_futures=True)


def _tasks(job: str, floor: str | None) -> list:
    spec = JOBS[job]
    return [(job, p, a, s, None, floor)
            for p in spec["problems"] for a in spec["arms"] for s in range(N_SEEDS)]


def _run_tasks(tasks: list, n_workers: int, label: str) -> list:
    """Batch machinery of exp_08: fresh pool per chunk of 40, stall watchdog, atomic
    writes, skip-existing, bounded recovery rounds. Returns the failures of the last round."""
    total = len(tasks)
    n_threads = max(1, (os.cpu_count() or 8) // n_workers)
    t_start = time.perf_counter()
    rounds = 0
    failures: list = []
    while True:
        pending = [t for t in tasks if not _out_path(t[0], t[1], t[2], t[3], t[4]).exists()]
        if not pending:
            break
        arms = sorted({t[2] for t in pending})
        by_arm = [[t for t in pending if t[2] == a] for a in arms]
        pending = [t for batch in itertools.zip_longest(*by_arm) for t in batch if t is not None]
        rounds += 1
        if rounds > MAX_ROUNDS:
            print(f"Giving up after {MAX_ROUNDS} rounds; {len(pending)} cells missing.", flush=True)
            sys.exit(1)
        done0 = total - len(pending)
        print(f"{label} round {rounds}: {total} cells, {done0} complete, {len(pending)} to run, "
              f"{n_workers} workers (x{n_threads} threads).", flush=True)
        done = 0
        failures = []
        interrupted = None
        t_round = time.perf_counter()
        last_print = t_round
        for start in range(0, len(pending), CHUNK_SIZE):
            chunk = pending[start:start + CHUNK_SIZE]
            pool = ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker,
                                       initargs=(n_threads,))
            try:
                not_done = {pool.submit(run_one, t) for t in chunk}
                while not_done:
                    finished, not_done = wait(not_done, timeout=STALL_TIMEOUT_S,
                                              return_when=FIRST_COMPLETED)
                    if not finished:
                        interrupted = f"stall watchdog: no completion in {STALL_TIMEOUT_S}s"
                        break
                    for fut in finished:
                        res = fut.result()
                        done += 1
                        if not res["ok"]:
                            failures.append(res)
                            print(f"[ERROR] {res['task'][:4]}: {res['error'].splitlines()[-1]}",
                                  flush=True)
                    now = time.perf_counter()
                    if done % 25 < len(finished) or (now - last_print) > 120:
                        rate = done / (now - t_round)
                        eta = (len(pending) - done) / rate if rate > 0 else float("inf")
                        el = (now - t_start) / 60
                        print(f"  {done0 + done}/{total} | elapsed {el:.1f} min | "
                              f"ETA {eta / 60:.0f} min", flush=True)
                        last_print = now
            except BrokenProcessPool:
                interrupted = "pool broke"
            if interrupted:
                print(f"  [{interrupted}; killing pool, recomputing pending from disk]", flush=True)
                _kill_pool(pool)
                break
            pool.shutdown(wait=True)
        if interrupted and "stall" in interrupted:
            sys.exit(3)  # the queue driver counts stalls and resumes
        if interrupted or failures:
            continue
        break
    print(f"{label}: {total} cells on disk after {(time.perf_counter() - t_start) / 60:.1f} min, "
          f"{rounds} round(s).", flush=True)
    return failures


def cmd_run(job: str, n_workers: int) -> None:
    floor = None
    if JOBS[job]["surrogate"] == "S1":
        floor = _floor_decision()  # exists only after the pilot; S1 cannot start without it
    elif job != "J0":
        _floor_decision()  # nothing but the control runs before the pilot decision
    _run_tasks(_tasks(job, floor), n_workers, f"exp_15 {job}")
    n = len(list((MATRIX_DIR / job).glob("*__s[0-9][0-9].json")))
    if n != JOB_TOTAL[job]:
        sys.exit(1)


# ----------------------------------------------------------------------------
# Pilot
# ----------------------------------------------------------------------------
def _pilot_stage(stage: str, n_workers: int) -> dict:
    spec = PILOT_STAGES[stage]
    tasks = [("pilot", p, a, s, stage, spec["floor"])
             for p in spec["problems"] for a in spec["arms"] for s in spec["seeds"]]
    errors = _run_tasks(tasks, n_workers, f"exp_15 pilot {stage}")
    recs = []
    for t in tasks:
        path = _out_path(t[0], t[1], t[2], t[3], t[4])
        if path.exists():
            with open(path) as f:
                recs.append(json.load(f))
    n_failed = sum(r["status"] == "failed" for r in recs)
    finite = all(np.isfinite(np.asarray(r["y"], dtype=np.float64)).all()
                 and np.isfinite(np.asarray(r["x"], dtype=np.float64)).all() for r in recs)
    walls = [r["wall_time_s"] for r in recs]
    out = {
        "stage": stage, "surrogate": spec["surrogate"], "floor": spec["floor"],
        "n_declared": len(tasks), "n_files": len(recs),
        "n_complete": sum(r["status"] == "complete" for r in recs),
        "n_failed": n_failed, "n_runner_errors": len(errors),
        "failed_cells": [[r["problem"], r["arm"], r["seed"], r["n_evaluated"],
                          r["failures"][-1]["error_type"]]
                         for r in recs if r["status"] == "failed"],
        "all_stored_values_finite": bool(finite),
        "wall_time_s_median": float(np.median(walls)) if walls else None,
        "wall_time_s_max": float(np.max(walls)) if walls else None,
        "wall_time_s_by_problem": {
            p: float(np.median([r["wall_time_s"] for r in recs if r["problem"] == p]))
            for p in spec["problems"] if any(r["problem"] == p for r in recs)},
        "jitter_max": float(max([r["jitter"]["max"] for r in recs], default=0.0)),
        "n_cells_with_jitter": sum(r["jitter"]["n_warnings"] > 0 for r in recs),
        "likelihood_classes": sorted({h.get("likelihood", "?") for r in recs
                                      for h in r["hyper"].values() if "likelihood" in h}),
    }
    if spec["surrogate"] in ("S1", "S2"):
        eff = {}
        for p in NOISE_PROBLEM_PER_DIM:
            vals = {}
            for t in SNAPSHOT_AT:
                v = [r["hyper"][str(t)]["noise_std_units"] for r in recs
                     if r["problem"] == p and str(t) in r["hyper"]
                     and "noise_std_units" in r["hyper"][str(t)]]
                if v:
                    vals[str(t)] = {"min": float(min(v)), "max": float(max(v)), "n": len(v)}
            if vals:
                eff[p] = {"d": PROBLEMS[p][1], "noise_std_units_by_n_obs": vals}
        out["effective_noise_standardised_units"] = eff
    return out


def cmd_pilot(n_workers: int) -> None:
    """Pilot of every surrogate variant, then the noise-floor decision. Reports counts,
    finiteness, timing, jitter and the effective noise. No performance is read."""
    summary = {"protocol": PROTOCOL,
               "note": "pilot cells use seeds >= 900 and are never analysed", "stages": {}}
    s1 = _pilot_stage("S1_lowered", n_workers)
    summary["stages"]["S1_lowered"] = s1
    frac = (s1["n_failed"] + s1["n_runner_errors"]) / s1["n_declared"]
    if frac > PILOT_FAIL_FRACTION:
        floor = "default"
        summary["stages"]["S1_default"] = _pilot_stage("S1_default", n_workers)
    else:
        floor = "lowered"
    summary["decision"] = {
        "floor": floor, "rule": "lowered floor unless more than 5% of the pilot cells fail",
        "failed_fraction_lowered_floor": frac,
        "decided_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    for stage in ("S0", "J3", "S2"):
        try:
            summary["stages"][stage] = _pilot_stage(stage, n_workers)
        except SystemExit:
            summary["stages"][stage] = {"stage": stage, "error": "runner gave up"}
    summary["versions"] = _versions()
    with open(PILOT_SUMMARY, "w") as f:
        json.dump(summary, f, indent=1)
    for k, v in summary["stages"].items():
        print(f"  pilot {k}: files {v.get('n_files')}/{v.get('n_declared')}, failed "
              f"{v.get('n_failed')}, runner errors {v.get('n_runner_errors')}, finite "
              f"{v.get('all_stored_values_finite')}, median wall {v.get('wall_time_s_median')}",
              flush=True)
    print(f"  noise floor decision: {floor} (failed fraction {frac:.3f})", flush=True)


# ----------------------------------------------------------------------------
# Gates
# ----------------------------------------------------------------------------
def _load(job: str) -> dict:
    recs = {}
    for path in sorted((MATRIX_DIR / job).glob("*__s[0-9][0-9].json")):
        with open(path) as f:
            r = json.load(f)
        recs[(r["problem"], r["arm"], int(r["seed"]))] = r
    return recs


def cmd_gates(job: str) -> dict:
    """Round-2 gates (a)-(e) for one job, plus the records this round adds. Counts only."""
    sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
    import exp_09_prereg_analysis as e9

    spec = JOBS[job]
    recs = _load(job)
    optvals = e9._problem_optimal_values()
    expected = [(p, a, s) for p in spec["problems"] for a in spec["arms"] for s in range(N_SEEDS)]
    missing = [t for t in expected if t not in recs]
    extra = [t for t in recs if t not in set(expected)]
    complete = {k: r for k, r in recs.items() if r["status"] == "complete"}
    failed = {k: r for k, r in recs.items() if r["status"] == "failed"}
    short = [k for k, r in complete.items() if len(r["y"]) != T_FULL or len(r["x"]) != T_FULL]
    bad_failed = [k for k, r in failed.items()
                  if len(r["y"]) >= T_FULL or len(r["failures"]) < 2
                  or r["failures"][-1]["n_obs"] != len(r["y"])
                  or r["failures"][-1]["attempt"] != 2]
    ga = {"n_files": len(recs), "expected": JOB_TOTAL[job], "n_missing": len(missing),
          "n_unexpected": len(extra), "n_complete": len(complete), "n_failed": len(failed),
          "n_complete_wrong_length": len(short), "n_failed_not_under_rule": len(bad_failed),
          "passed": (len(recs) == JOB_TOTAL[job] and not missing and not extra and not short
                     and not bad_failed and len(complete) + len(failed) == len(recs))}

    bad, n_neg = [], 0
    for key, r in recs.items():
        y = np.asarray(r["y"], dtype=np.float64)
        x = np.asarray(r["x"], dtype=np.float64)
        ok = bool(np.isfinite(y).all() and np.isfinite(x).all())
        if r["status"] == "complete":
            tracks = e9._tracks_from_y(y, optvals[r["problem"]], None)
            ok = ok and bool(np.isfinite(tracks["precise_final"]))
        if not ok:
            bad.append(key)
        n_neg += int(float(np.nanmax(y)) > float(optvals[r["problem"]]))
    gb = {"n_nonfinite": len(bad), "bad_runs": [list(k) for k in bad[:20]], "passed": not bad}

    mismatches, n_checked = [], 0
    for p in spec["problems"]:
        stem, _dim = PROBLEMS[p]
        for s in range(N_SEEDS):
            ref = np.load(TRAINING_DATA / f"{stem}_{s + 1}.npz")["arr_0"].astype(np.float64)
            m = ref.shape[0]
            with open(JUNE_MATRIX / f"{p}__EI__s{s:02d}.json") as f:
                june = np.asarray(json.load(f)["x"], dtype=np.float64)[:m]
            for a in spec["arms"]:
                r = recs.get((p, a, s))
                if r is None:
                    mismatches.append((p, s, a, "missing run"))
                    continue
                n_checked += 1
                x0 = np.asarray(r["x"], dtype=np.float64)[:m]
                if int(r["n_init"]) != m or int(r["death_design_run"]) != s + 1:
                    mismatches.append((p, s, a, "n_init or design run differs"))
                if x0.shape != ref.shape or not np.array_equal(x0, ref):
                    mismatches.append((p, s, a, "differs from De Ath npz"))
                if x0.shape != june.shape or not np.array_equal(x0, june):
                    mismatches.append((p, s, a, "differs from the gradient-based EI cell"))
    gc = {"n_cells_checked": n_checked, "n_mismatches": len(mismatches),
          "mismatches": [list(map(str, mm)) for mm in mismatches[:20]],
          "passed": not mismatches and n_checked == JOB_TOTAL[job]}

    floor = None
    if spec["surrogate"] == "S1":
        floor = _floor_decision()
    want_lik = {"S0": "GaussianLikelihood", "S1": "FixedNoiseGaussianLikelihood",
                "S2": "FixedNoiseGaussianLikelihood"}[spec["surrogate"]]
    wrong_v = [k for k, r in recs.items() if r.get("versions") != RECORDED_VERSIONS]
    wrong_meta = [k for k, r in recs.items()
                  if r.get("posthoc_protocol") != PROTOCOL
                  or r.get("surrogate") != spec["surrogate"]
                  or r.get("job") != job or r.get("pilot_stage") is not None
                  or r.get("noise_floor") != floor or r.get("seeding") != SEEDING[r["arm"]]]
    wrong_probe = [k for k, r in complete.items()
                   if (k[1] in PROBE_ARMS) != bool(r.get("probe"))
                   or (k[1] in PROBE_ARMS and len(r["probe"]) != r["n_iter"])]
    missing_snap, wrong_lik, snap_err = [], [], 0
    for k, r in complete.items():
        for t in SNAPSHOT_AT:
            h = r["hyper"].get(str(t))
            if h is None:
                missing_snap.append(k)
            elif "error" in h:
                snap_err += 1
            elif h.get("likelihood") != want_lik:
                wrong_lik.append(k)
    gd = {"recorded_versions": RECORDED_VERSIONS, "n_version_mismatch": len(wrong_v),
          "n_metadata_mismatch": len(wrong_meta), "n_probe_mismatch": len(wrong_probe),
          "n_missing_hyperparameter_snapshots": len(missing_snap),
          "n_wrong_likelihood_class": len(wrong_lik), "expected_likelihood": want_lik,
          "n_snapshot_fit_errors_at_250": snap_err, "noise_floor": floor,
          "passed": not (wrong_v or wrong_meta or wrong_probe or missing_snap or wrong_lik)}

    ge = {"n_negative_clips": n_neg, "note": "reported; not a pass criterion"}
    by_cell = {}
    for (p, a, _s) in failed:
        by_cell[f"{p}|{a}"] = by_cell.get(f"{p}|{a}", 0) + 1
    jit = [r["jitter"]["max"] for r in recs.values()]
    gf = {"n_failed_cells": len(failed), "failed_by_problem_arm": by_cell,
          "n_cells_with_one_retry": sum(1 for r in complete.values() if r["failures"]),
          "n_cells_with_jitter": int(sum(v > 0 for v in jit)),
          "largest_jitter": float(max(jit, default=0.0)),
          "n_cells_with_jitter_in_proposal": int(sum(r["jitter"].get("n_in_proposal", 0) > 0
                                                      for r in recs.values())),
          "largest_jitter_in_proposal": float(max(
              [r["jitter"].get("max_in_proposal", 0.0) for r in recs.values()], default=0.0)),
          "note": "reported; failed cells are stored under the failure rule and counted"}

    gates = {"job": job, "surrogate": spec["surrogate"], "arms": spec["arms"],
             "a_file_count": ga, "b_finite": gb, "c_paired_designs_all_cells": gc,
             "d_versions_and_records": gd, "e_negative_clips": ge, "f_failures_and_jitter": gf}
    gates["passed"] = all(g["passed"] for g in (ga, gb, gc, gd))
    for name in ("a_file_count", "b_finite", "c_paired_designs_all_cells",
                 "d_versions_and_records"):
        print(f"  gate {name}: {'PASS' if gates[name]['passed'] else 'FAIL'}")
    print(f"  failed cells: {len(failed)}; cells with jitter: {gf['n_cells_with_jitter']}; "
          f"negative clips: {n_neg} (reported)")
    return gates


def cmd_control_gate() -> dict:
    """J0 control: for each problem-arm pair, the median final regret of the re-run must lie
    inside the 95% seed-bootstrap interval of the median of the June cells (exp_08).
    Writes medians and intervals to the receipt; prints PASS or FAIL only."""
    sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
    import exp_09_prereg_analysis as e9

    spec = JOBS["J0"]
    recs = _load("J0")
    optvals = e9._problem_optimal_values()
    rng = np.random.default_rng(CONTROL_BOOT_SEED)
    pairs, ok_all = [], True
    for p in spec["problems"]:
        for a in spec["arms"]:
            june, rerun, identical, n_failed = [], [], 0, 0
            for s in range(N_SEEDS):
                with open(JUNE_MATRIX / f"{p}__{a}__s{s:02d}.json") as f:
                    j = json.load(f)
                june.append(float(optvals[p] - np.max(np.asarray(j["y"], dtype=np.float64))))
                r = recs.get((p, a, s))
                if r is None or r["status"] != "complete":
                    n_failed += 1
                    continue
                rerun.append(float(optvals[p] - np.max(np.asarray(r["y"], dtype=np.float64))))
                identical += int(np.array_equal(np.asarray(r["x"], dtype=np.float64),
                                                np.asarray(j["x"], dtype=np.float64)))
            june = np.asarray(june)
            idx = rng.integers(0, N_SEEDS, size=(CONTROL_BOOT_B, N_SEEDS))
            boot = np.median(june[idx], axis=1)
            lo, hi = (float(v) for v in np.percentile(boot, [2.5, 97.5]))
            med = float(np.median(rerun)) if rerun else float("nan")
            ok = bool(n_failed == 0 and len(rerun) == N_SEEDS and lo <= med <= hi)
            ok_all &= ok
            pairs.append({"problem": p, "arm": a, "n_rerun_complete": len(rerun),
                          "n_missing_or_failed": n_failed,
                          "june_median_final_regret": float(np.median(june)),
                          "june_bootstrap_95": [lo, hi], "rerun_median_final_regret": med,
                          "n_trajectories_bit_identical_to_june": identical, "passed": ok})
    out = {"gate": "J0 control", "rule": "re-run median final regret inside the 95% seed-bootstrap "
           "interval of the June median, for each of the four problem-arm pairs",
           "bootstrap": {"B": CONTROL_BOOT_B, "seed": CONTROL_BOOT_SEED, "resampled": "seeds"},
           "pairs": pairs, "passed": bool(ok_all)}
    print(f"  J0 control gate: {'PASS' if ok_all else 'FAIL'} "
          f"(bit-identical trajectories: "
          f"{sum(q['n_trajectories_bit_identical_to_june'] for q in pairs)}/120)")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--gates", action="store_true")
    ap.add_argument("--control-gate", action="store_true")
    ap.add_argument("--job", choices=JOB_ORDER)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--gates-out", type=str, default=None)
    args = ap.parse_args()

    _assert_contract()
    if args.pilot:
        cmd_pilot(args.workers)
    elif args.run:
        cmd_run(args.job, args.workers)
    elif args.gates or args.control_gate:
        gates = cmd_control_gate() if args.control_gate else cmd_gates(args.job)
        if args.gates_out:
            with open(args.gates_out, "w") as f:
                json.dump(gates, f, indent=1)
        sys.exit(0 if gates["passed"] else 1)
    else:
        ap.error("choose --pilot, --run, --gates or --control-gate")


if __name__ == "__main__":
    main()
