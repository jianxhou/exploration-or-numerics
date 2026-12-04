"""exp_16 round-4 runner (docs/posthoc_protocol_r4.md, tag exp16-protocol, committed before data).

One job on the gradient-based code path of round 3:

  J4  S1 (noise fixed at 1e-6 in raw units, lowered floor), arm EIdefault exactly as in J3
      (stock optimize_acqf, 10 restarts, 64 raw samples, BoTorch's redraw active, no probe),
      ten problems, seeds 0 to 29, T = 250                                        300 cells

The loop (``run_bo_exp15``), the surrogate (``FixedNoiseGPSurrogate``), the arm
(``EIDefaultSeeding``) and the problem factory are imported from the frozen round-3 files and
not changed. The batch machinery below repeats the one of the frozen runner.

One addition to the cell record (protocol, "One addition to the cell record"): the iterations
at which BoTorch's initialiser ended with its fallback warning. The pilot decides whether the
recording class is used (results/exp_16_pilot_summary.json, field decision.recording).

Outputs:
  results/exp_16_matrix/J4/{problem}__EIdefault__s{seed:02d}.json   (local, untracked)
  results/exp_16_pilot/<variant>/...                  (seeds >= 900, never analysed)
  results/exp_16_pilot_summary.json                   (checks, timing, recording decision)

Usage:
  python experiments/run_exp16_default_fixed.py --pilot [--workers 2]
  python experiments/run_exp16_default_fixed.py --run --workers 2
  python experiments/run_exp16_default_fixed.py --gates [--gates-out F]
The pilot and gate code print counts and pass or fail only.
"""
import argparse
import json
import os
import sys
import tempfile
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
import run_exp15_noise as r15  # noqa: E402  (frozen round-3 runner; imported, not changed)

MATRIX_DIR = PROJECT_ROOT / "results" / "exp_16_matrix"
PILOT_DIR = PROJECT_ROOT / "results" / "exp_16_pilot"
PILOT_SUMMARY = PROJECT_ROOT / "results" / "exp_16_pilot_summary.json"
J1A_DIR = r15.MATRIX_DIR / "J1a"
J3_DIR = r15.MATRIX_DIR / "J3"

JOB = "J4"
ARM = "EIdefault"
SURROGATE = "S1"
T_FULL = r15.T_FULL
N_SEEDS = r15.N_SEEDS
SNAPSHOT_AT = r15.SNAPSHOT_AT
TEN = r15.TEN
PROBLEMS = r15.PROBLEMS
JOB_TOTAL = len(TEN) * N_SEEDS
PROTOCOL = "docs/posthoc_protocol_r4.md@exp16-protocol"
RECORDED_VERSIONS = r15.RECORDED_VERSIONS
SEEDING = r15.SEEDING[ARM]
RAW_NOISE = 1e-6
NOISE_RTOL = 1e-9

# Pilot (seed 900 uses design run 31, which no production seed uses). Never analysed.
PILOT_SEED = 900
PILOT_TASKS = [("Branin", "j3_a"), ("Branin", "j3_b"), ("Branin", "rec"),
               ("GSobolLog", "j3_a"), ("GSobolLog", "rec")]
RECORDING_VARIANTS = ("rec",)

MAX_ROUNDS = r15.MAX_ROUNDS
CHUNK_SIZE = r15.CHUNK_SIZE
STALL_TIMEOUT_S = r15.STALL_TIMEOUT_S


def _assert_contract() -> None:
    """Fail closed if the frozen runner or the round-3 decisions drift from what J4 declares."""
    r15._assert_contract()
    assert JOB_TOTAL == 300 and len(TEN) == 10
    assert r15.JOBS["J3"]["arms"] == [ARM] and r15.JOBS["J1a"]["surrogate"] == SURROGATE
    assert SEEDING == "optimize_acqf default: initialize_q_batch_nonneg, redraw active"
    assert r15._floor_decision() == "lowered"
    from al_benchmark.strategies.exp15_seeding import EIDefaultSeeding
    from al_benchmark.strategies.exp16_recording import EIDefaultSeedingRecorded
    from al_benchmark.surrogates.gp_exp15 import RAW_NOISE as frozen_noise

    assert issubclass(EIDefaultSeedingRecorded, EIDefaultSeeding)
    assert type(r15._make_strategy(ARM)) is EIDefaultSeeding
    assert frozen_noise == RAW_NOISE


def _recording_decision() -> bool:
    """The recording decision of the pilot, taken before any production cell."""
    with open(PILOT_SUMMARY) as f:
        d = json.load(f)
    word = d["decision"]["recording"]
    assert word in ("kept", "dropped")
    return word == "kept"


def _dir(variant: str | None) -> Path:
    return (PILOT_DIR / variant) if variant else (MATRIX_DIR / JOB)


def _out_path(problem: str, seed: int, variant: str | None) -> Path:
    return _dir(variant) / f"{problem}__{ARM}__s{seed:02d}.json"


def _make_strategy(recording: bool):
    if recording:
        from al_benchmark.strategies.exp16_recording import EIDefaultSeedingRecorded

        return EIDefaultSeedingRecorded()
    return r15._make_strategy(ARM)  # the J3 class, built by the frozen factory


def run_one(task: tuple) -> dict:
    """Execute one cell and write its JSON atomically.

    task = (problem, seed, pilot variant or None, recording)
    """
    problem_name, seed, variant, recording = task
    try:
        from al_benchmark.core.bo_loop_exp15 import run_bo_exp15
        from al_benchmark.problems.death import load_death_initial_design

        floor = "lowered"
        problem = r15._make_problem(problem_name)
        strategy = _make_strategy(recording)
        surrogate = r15._make_surrogate(SURROGATE, floor, seed)
        stem, _dim = PROBLEMS[problem_name]
        design_run = (31 + seed - 900) if variant else (seed + 1)
        design = load_death_initial_design(stem, design_run)
        m = int(design.shape[0])

        t0 = time.perf_counter()
        res = run_bo_exp15(problem=problem, strategy=strategy, seed=seed, n_iter=T_FULL - m,
                           initial_design=design, surrogate=surrogate, snapshot_at=SNAPSHOT_AT)
        wall = time.perf_counter() - t0

        y = res["train_y"].squeeze(-1).tolist()
        if res["status"] == "complete":
            assert len(y) == T_FULL, f"y length {len(y)} != {T_FULL}"
        if recording:
            fallback = {"recorded": True, "n_obs": [int(v) for v in strategy.fallback_n_obs],
                        "n_calls": int(strategy.n_calls)}
        else:
            fallback = {"recorded": False}
        record = {
            "job": JOB, "pilot_stage": variant, "status": res["status"],
            "arm": ARM, "problem": problem_name, "seed": seed,
            "surrogate": SURROGATE, "noise_floor": floor, "seeding": SEEDING,
            "death_design_run": design_run, "design_src": f"deAth:{stem}_{design_run}",
            "n_init": m, "n_iter": int(T_FULL - m), "n_evaluated": len(y),
            "x": res["train_x"].tolist(), "y": y,
            "best_so_far": np.maximum.accumulate(np.asarray(y)).tolist(),
            "wall_time_s": round(wall, 3), "versions": r15._versions(),
            "torch_threads": int(__import__("torch").get_num_threads()),
            "failures": res["failures"], "jitter": res["jitter"], "hyper": res["hyper"],
            "probe": res["probe"],  # None: the arm runs without the probe
            "fallback": fallback, "strategy_class": type(strategy).__name__,
            "posthoc_protocol": PROTOCOL,
        }
        out_dir = _dir(variant)
        out_dir.mkdir(parents=True, exist_ok=True)
        final = _out_path(problem_name, seed, variant)
        with tempfile.NamedTemporaryFile("w", dir=out_dir, suffix=".tmp", delete=False) as f:
            json.dump(record, f)
            tmp = f.name
        os.replace(tmp, final)
        return {"ok": True, "task": task, "wall_s": wall, "status": res["status"]}
    except Exception:
        return {"ok": False, "task": task, "error": traceback.format_exc()}


def _run_tasks(tasks: list, n_workers: int, label: str) -> list:
    """Batch machinery of exp_08 and exp_15: fresh pool per chunk of 40, stall watchdog,
    atomic writes, skip-existing, bounded recovery rounds. Returns the failures of the last
    round."""
    total = len(tasks)
    n_threads = max(1, (os.cpu_count() or 8) // n_workers)
    t_start = time.perf_counter()
    rounds = 0
    failures: list = []
    while True:
        pending = [t for t in tasks if not _out_path(t[0], t[1], t[2]).exists()]
        if not pending:
            break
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
            pool = ProcessPoolExecutor(max_workers=n_workers, initializer=r15._init_worker,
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
                            print(f"[ERROR] {res['task'][:3]}: {res['error'].splitlines()[-1]}",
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
                r15._kill_pool(pool)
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


def cmd_run(n_workers: int) -> None:
    recording = _recording_decision()  # exists only after the pilot
    tasks = [(p, s, None, recording) for p in TEN for s in range(N_SEEDS)]
    _run_tasks(tasks, n_workers, f"exp_16 {JOB}")
    n = len(list((MATRIX_DIR / JOB).glob("*__s[0-9][0-9].json")))
    if n != JOB_TOTAL:
        sys.exit(1)


# ----------------------------------------------------------------------------
# Pilot
# ----------------------------------------------------------------------------
def _leading_agreement(xa: np.ndarray, xb: np.ndarray) -> int:
    """Number of leading evaluations on which two runs have bit-identical inputs."""
    n = min(len(xa), len(xb))
    for i in range(n):
        if not np.array_equal(xa[i], xb[i]):
            return i
    return n


def _j3_seeding_strings() -> dict:
    out = {}
    for path in J3_DIR.glob("*__s[0-9][0-9].json"):
        with open(path) as f:
            s = json.load(f)["seeding"]
        out[s] = out.get(s, 0) + 1
    return out


def _j1a_noise(problem: str) -> dict:
    """Hyperparameter records of the J1a cells of one problem: noise in raw units and the
    range of the standardised value per snapshot. Reads the hyper field only."""
    raw_dev, floors, liks = 0.0, set(), set()
    std = {str(t): [] for t in SNAPSHOT_AT}
    n = 0
    for path in J1A_DIR.glob(f"{problem}__*__s[0-9][0-9].json"):
        with open(path) as f:
            r = json.load(f)
        if r["status"] != "complete":
            continue
        n += 1
        for t in SNAPSHOT_AT:
            h = r["hyper"].get(str(t))
            if not h or "error" in h:
                continue
            raw_dev = max(raw_dev, abs(h["noise_raw_units"] - RAW_NOISE) / RAW_NOISE)
            floors.add(h.get("floor"))
            liks.add(h.get("likelihood"))
            std[str(t)].append(h["noise_std_units"])
    return {"n_complete_cells": n, "max_relative_deviation_of_raw_noise": raw_dev,
            "floors": sorted(str(v) for v in floors), "likelihood_classes": sorted(liks),
            "noise_std_units_range": {t: [float(min(v)), float(max(v))] for t, v in std.items() if v}}


def cmd_pilot(n_workers: int) -> None:
    """Pilot of J4: five cells with seed 900. Checks the likelihood and the effective noise
    against the J1a cells, the seeding string against the J3 cells, the fallback recording on
    Branin, and the runtime. No performance is read."""
    tasks = [(p, PILOT_SEED, v, v in RECORDING_VARIANTS) for p, v in PILOT_TASKS]
    errors = _run_tasks(tasks, n_workers, "exp_16 pilot")
    recs = {}
    for p, v in PILOT_TASKS:
        path = _out_path(p, PILOT_SEED, v)
        if path.exists():
            with open(path) as f:
                recs[(p, v)] = json.load(f)

    cells = []
    lik_ok = noise_ok = seed_ok = finite_ok = True
    j3_strings = _j3_seeding_strings()
    j1a = {p: _j1a_noise(p) for p in sorted({p for p, _v in PILOT_TASKS})}
    for (p, v), r in recs.items():
        hyp = {t: h for t, h in r["hyper"].items() if "error" not in h}
        liks = sorted({h["likelihood"] for h in hyp.values()})
        dev = max((abs(h["noise_raw_units"] - RAW_NOISE) / RAW_NOISE for h in hyp.values()),
                  default=float("nan"))
        rel = max((abs(h["noise_std_units"] * h["y_std"] ** 2 - RAW_NOISE) / RAW_NOISE
                   for h in hyp.values()), default=float("nan"))
        uniform = all(h["noise_std_units_min"] == h["noise_std_units_max"] for h in hyp.values())
        floors = sorted({str(h.get("floor")) for h in hyp.values()})
        c_lik = liks == ["FixedNoiseGaussianLikelihood"] and len(hyp) == len(SNAPSHOT_AT)
        c_noise = bool(dev <= NOISE_RTOL and rel <= NOISE_RTOL and uniform and floors == ["lowered"]
                       and j1a[p]["max_relative_deviation_of_raw_noise"] <= NOISE_RTOL
                       and j1a[p]["floors"] == ["lowered"]
                       and j1a[p]["likelihood_classes"] == ["FixedNoiseGaussianLikelihood"])
        c_seed = bool(list(j3_strings) == [r["seeding"]])
        c_fin = bool(np.isfinite(np.asarray(r["y"], dtype=np.float64)).all()
                     and np.isfinite(np.asarray(r["x"], dtype=np.float64)).all())
        lik_ok &= c_lik
        noise_ok &= c_noise
        seed_ok &= c_seed
        finite_ok &= c_fin
        cells.append({
            "problem": p, "variant": v, "strategy_class": r["strategy_class"],
            "status": r["status"], "n_evaluated": r["n_evaluated"],
            "n_failed_attempts": len(r["failures"]), "wall_time_s": r["wall_time_s"],
            "torch_threads": r["torch_threads"], "jitter_max": r["jitter"]["max"],
            "likelihood_classes": liks, "max_relative_deviation_of_raw_noise": dev,
            "noise_std_units": {t: h["noise_std_units"] for t, h in hyp.items()},
            "noise_std_units_range_J1a_same_problem": j1a[p]["noise_std_units_range"],
            "floor": floors, "seeding": r["seeding"],
            "fallback_recorded": r["fallback"]["recorded"],
            "n_fallback_iterations": (len(set(r["fallback"]["n_obs"]))
                                      if r["fallback"]["recorded"] else None),
            "first_fallback_n_obs": (min(r["fallback"]["n_obs"])
                                     if r["fallback"]["recorded"] and r["fallback"]["n_obs"] else None),
            "n_calls": r["fallback"].get("n_calls"),
            "checks": {"likelihood_fixed_noise": c_lik, "effective_noise_as_J1a": c_noise,
                       "seeding_string_equals_J3": c_seed, "stored_values_finite": c_fin}})

    agree = {}
    rec_pass = False
    need = [("Branin", "j3_a"), ("Branin", "j3_b"), ("Branin", "rec")]
    if all(k in recs and recs[k]["status"] == "complete" for k in need):
        xa, xb, xr = (np.asarray(recs[k]["x"], dtype=np.float64) for k in need)
        n_ab = _leading_agreement(xa, xb)
        n_ra = _leading_agreement(xr, xa)
        n_rb = _leading_agreement(xr, xb)
        rec_pass = bool(max(n_ra, n_rb) >= n_ab)
        agree["Branin"] = {"n_j3a_j3b": n_ab, "n_rec_j3a": n_ra, "n_rec_j3b": n_rb,
                           "n_evaluations": T_FULL, "passed": rec_pass}
    k2 = [("GSobolLog", "j3_a"), ("GSobolLog", "rec")]
    if all(k in recs and recs[k]["status"] == "complete" for k in k2):
        xa, xr = (np.asarray(recs[k]["x"], dtype=np.float64) for k in k2)
        agree["GSobolLog"] = {"n_rec_j3a": _leading_agreement(xr, xa), "n_evaluations": T_FULL,
                              "note": "reported; the check is the one on Branin"}

    complete = len(recs) == len(PILOT_TASKS) and not errors
    summary = {
        "protocol": PROTOCOL, "note": "pilot cells use seed 900 and are never analysed",
        "n_declared": len(PILOT_TASKS), "n_files": len(recs), "n_runner_errors": len(errors),
        "n_failed": sum(r["status"] == "failed" for r in recs.values()),
        "cells": cells, "j1a_reference": j1a, "j3_seeding_strings": j3_strings,
        "leading_agreement": agree,
        "checks": {"likelihood_fixed_noise": bool(lik_ok), "effective_noise_as_J1a": bool(noise_ok),
                   "seeding_string_equals_J3": bool(seed_ok), "stored_values_finite": bool(finite_ok),
                   "recording_agrees_with_J3_class": bool(rec_pass)},
        "wall_time_s_by_problem": {
            p: float(np.median([r["wall_time_s"] for (pp, _v), r in recs.items() if pp == p]))
            for p in sorted({p for p, _v in recs})},
        "decision": {
            "recording": "kept" if rec_pass else "dropped",
            "rule": "kept if the recording class agrees with a J3-class run on at least as many "
                    "leading evaluations as the two J3-class runs agree with each other",
            "decided_at": time.strftime("%Y-%m-%d %H:%M:%S")},
        "ready_for_production": bool(complete and lik_ok and noise_ok and seed_ok and finite_ok),
        "versions": r15._versions(),
    }
    with open(PILOT_SUMMARY, "w") as f:
        json.dump(summary, f, indent=1)
    print(f"  pilot: files {len(recs)}/{len(PILOT_TASKS)}, runner errors {len(errors)}, "
          f"failed {summary['n_failed']}", flush=True)
    for k, v in summary["checks"].items():
        print(f"  check {k}: {'PASS' if v else 'FAIL'}", flush=True)
    print(f"  leading agreement on Branin: {agree.get('Branin')}", flush=True)
    print(f"  median wall time per cell: {summary['wall_time_s_by_problem']}", flush=True)
    print(f"  recording decision: {summary['decision']['recording']}; ready for production: "
          f"{summary['ready_for_production']}", flush=True)


# ----------------------------------------------------------------------------
# Gates
# ----------------------------------------------------------------------------
def _load() -> dict:
    recs = {}
    for path in sorted((MATRIX_DIR / JOB).glob("*__s[0-9][0-9].json")):
        with open(path) as f:
            r = json.load(f)
        recs[(r["problem"], r["arm"], int(r["seed"]))] = r
    return recs


def cmd_gates() -> dict:
    """Gates of round 3 for an S1 job, plus the seeding string. Counts only."""
    import exp_09_prereg_analysis as e9

    recording = _recording_decision()
    recs = _load()
    optvals = e9._problem_optimal_values()
    expected = [(p, ARM, s) for p in TEN for s in range(N_SEEDS)]
    missing = [t for t in expected if t not in recs]
    extra = [t for t in recs if t not in set(expected)]
    complete = {k: r for k, r in recs.items() if r["status"] == "complete"}
    failed = {k: r for k, r in recs.items() if r["status"] == "failed"}
    short = [k for k, r in complete.items() if len(r["y"]) != T_FULL or len(r["x"]) != T_FULL]
    bad_failed = [k for k, r in failed.items()
                  if len(r["y"]) >= T_FULL or len(r["failures"]) < 2
                  or r["failures"][-1]["n_obs"] != len(r["y"])
                  or r["failures"][-1]["attempt"] != 2]
    ga = {"n_files": len(recs), "expected": JOB_TOTAL, "n_missing": len(missing),
          "n_unexpected": len(extra), "n_complete": len(complete), "n_failed": len(failed),
          "n_complete_wrong_length": len(short), "n_failed_not_under_rule": len(bad_failed),
          "passed": (len(recs) == JOB_TOTAL and not missing and not extra and not short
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
    for p in TEN:
        stem, _dim = PROBLEMS[p]
        for s in range(N_SEEDS):
            ref = np.load(r15.TRAINING_DATA / f"{stem}_{s + 1}.npz")["arr_0"].astype(np.float64)
            m = ref.shape[0]
            with open(r15.JUNE_MATRIX / f"{p}__EI__s{s:02d}.json") as f:
                june = np.asarray(json.load(f)["x"], dtype=np.float64)[:m]
            r = recs.get((p, ARM, s))
            if r is None:
                mismatches.append((p, s, "missing run"))
                continue
            n_checked += 1
            x0 = np.asarray(r["x"], dtype=np.float64)[:m]
            if int(r["n_init"]) != m or int(r["death_design_run"]) != s + 1:
                mismatches.append((p, s, "n_init or design run differs"))
            if x0.shape != ref.shape or not np.array_equal(x0, ref):
                mismatches.append((p, s, "differs from De Ath npz"))
            if x0.shape != june.shape or not np.array_equal(x0, june):
                mismatches.append((p, s, "differs from the gradient-based EI cell"))
    gc = {"n_cells_checked": n_checked, "n_mismatches": len(mismatches),
          "mismatches": [list(map(str, mm)) for mm in mismatches[:20]],
          "passed": not mismatches and n_checked == JOB_TOTAL}

    want_lik = "FixedNoiseGaussianLikelihood"
    want_class = "EIDefaultSeedingRecorded" if recording else "EIDefaultSeeding"
    wrong_v = [k for k, r in recs.items() if r.get("versions") != RECORDED_VERSIONS]
    wrong_meta = [k for k, r in recs.items()
                  if r.get("posthoc_protocol") != PROTOCOL or r.get("surrogate") != SURROGATE
                  or r.get("job") != JOB or r.get("pilot_stage") is not None
                  or r.get("noise_floor") != "lowered" or r.get("strategy_class") != want_class]
    wrong_probe = [k for k, r in recs.items() if r.get("probe")]
    missing_snap, wrong_lik, wrong_noise, snap_err = [], [], [], 0
    for k, r in complete.items():
        for t in SNAPSHOT_AT:
            h = r["hyper"].get(str(t))
            if h is None:
                missing_snap.append(k)
            elif "error" in h:
                snap_err += 1
            else:
                if h.get("likelihood") != want_lik:
                    wrong_lik.append(k)
                if (abs(h["noise_raw_units"] - RAW_NOISE) > NOISE_RTOL * RAW_NOISE
                        or h.get("floor") != "lowered"):
                    wrong_noise.append(k)
    wrong_fb = []
    for k, r in recs.items():
        fb = r.get("fallback") or {}
        if bool(fb.get("recorded")) != recording:
            wrong_fb.append(k)
        elif recording and (not all(r["n_init"] <= int(v) <= T_FULL - 1 for v in fb["n_obs"])
                            or fb["n_calls"] < r["n_evaluated"] - r["n_init"]):
            wrong_fb.append(k)
    gd = {"recorded_versions": RECORDED_VERSIONS, "n_version_mismatch": len(wrong_v),
          "n_metadata_mismatch": len(wrong_meta), "n_with_probe_record": len(wrong_probe),
          "n_missing_hyperparameter_snapshots": len(missing_snap),
          "n_wrong_likelihood_class": len(wrong_lik), "expected_likelihood": want_lik,
          "n_raw_noise_not_1e-6_or_floor_not_lowered": len(wrong_noise),
          "n_snapshot_fit_errors_at_250": snap_err, "noise_floor": "lowered",
          "fallback_recording": "kept" if recording else "dropped",
          "strategy_class": want_class, "n_fallback_record_mismatch": len(wrong_fb),
          "passed": not (wrong_v or wrong_meta or wrong_probe or missing_snap or wrong_lik
                         or wrong_noise or wrong_fb)}

    j3_strings = _j3_seeding_strings()
    wrong_seed = [k for k, r in recs.items() if list(j3_strings) != [r.get("seeding")]]
    gs = {"seeding_string": SEEDING, "j3_seeding_strings": j3_strings,
          "n_j3_cells": int(sum(j3_strings.values())), "n_cells_with_other_string": len(wrong_seed),
          "passed": bool(not wrong_seed and list(j3_strings) == [SEEDING]
                         and sum(j3_strings.values()) == 300)}

    ge = {"n_negative_clips": n_neg, "note": "reported; not a pass criterion"}
    by_cell = {}
    for (p, _a, _s) in failed:
        by_cell[p] = by_cell.get(p, 0) + 1
    jit = [r["jitter"]["max"] for r in recs.values()]
    gf = {"n_failed_cells": len(failed), "failed_by_problem": by_cell,
          "n_cells_with_one_retry": sum(1 for r in complete.values() if r["failures"]),
          "n_cells_with_jitter": int(sum(v > 0 for v in jit)),
          "largest_jitter": float(max(jit, default=0.0)),
          "n_cells_with_jitter_in_proposal": int(sum(r["jitter"].get("n_in_proposal", 0) > 0
                                                      for r in recs.values())),
          "largest_jitter_in_proposal": float(max(
              [r["jitter"].get("max_in_proposal", 0.0) for r in recs.values()], default=0.0)),
          "n_cells_with_a_recorded_fallback": (int(sum(bool(r["fallback"].get("n_obs"))
                                                       for r in recs.values()))
                                               if recording else None),
          "note": "reported; failed cells are stored under the failure rule and counted"}

    gates = {"job": JOB, "surrogate": SURROGATE, "arms": [ARM], "protocol": PROTOCOL,
             "a_file_count": ga, "b_finite": gb, "c_paired_designs_all_cells": gc,
             "d_versions_and_records": gd, "s_seeding_string": gs, "e_negative_clips": ge,
             "f_failures_and_jitter": gf, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    names = ("a_file_count", "b_finite", "c_paired_designs_all_cells", "d_versions_and_records",
             "s_seeding_string")
    gates["passed"] = all(gates[n]["passed"] for n in names)
    for name in names:
        print(f"  gate {name}: {'PASS' if gates[name]['passed'] else 'FAIL'}")
    print(f"  failed cells: {len(failed)}; cells with jitter: {gf['n_cells_with_jitter']}; "
          f"negative clips: {n_neg} (reported)")
    return gates


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--gates", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--gates-out", type=str, default=None)
    args = ap.parse_args()

    _assert_contract()
    if args.pilot:
        cmd_pilot(args.workers)
    elif args.run:
        cmd_run(args.workers)
    elif args.gates:
        gates = cmd_gates()
        if args.gates_out:
            with open(args.gates_out, "w") as f:
                json.dump(gates, f, indent=1)
        sys.exit(0 if gates["passed"] else 1)
    else:
        ap.error("choose --pilot, --run or --gates")


if __name__ == "__main__":
    main()
