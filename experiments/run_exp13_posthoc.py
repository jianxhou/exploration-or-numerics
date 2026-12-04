"""exp_13 round-2 post-hoc matrix runner (docs/posthoc_protocol_r2.md, Part 1 committed
cd3b9f7 before data).

Adds the three arms declared in the protocol -- UCBschedNSGA2 (UCB with De Ath's
Theorem-2 beta schedule, NSGA-II regime, 330 cells), epsRSNSGA2 (eps-RS, NSGA-II
regime, 330 cells) and UCBsched (UCB with the same schedule, gradient-based regime,
330 cells) -- on the same 11 problems x 30 seeds x T=250 as exp_11 and exp_12, written
to results/exp_13_matrix/. 990 cells total. NO mechanism probe (protocol scope control).

Pairing contract (identical to exp_11/exp_12): De Ath initial-design injection with
seed s -> design run s+1 (Ackley8 Sobol fallback); stems/dims asserted against the
frozen exp_09 registries. Batch machinery is that of exp_12 (atomic writes,
skip-existing resume, fresh pool per chunk of 40, stall watchdog).

Gates (protocol, per arm): (a) file count and trajectory length; (b) finite final
regret; (c) paired designs byte-identical for EVERY (problem, seed) to the mapped
De Ath design, the gradient-based EI cell and the NSGA-II EI cell; (d) recorded
versions; (e) negative-regret clip count (reported, not a pass criterion). The gate
code prints counts only.

Usage:
  python experiments/run_exp13_posthoc.py --pilot --arms UCBschedNSGA2       # 2 pilot cells
  python experiments/run_exp13_posthoc.py --smoke 6 --arms UCBschedNSGA2     # first 6 cells
  python experiments/run_exp13_posthoc.py --run --workers 2 --arms UCBschedNSGA2
  python experiments/run_exp13_posthoc.py --gates --arms UCBschedNSGA2 [--gates-out F]
  python experiments/run_exp13_posthoc.py --summarize                        # all arms
"""
import argparse
import hashlib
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
MATRIX_DIR = PROJECT_ROOT / "results" / "exp_13_matrix"
PILOT_DIR = PROJECT_ROOT / "results" / "exp_13_pilot"
SUMMARY_PATH = PROJECT_ROOT / "results" / "exp_13_posthoc_summary.json"
TRAINING_DATA = Path(os.path.expanduser("~/projects/egreedy/training_data"))

T_FULL = 250
N_SEEDS = 30

ARMS = ["UCBschedNSGA2", "epsRSNSGA2", "UCBsched"]
ARM_ACQ = {"UCBschedNSGA2": "UCB-theorem2", "epsRSNSGA2": "eps-RS", "UCBsched": "UCB-theorem2"}
ARM_OPTIMIZER = {"UCBschedNSGA2": "nsga", "epsRSNSGA2": "nsga", "UCBsched": "grad"}
PROTOCOL = "docs/posthoc_protocol_r2.md@cd3b9f7"
RECORDED_VERSIONS = {"python": "3.11.15", "torch": "2.12.0", "botorch": "0.17.2",
                     "gpytorch": "1.15.2", "numpy": "2.4.6", "pymoo": "0.6.1.6"}

# Same 11 problems as exp_11/exp_12 (asserted against the frozen registries below).
PROBLEMS = {
    "WangFreitas": ("WangFreitas", 1),
    "BraninForrester": ("BraninForrester", 2),
    "Branin": ("Branin", 2),
    "Cosines": ("Cosines", 2),
    "GoldsteinPriceLog": ("logGoldsteinPrice", 2),
    "SixHumpCamelLog": ("logSixHumpCamel", 2),
    "Hartmann6Log": ("logHartmann6", 6),
    "Ackley8": (None, 8),
    "GSobolLog": ("logGSobol", 10),
    "RosenbrockLog": ("logRosenbrock", 10),
    "StyblinskiTangLog": ("logStyblinskiTang", 10),
}
PROBLEM_ORDER = list(PROBLEMS)
GRAD_MATRIX = {p: ("exp_10_matrix" if p == "Ackley8" else "exp_08_matrix") for p in PROBLEMS}
PILOT_CELLS = [("Branin", 900), ("GSobolLog", 901)]  # d = 2 and d = 10; seeds >= 900


def _assert_contract() -> None:
    sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
    import exp_09_prereg_analysis as e9

    for p, (stem, dim) in PROBLEMS.items():
        ref = e9.EXT_PROBLEMS[p] if p == "Ackley8" else e9.TIER2_PROBLEMS[p]
        assert (ref[0], ref[1]) == (stem, dim), f"{p} stem/dim drift vs frozen registry"
    assert T_FULL == e9.T_FULL and N_SEEDS == e9.N_SEEDS
    assert len(ARMS) * len(PROBLEMS) * N_SEEDS == 990
    assert len(e9.TIER2_PROBLEMS) == 10 and e9.N_FILES_EXPECTED == 2400, "FROZEN CORE MUTATED"
    assert len(e9.EXT_PROBLEMS) == 3 and e9.EXT_N_FILES == 720, "FROZEN EXTENSION MUTATED"


def _out_path(problem: str, arm: str, seed: int, pilot: bool = False) -> Path:
    base = PILOT_DIR if pilot else MATRIX_DIR
    return base / f"{problem}__{arm}__s{seed:02d}.json"


def _versions() -> dict:
    import botorch
    import gpytorch
    import pymoo
    import torch

    return {"python": platform.python_version(), "torch": torch.__version__,
            "botorch": botorch.__version__, "gpytorch": gpytorch.__version__,
            "numpy": np.__version__, "pymoo": pymoo.__version__}


def _init_worker(n_threads: int) -> None:
    import torch

    warnings.filterwarnings("ignore")
    torch.set_num_threads(n_threads)


def _make_problem(name: str):
    from al_benchmark.problems import death as D
    from al_benchmark.problems.synthetic import Ackley, Branin

    classes = {
        "WangFreitas": D.WangFreitas, "BraninForrester": D.BraninForrester,
        "Branin": Branin, "Cosines": D.Cosines, "GoldsteinPriceLog": D.GoldsteinPriceLog,
        "SixHumpCamelLog": D.SixHumpCamelLog, "Hartmann6Log": D.Hartmann6Log,
        "Ackley8": lambda: Ackley(dim=8),
        "GSobolLog": D.GSobolLog, "RosenbrockLog": D.RosenbrockLog,
        "StyblinskiTangLog": D.StyblinskiTangLog,
    }
    return classes[name]()


def _make_strategy(arm: str, problem_name: str, seed: int):
    from al_benchmark.strategies.posthoc_exp13 import EpsRSNSGA2, UCBSched, UCBSchedNSGA2

    assert problem_name is not None, "problem_name MUST be set (cross-problem decorrelation)"
    if arm == "UCBsched":
        # Gradient-based regime: frozen settings (ten restarts, 64 raw samples); the
        # run seed reaches the optimiser through run_bo's torch.manual_seed(seed).
        return UCBSched(num_restarts=10, raw_samples=64)
    factories = {
        "UCBschedNSGA2": lambda: UCBSchedNSGA2(seed=seed, problem=problem_name),
        "epsRSNSGA2": lambda: EpsRSNSGA2(eps=0.1, seed=seed, problem=problem_name),
    }
    inner = factories[arm]()
    assert getattr(inner, "_problem", None) == problem_name, f"problem= not threaded into {arm}"
    assert getattr(inner, "_run_seed", None) == seed, f"seed= not threaded into {arm}"
    return inner


def run_one(task: tuple[str, str, int], pilot: bool = False) -> dict:
    problem_name, arm, seed = task
    try:
        from al_benchmark.core.bo_loop import run_bo
        from al_benchmark.problems.death import load_death_initial_design

        problem = _make_problem(problem_name)
        strategy = _make_strategy(arm, problem_name, seed)  # NO probe (protocol scope control)
        stem, dim = PROBLEMS[problem_name]
        t0 = time.perf_counter()
        if stem is not None:
            # Production: seed s -> design run s + 1. Pilot: seed 900 + k -> design run k + 1.
            design_run = (seed - 900 + 1) if pilot else (seed + 1)
            design = load_death_initial_design(stem, design_run)
            m = int(design.shape[0])
            design_src = f"deAth:{stem}_{design_run}"
            result = run_bo(problem=problem, strategy=strategy, seed=seed,
                            n_iter=T_FULL - m, initial_design=design)
        else:
            m = 2 * dim
            design_src = "sobol-fallback"
            design_run = None
            result = run_bo(problem=problem, strategy=strategy, seed=seed,
                            n_iter=T_FULL - m, initial_design=None)
        wall = time.perf_counter() - t0

        y = result.train_y.squeeze(-1).tolist()
        assert len(y) == T_FULL, f"y length {len(y)} != {T_FULL}"
        record = {
            "arm": arm, "acq": ARM_ACQ[arm], "optimizer": ARM_OPTIMIZER[arm],
            "problem": problem_name, "seed": seed,
            "design_src": design_src, "death_design_run": design_run,
            "n_init": int(m), "n_iter": int(T_FULL - m),
            "x": result.train_x.tolist(), "y": y,
            "best_so_far": np.maximum.accumulate(np.asarray(y)).tolist(),
            "wall_time_s": round(wall, 3), "versions": _versions(),
            "posthoc_protocol": PROTOCOL,
        }
        if ARM_ACQ[arm] == "UCB-theorem2":
            record["beta_schedule"] = {"rule": "theorem2", "delta": 0.01, "a": 1, "b": 1,
                                       "beta_first": strategy.beta_first,
                                       "beta_last": strategy.beta_last}
        if arm == "epsRSNSGA2":
            record["eps"] = 0.1
            record["n_explore"] = int(strategy.n_explore)
        out_dir = PILOT_DIR if pilot else MATRIX_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        final = _out_path(problem_name, arm, seed, pilot)
        with tempfile.NamedTemporaryFile("w", dir=out_dir, suffix=".tmp", delete=False) as f:
            json.dump(record, f)
            tmp = f.name
        os.replace(tmp, final)
        return {"ok": True, "task": task, "wall_s": wall}
    except Exception:
        return {"ok": False, "task": task, "error": traceback.format_exc()}


def _run_pilot(task: tuple[str, str, int]) -> dict:
    return run_one(task, pilot=True)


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


def _order(pending: list) -> list:
    prank = {p: i for i, p in enumerate(PROBLEM_ORDER)}
    arank = {a: i for i, a in enumerate(ARMS)}
    return sorted(pending, key=lambda t: (prank[t[0]], t[2], arank[t[1]]))


def _tasks(arms: list[str]) -> list:
    return [(p, a, s) for p in PROBLEMS for a in arms for s in range(N_SEEDS)]


def cmd_run(n_workers: int, arms: list[str]) -> None:
    tasks = _tasks(arms)
    total = len(tasks)
    n_threads = max(1, (os.cpu_count() or 8) // n_workers)
    t_start = time.perf_counter()
    rounds = 0
    while True:
        pending = [t for t in tasks if not _out_path(*t).exists()]
        if not pending:
            break
        pending = _order(pending)
        rounds += 1
        if rounds > MAX_ROUNDS:
            print(f"Giving up after {MAX_ROUNDS} rounds; {len(pending)} cells missing:", flush=True)
            for t in pending[:30]:
                print(f"  {t}")
            sys.exit(1)
        done0 = total - len(pending)
        print(f"exp_13 matrix {arms} round {rounds}: {total} cells total, "
              f"{done0} complete, {len(pending)} to run, {n_workers} workers "
              f"(x{n_threads} threads).", flush=True)
        done = 0
        failures = []
        interrupted = None
        t_round = time.perf_counter()
        last_print = t_round
        for start in range(0, len(pending), CHUNK_SIZE):
            chunk = pending[start:start + CHUNK_SIZE]
            pool = ProcessPoolExecutor(
                max_workers=n_workers, initializer=_init_worker, initargs=(n_threads,)
            )
            try:
                not_done = {pool.submit(run_one, t) for t in chunk}
                while not_done:
                    finished, not_done = wait(
                        not_done, timeout=STALL_TIMEOUT_S, return_when=FIRST_COMPLETED
                    )
                    if not finished:
                        interrupted = f"stall watchdog: no completion in {STALL_TIMEOUT_S}s"
                        break
                    for fut in finished:
                        res = fut.result()
                        done += 1
                        if not res["ok"]:
                            failures.append(res)
                            print(f"[FAIL] {res['task']}: "
                                  f"{res['error'].splitlines()[-1]}", flush=True)
                    now = time.perf_counter()
                    if done % 25 < len(finished) or (now - last_print) > 120:
                        rate = done / (now - t_round)
                        eta_s = (len(pending) - done) / rate if rate > 0 else float("inf")
                        print(f"  {done0 + done}/{total} done "
                              f"({100 * (done0 + done) / total:.1f}%) | "
                              f"elapsed {(now - t_start) / 60:.1f} min | "
                              f"{rate:.2f} runs/s | ETA {eta_s / 60:.0f} min", flush=True)
                        last_print = now
            except BrokenProcessPool:
                interrupted = "pool broke"
            if interrupted:
                print(f"  [{interrupted}; killing pool, recomputing pending]", flush=True)
                _kill_pool(pool)
                break
            pool.shutdown(wait=True)
        if interrupted or failures:
            if failures:
                print(f"  round {rounds}: {len(failures)} failures (retried next round).",
                      flush=True)
            if interrupted and interrupted.startswith("stall"):
                # Leave the resume to the caller (queue driver waits, then reruns).
                sys.exit(3)
            continue
        break

    wall = time.perf_counter() - t_start
    n_files = sum(1 for t in tasks if _out_path(*t).exists())
    print(f"\nBATCH COMPLETE: {n_files}/{total} cells in {wall / 3600:.2f} h "
          f"over {rounds} round(s).", flush=True)
    if n_files != total:
        sys.exit(1)


def cmd_smoke(n: int, arms: list[str], n_workers: int = 2) -> None:
    tasks = _order(_tasks(arms))[:n]
    n_threads = max(1, (os.cpu_count() or 8) // n_workers)
    MATRIX_DIR.mkdir(parents=True, exist_ok=True)
    print(f"exp_13 SMOKE: {len(tasks)} ordered cells -> {MATRIX_DIR}", flush=True)
    ok = True
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker,
                             initargs=(n_threads,)) as ex:
        futs = {ex.submit(run_one, t): t for t in tasks}
        for fut in futs:
            res = fut.result()
            t = res["task"]
            if not res["ok"]:
                ok = False
                print(f"  [FAIL] {t}: {res['error'].splitlines()[-1]}", flush=True)
                continue
            with open(_out_path(*t)) as f:
                rec = json.load(f)
            valid = (len(rec["y"]) == T_FULL and rec["problem"] == t[0]
                     and rec["arm"] == t[1] and int(rec["seed"]) == t[2]
                     and rec["acq"] == ARM_ACQ[t[1]]
                     and rec["optimizer"] == ARM_OPTIMIZER[t[1]]
                     and rec["posthoc_protocol"] == PROTOCOL)
            ok &= valid
            print(f"  [ok] {t[0]:18s} {t[1]:16s} s{t[2]} | wall {res['wall_s']:.1f}s | "
                  f"{rec['design_src']} | valid={valid}", flush=True)
    print(f"SMOKE {'PASS' if ok else 'FAIL'}", flush=True)
    if not ok:
        sys.exit(1)


def cmd_pilot(arms: list[str], n_workers: int = 2) -> None:
    """Two pilot cells per arm (d = 2, d = 10), seeds >= 900, written to PILOT_DIR.
    Reports finiteness and wall time only. Pilot cells are never analysed."""
    tasks = [(p, a, s) for a in arms for (p, s) in PILOT_CELLS]
    n_threads = max(1, (os.cpu_count() or 8) // n_workers)
    ok = True
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker,
                             initargs=(n_threads,)) as ex:
        for res in ex.map(_run_pilot, tasks):
            t = res["task"]
            if not res["ok"]:
                ok = False
                print(f"  [FAIL] {t}: {res['error'].splitlines()[-1]}", flush=True)
                continue
            with open(_out_path(*t, pilot=True)) as f:
                rec = json.load(f)
            finite = bool(np.isfinite(np.asarray(rec["y"], dtype=np.float64)).all()
                          and np.isfinite(np.asarray(rec["x"], dtype=np.float64)).all())
            ok &= finite and len(rec["y"]) == T_FULL
            print(f"  [pilot] {t[0]:12s} {t[1]:14s} s{t[2]} | wall {res['wall_s']:.1f}s | "
                  f"n={len(rec['y'])} | finite={finite}", flush=True)
    print(f"PILOT {'PASS' if ok else 'FAIL'}", flush=True)
    if not ok:
        sys.exit(1)


def _load(arms: list[str]) -> dict:
    recs = {}
    for path in sorted(MATRIX_DIR.glob("*.json")):
        with open(path) as f:
            r = json.load(f)
        if r["arm"] in arms:
            recs[(r["problem"], r["arm"], int(r["seed"]))] = r
    return recs


def cmd_gates(arms: list[str], recs: dict | None = None) -> dict:
    """Protocol gates (a)-(e) for the given arms. Prints counts only."""
    sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
    import exp_09_prereg_analysis as e9

    if recs is None:
        recs = _load(arms)
    merged = {**e9._problem_optimal_values(), **e9._ext_optimal_values()}

    n_expected = len(arms) * len(PROBLEMS) * N_SEEDS
    missing = [t for t in _tasks(arms) if t not in recs]
    short = [k for k, r in recs.items() if len(r["y"]) != T_FULL or len(r["x"]) != T_FULL]
    ga = {"n_files": len(recs), "expected": n_expected, "n_missing": len(missing),
          "n_wrong_length": len(short),
          "passed": len(recs) == n_expected and not missing and not short}

    bad, n_neg = [], 0
    for key, r in recs.items():
        y = np.asarray(r["y"], dtype=np.float64)
        tracks = e9._tracks_from_y(y, merged[r["problem"]], None)
        if not (np.isfinite(tracks["precise_final"]) and np.isfinite(y).all()):
            bad.append(key)
        n_neg += int(float(np.nanmax(y)) > float(merged[r["problem"]]))  # raw regret < 0 => clip
    gb = {"n_nonfinite_final": len(bad), "bad_runs": [list(k) for k in bad[:20]],
          "passed": not bad}

    mismatches = []
    n_checked = 0
    for p in PROBLEMS:
        stem, dim = PROBLEMS[p]
        for s in range(N_SEEDS):
            if stem is not None:
                ref = np.load(TRAINING_DATA / f"{stem}_{s + 1}.npz")["arr_0"].astype(np.float64)
                m = ref.shape[0]
            else:
                ref, m = None, 2 * dim
            pairs = {
                "gradient-based EI cell":
                    PROJECT_ROOT / "results" / GRAD_MATRIX[p] / f"{p}__EI__s{s:02d}.json",
                "NSGA-II EI cell":
                    PROJECT_ROOT / "results" / "exp_11_matrix" / f"{p}__EINSGA2__s{s:02d}.json",
            }
            prefs = {}
            for label, path in pairs.items():
                if not path.exists():
                    mismatches.append((p, s, "-", f"paired {label} missing"))
                    continue
                with open(path) as f:
                    prefs[label] = np.asarray(json.load(f)["x"], dtype=np.float64)[:m]
            for a in arms:
                r = recs.get((p, a, s))
                if r is None:
                    mismatches.append((p, s, a, "missing run"))
                    continue
                n_checked += 1
                x0 = np.asarray(r["x"], dtype=np.float64)[:m]
                if int(r["n_init"]) != m:
                    mismatches.append((p, s, a, "n_init differs"))
                if ref is not None and not np.array_equal(x0, ref):
                    mismatches.append((p, s, a, "differs from De Ath npz"))
                for label, px in prefs.items():
                    if not np.array_equal(x0, px):
                        mismatches.append((p, s, a, f"differs from {label}"))
    gc = {"n_cells_checked": n_checked, "n_mismatches": len(mismatches),
          "mismatches": [list(map(str, mm)) for mm in mismatches[:20]],
          "passed": not mismatches and n_checked == n_expected}

    wrong_v = [k for k, r in recs.items() if r.get("versions") != RECORDED_VERSIONS]
    wrong_p = [k for k, r in recs.items()
               if r.get("posthoc_protocol") != PROTOCOL or "probe" in r]
    gd = {"recorded_versions": RECORDED_VERSIONS, "n_version_mismatch": len(wrong_v),
          "n_protocol_or_probe_mismatch": len(wrong_p),
          "passed": not wrong_v and not wrong_p}

    ge = {"n_negative_clips": n_neg, "note": "reported; not a pass criterion"}

    gates = {"arms": arms, "a_file_count": ga, "b_finite_finals": gb,
             "c_paired_designs_all_cells": gc, "d_versions": gd, "e_negative_clips": ge}
    gates["all_passed"] = all(g["passed"] for g in (ga, gb, gc, gd))
    gates["passed"] = gates["all_passed"]
    for name in ("a_file_count", "b_finite_finals", "c_paired_designs_all_cells", "d_versions"):
        print(f"  gate {name}: {'PASS' if gates[name]['passed'] else 'FAIL'}")
    print(f"  gate e_negative_clips: {n_neg} (reported)")
    return gates


def cmd_summarize() -> None:
    recs = _load(ARMS)
    print(f"Loaded {len(recs)} run files from {MATRIX_DIR}")
    gates = cmd_gates(ARMS, recs)
    if not gates["all_passed"]:
        sys.exit("Gates FAILED; summary not written.")
    listing = sorted(f"{f.name} {f.stat().st_size}" for f in MATRIX_DIR.glob("*.json"))
    manifest = {"n_files": len(listing),
                "sha256_of_listing": hashlib.sha256("\n".join(listing).encode()).hexdigest()}
    walls = {a: [r["wall_time_s"] for (p, aa, s), r in recs.items() if aa == a] for a in ARMS}
    summary = {
        "config": {"arms": ARMS, "arm_acq": ARM_ACQ, "arm_optimizer": ARM_OPTIMIZER,
                   "problems": list(PROBLEMS), "n_seeds": N_SEEDS, "T_total": T_FULL,
                   "posthoc_protocol": PROTOCOL, "versions": _versions()},
        "gates": gates, "manifest": manifest,
        "wall_time_s": {a: {"mean": float(np.mean(w)), "median": float(np.median(w)),
                            "total_h": float(np.sum(w) / 3600)} for a, w in walls.items()},
    }
    with open(SUMMARY_PATH, "w") as f:
        json.dump(summary, f, indent=1)
    print(f"Summary written to {SUMMARY_PATH} "
          f"(manifest sha256 {manifest['sha256_of_listing'][:16]}...)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--smoke", type=int, metavar="N")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--gates", action="store_true")
    parser.add_argument("--gates-out", type=str, default=None,
                        help="write the gate report (counts only) to this JSON file")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()

    _assert_contract()
    if args.pilot:
        cmd_pilot(args.arms, args.workers)
    elif args.smoke is not None:
        cmd_smoke(args.smoke, args.arms, args.workers)
    elif args.gates:
        gates = cmd_gates(args.arms)
        if args.gates_out:
            with open(args.gates_out, "w") as f:
                json.dump(gates, f, indent=1)
        sys.exit(0 if gates["all_passed"] else 1)
    elif args.summarize:
        cmd_summarize()
    elif args.run:
        cmd_run(args.workers, args.arms)
    else:
        parser.error("specify one of --run / --smoke N / --pilot / --gates / --summarize")


if __name__ == "__main__":
    main()
