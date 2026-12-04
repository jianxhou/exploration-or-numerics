"""exp_14 exploratory HILO simulation runner (docs/hilo_exploratory_protocol.md, committed
ea9b47e before any exp_14 cell existed).

Four untransformed problems (Branin d=2, SixHumpCamel d=2, Ackley d=4, Hartmann6 d=6) x two
noise levels (Gaussian, standard deviation 5% and 20% of the objective's range) x seven
gradient-based arms x 30 seeds, T = 40 evaluations including a seeded Sobol initial design
of 2d points. 1680 cells, written to results/exp_14_matrix/. For a given problem and seed
all arms and both noise levels share the initial design and one sequence of standard
normal draws indexed by evaluation number (common random numbers).

Batch machinery is that of exp_12/exp_13 (atomic writes, skip-existing resume, fresh pool
per chunk of 40, stall watchdog). The gate code prints counts only.

Usage:
  python experiments/run_exp14_hilo.py --pilot                 # pilot cells, seeds >= 900
  python experiments/run_exp14_hilo.py --run --workers 2
  python experiments/run_exp14_hilo.py --gates [--gates-out F]
  python experiments/run_exp14_hilo.py --summarize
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
MATRIX_DIR = PROJECT_ROOT / "results" / "exp_14_matrix"
PILOT_DIR = PROJECT_ROOT / "results" / "exp_14_pilot"
SUMMARY_PATH = PROJECT_ROOT / "results" / "exp_14_hilo_summary.json"

T_TOTAL = 40
N_SEEDS = 30
NOISE_FRACS = [0.05, 0.20]
ARMS = ["EI", "LogEI", "LogNEI", "UCB", "Exploit", "eps-RS", "eps-PF"]
PROBLEMS = {"Branin": 2, "SixHumpCamel": 2, "Ackley4": 4, "Hartmann6": 6}
PROTOCOL = "docs/hilo_exploratory_protocol.md@ea9b47e"
RECORDED_VERSIONS = {"python": "3.11.15", "torch": "2.12.0", "botorch": "0.17.2",
                     "gpytorch": "1.15.2", "numpy": "2.4.6", "pymoo": "0.6.1.6"}
N_EXPECTED = len(PROBLEMS) * len(NOISE_FRACS) * len(ARMS) * N_SEEDS
assert N_EXPECTED == 1680


def _out_path(problem: str, arm: str, noise_frac: float, seed: int, pilot: bool = False) -> Path:
    base = PILOT_DIR if pilot else MATRIX_DIR
    return base / f"{problem}__{arm}__n{round(100 * noise_frac):02d}__s{seed:02d}.json"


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
    from al_benchmark.problems.synthetic import Ackley, Branin, Hartmann6, SixHumpCamel

    return {"Branin": Branin, "SixHumpCamel": SixHumpCamel,
            "Ackley4": lambda: Ackley(dim=4), "Hartmann6": Hartmann6}[name]()


def _make_strategy(arm: str):
    from al_benchmark.strategies import EI, UCB, EpsPF, EpsRS, Exploit, LogEI
    from al_benchmark.strategies.hilo_exp14 import LogNEI

    return {"EI": lambda: EI(), "LogEI": lambda: LogEI(), "LogNEI": lambda: LogNEI(),
            "UCB": lambda: UCB(beta=2.0), "Exploit": lambda: Exploit(),
            "eps-RS": lambda: EpsRS(eps=0.1), "eps-PF": lambda: EpsPF(eps=0.1)}[arm]()


def noise_draws(problem_name: str, seed: int):
    """Standard normal draws for the 40 evaluations of (problem, seed): one sequence shared
    by every arm and both noise levels."""
    import torch

    from al_benchmark.strategies.nsga2 import _stable_seed  # frozen helper, read-only

    gen = torch.Generator()
    gen.manual_seed(_stable_seed(problem_name, "observation-noise", "hilo", seed))
    return torch.randn(T_TOTAL, generator=gen, dtype=torch.double)


def run_one(task: tuple[str, str, float, int], pilot: bool = False) -> dict:
    problem_name, arm, noise_frac, seed = task
    try:
        from al_benchmark.core.noisy_loop import objective_range, run_bo_noisy

        problem = _make_problem(problem_name)
        assert problem.dim == PROBLEMS[problem_name]
        strategy = _make_strategy(arm)
        f_range = objective_range(problem)
        noise_sd = noise_frac * f_range
        t0 = time.perf_counter()
        res = run_bo_noisy(problem=problem, strategy=strategy, seed=seed, n_total=T_TOTAL,
                           noise_sd=noise_sd, noise_z=noise_draws(problem_name, seed))
        wall = time.perf_counter() - t0
        assert res.train_x.shape[0] == T_TOTAL
        record = {
            "arm": arm, "optimizer": "grad", "problem": problem_name, "dim": problem.dim,
            "seed": seed, "noise_frac": noise_frac, "noise_sd": noise_sd, "f_range": f_range,
            "f_opt": float(problem.optimal_value), "n_init": res.n_init, "T": T_TOTAL,
            "x": res.train_x.tolist(), "f": res.f.tolist(), "y": res.y.tolist(),
            "rec_index": res.rec_index,
            "wall_time_s": round(wall, 3), "versions": _versions(),
            "protocol": PROTOCOL,
        }
        out_dir = PILOT_DIR if pilot else MATRIX_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        final = _out_path(problem_name, arm, noise_frac, seed, pilot)
        with tempfile.NamedTemporaryFile("w", dir=out_dir, suffix=".tmp", delete=False) as f:
            json.dump(record, f)
            tmp = f.name
        os.replace(tmp, final)
        return {"ok": True, "task": task, "wall_s": wall}
    except Exception:
        return {"ok": False, "task": task, "error": traceback.format_exc()}


def _run_pilot(task: tuple) -> dict:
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
    prank = {p: i for i, p in enumerate(PROBLEMS)}
    arank = {a: i for i, a in enumerate(ARMS)}
    return sorted(pending, key=lambda t: (prank[t[0]], t[3], t[2], arank[t[1]]))


def _tasks(arms: list[str]) -> list:
    return [(p, a, nf, s) for p in PROBLEMS for a in arms for nf in NOISE_FRACS
            for s in range(N_SEEDS)]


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
        print(f"exp_14 matrix {arms} round {rounds}: {total} cells total, "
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


def cmd_pilot(n_workers: int = 2) -> None:
    """Pilot cells (seed 900): every arm on Branin and Hartmann6 at the higher noise level.
    Reports finiteness and wall time only. Never analysed."""
    tasks = [(p, a, 0.20, 900) for p in ("Branin", "Hartmann6") for a in ARMS]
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
            arrs = [np.asarray(rec[k], dtype=np.float64) for k in ("x", "f", "y")]
            finite = bool(all(np.isfinite(a).all() for a in arrs))
            ok &= finite and len(rec["y"]) == T_TOTAL
            print(f"  [pilot] {t[0]:12s} {t[1]:8s} s{t[3]} | wall {res['wall_s']:.1f}s | "
                  f"n={len(rec['y'])} | finite={finite}", flush=True)
    print(f"PILOT {'PASS' if ok else 'FAIL'}", flush=True)
    if not ok:
        sys.exit(1)


def _load() -> dict:
    recs = {}
    for path in sorted(MATRIX_DIR.glob("*.json")):
        with open(path) as f:
            r = json.load(f)
        recs[(r["problem"], r["arm"], float(r["noise_frac"]), int(r["seed"]))] = r
    return recs


def cmd_gates(recs: dict | None = None) -> dict:
    """Protocol gates (a)-(d). Prints counts only."""
    if recs is None:
        recs = _load()
    missing = [t for t in _tasks(ARMS) if t not in recs]
    short = [k for k, r in recs.items()
             if len(r["y"]) != T_TOTAL or len(r["x"]) != T_TOTAL or len(r["f"]) != T_TOTAL
             or len(r["rec_index"]) != T_TOTAL - r["n_init"] + 1]
    ga = {"n_files": len(recs), "expected": N_EXPECTED, "n_missing": len(missing),
          "n_wrong_length": len(short),
          "passed": len(recs) == N_EXPECTED and not missing and not short}
    bad = [k for k, r in recs.items()
           if not all(np.isfinite(np.asarray(r[f], dtype=np.float64)).all()
                      for f in ("x", "f", "y"))]
    gb = {"n_nonfinite": len(bad), "passed": not bad}
    mism, n_groups = [], 0
    for p, d in PROBLEMS.items():
        m = 2 * d
        for s in range(N_SEEDS):
            n_groups += 1
            ref_x = ref_z = None
            for a in ARMS:
                for nf in NOISE_FRACS:
                    r = recs.get((p, a, nf, s))
                    if r is None:
                        mism.append((p, s, a, nf, "missing"))
                        continue
                    x0 = np.asarray(r["x"], dtype=np.float64)[:m]
                    z = (np.asarray(r["y"]) - np.asarray(r["f"])) / r["noise_sd"]
                    if ref_x is None:
                        ref_x, ref_z = x0, z
                        continue
                    if not np.array_equal(x0, ref_x):
                        mism.append((p, s, a, nf, "initial design differs"))
                    if not np.allclose(z, ref_z, rtol=0.0, atol=1e-9):
                        mism.append((p, s, a, nf, "noise sequence differs"))
    gc = {"n_problem_seed_groups": n_groups, "n_mismatches": len(mism),
          "mismatches": [list(map(str, mm)) for mm in mism[:20]], "passed": not mism}
    wrong_v = [k for k, r in recs.items()
               if r.get("versions") != RECORDED_VERSIONS or r.get("protocol") != PROTOCOL]
    gd = {"n_version_or_protocol_mismatch": len(wrong_v), "passed": not wrong_v}
    gates = {"a_file_count": ga, "b_finite": gb, "c_shared_designs_and_noise": gc,
             "d_versions": gd}
    gates["all_passed"] = all(g["passed"] for g in (ga, gb, gc, gd))
    gates["passed"] = gates["all_passed"]
    for name in ("a_file_count", "b_finite", "c_shared_designs_and_noise", "d_versions"):
        print(f"  gate {name}: {'PASS' if gates[name]['passed'] else 'FAIL'}")
    return gates


def cmd_summarize() -> None:
    recs = _load()
    gates = cmd_gates(recs)
    if not gates["all_passed"]:
        sys.exit("Gates FAILED; summary not written.")
    listing = sorted(f"{f.name} {f.stat().st_size}" for f in MATRIX_DIR.glob("*.json"))
    walls = {a: [r["wall_time_s"] for k, r in recs.items() if k[1] == a] for a in ARMS}
    summary = {
        "config": {"arms": ARMS, "problems": PROBLEMS, "noise_fracs": NOISE_FRACS,
                   "n_seeds": N_SEEDS, "T_total": T_TOTAL, "protocol": PROTOCOL,
                   "versions": _versions()},
        "gates": gates,
        "manifest": {"n_files": len(listing),
                     "sha256_of_listing": hashlib.sha256("\n".join(listing).encode()).hexdigest()},
        "wall_time_s": {a: {"mean": float(np.mean(w)), "median": float(np.median(w)),
                            "total_h": float(np.sum(w) / 3600)} for a, w in walls.items()},
    }
    with open(SUMMARY_PATH, "w") as f:
        json.dump(summary, f, indent=1)
    print(f"Summary written to {SUMMARY_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--gates", action="store_true")
    parser.add_argument("--gates-out", type=str, default=None)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.pilot:
        cmd_pilot(args.workers)
    elif args.gates:
        gates = cmd_gates()
        if args.gates_out:
            with open(args.gates_out, "w") as f:
                json.dump(gates, f, indent=1)
        sys.exit(0 if gates["all_passed"] else 1)
    elif args.summarize:
        cmd_summarize()
    elif args.run:
        cmd_run(args.workers, ARMS)
    else:
        parser.error("specify one of --run / --pilot / --gates / --summarize")


if __name__ == "__main__":
    main()
