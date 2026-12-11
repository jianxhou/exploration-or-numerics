"""
Experiment 05b: sidedness of the Wilcoxon test on the supplementary table of
De Ath et al. (2021).

Applies Analysis B of experiments/exp_05_tier1a_reanalysis.py, unchanged, to the
six untransformed problems of the supplementary table of "Greed is Good" (ACM
TELO 2021): GoldsteinPrice, SixHumpCamel, Hartmann6, GSobol, Rosenbrock and
StyblinskiTang. Analysis B is their per-problem procedure on their regret
pipeline: 51 runs, T = 250, paired Wilcoxon against the best-median method,
Holm correction, alpha = 0.05, run one-sided (the paper text) and two-sided
(the default of the call in their code). The functions of exp_05 are imported
and called as they are; only its module-level table of problems (PROBLEMS,
which maps each problem to its dimension) is replaced while they run.

The script lists the entries whose equivalence to the best-median method
differs between the two tests and records, per problem, whether the
best-median method is the same under both. That it is the same holds by
construction: Analysis B takes the best-median method from the medians before
either test is run, so the sidedness of the test cannot change it.

Before the six problems it repeats Analysis B on the ten problems of their
Table 2 through the same calls and compares the result with the sets stored in
results/exp_05_tier1a.json. That file is read and not written.

Requires a clone of github.com/georgedeath/egreedy at the DATA_DIR of exp_05.
Their data stays outside this repository; only derived statistics are written
here.

Usage:
    python experiments/exp_05b_supplementary_sidedness.py

Output:
    results/exp_05b_supplementary_sidedness.json
"""
import hashlib
import importlib.util
import json
import platform
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import scipy
import statsmodels

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXP05_PATH = PROJECT_ROOT / "experiments" / "exp_05_tier1a_reanalysis.py"
EXP05_OUTPUT = PROJECT_ROOT / "results" / "exp_05_tier1a.json"
OUT_PATH = PROJECT_ROOT / "results" / "exp_05b_supplementary_sidedness.json"

# The untransformed problems of their supplementary table. The dimension of
# each is read from the published runs.
SUPPLEMENTARY_PROBLEMS = [
    "GoldsteinPrice",
    "SixHumpCamel",
    "Hartmann6",
    "GSobol",
    "Rosenbrock",
    "StyblinskiTang",
]


def load_exp05():
    """Import exp_05 as a module, without running its main()."""
    spec = importlib.util.spec_from_file_location("exp_05_tier1a_reanalysis", EXP05_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def problems_replaced(exp05, problems: dict):
    """Let the functions of exp_05 iterate over `problems`, then restore its own."""
    original = exp05.PROBLEMS
    exp05.PROBLEMS = problems
    try:
        yield
    finally:
        exp05.PROBLEMS = original


def analysis_b(exp05) -> dict:
    """Analysis B of exp_05 on whatever exp05.PROBLEMS holds: its own calls."""
    fopt, fopt_sources = exp05.load_fopt()
    best = exp05.load_best_so_far(fopt)
    one_sided = exp05.equivalence_sets(best, fopt, exp05.T_FULL, alternative="greater")
    two_sided = exp05.equivalence_sets(best, fopt, exp05.T_FULL, alternative="two-sided")
    medians = {
        prob: {
            meth: float(np.median(exp05.regret_at(best, fopt, prob, meth, exp05.T_FULL)))
            for meth in exp05.METHODS
        }
        for prob in exp05.PROBLEMS
    }
    return {
        "f_opt_sources": fopt_sources,
        "medians": medians,
        "one_sided": one_sided,
        "two_sided": two_sided,
    }


def dimensions(exp05, problems: list) -> dict:
    """Dimension of each problem, from the design matrix of its first EI run."""
    out = {}
    for prob in problems:
        path = exp05.DATA_DIR / "results_paper" / f"{prob}_1_{exp05.T_FULL}_EI.npz"
        out[prob] = int(np.load(path)["Xtr"].shape[1])
    return out


def check_table_2(exp05) -> dict:
    """Analysis B on the ten problems of Table 2 against the stored output of exp_05."""
    stored = json.loads(EXP05_OUTPUT.read_text())
    res = analysis_b(exp05)
    pairs = [
        ("one_sided", "analysis_B_equivalence_sets"),
        ("two_sided", "analysis_B_equivalence_sets_two_sided"),
    ]
    differing = []
    for ours, theirs in pairs:
        for prob in exp05.PROBLEMS:
            for field in ("best_method", "equivalent_to_best", "holm_pvalues"):
                if res[ours][prob][field] != stored[theirs][prob][field]:
                    differing.append(f"{ours}/{prob}/{field}")
    return {
        "stored_output": str(EXP05_OUTPUT.relative_to(PROJECT_ROOT)),
        "problems": list(exp05.PROBLEMS),
        "fields_compared": ["best_method", "equivalent_to_best", "holm_pvalues"],
        "differing": differing,
        "equal_to_stored_output": not differing,
    }


def entries_that_differ(exp05, res: dict) -> list:
    """Problem/method entries that are equivalent to the best under one test only."""
    out = []
    for prob in exp05.PROBLEMS:
        one, two = res["one_sided"][prob], res["two_sided"][prob]
        for meth in exp05.METHODS:
            in_one = meth in one["equivalent_to_best"]
            in_two = meth in two["equivalent_to_best"]
            if in_one != in_two:
                out.append({
                    "problem": prob,
                    "method": meth,
                    "best_method": one["best_method"],
                    "equivalent_one_sided": in_one,
                    "equivalent_two_sided": in_two,
                    "holm_p_one_sided": one["holm_pvalues"][meth],
                    "holm_p_two_sided": two["holm_pvalues"][meth],
                    "median_regret": res["medians"][prob][meth],
                })
    return out


def home_relative(path: Path) -> str:
    """The path with the home folder written as ~."""
    try:
        return str(Path("~") / path.relative_to(Path.home()))
    except ValueError:
        return str(path)


def main():
    exp05 = load_exp05()
    data_dir = exp05.DATA_DIR
    if not data_dir.is_dir() or not (data_dir / "results_paper").is_dir():
        sys.exit(
            f"Data not found at {data_dir}. Clone the published results first:\n"
            f"  git clone https://github.com/georgedeath/egreedy {data_dir}"
        )
    commit = exp05.upstream_commit()
    print(f"Data: {home_relative(data_dir)}  (upstream commit {commit[:12]})")

    print("\n=== Check: Analysis B on the ten problems of Table 2 vs the stored output ===")
    check = check_table_2(exp05)
    if not check["equal_to_stored_output"]:
        print("  differs from the stored output of exp_05 in: " + ", ".join(check["differing"]))
        sys.exit(1)
    print(f"  equal to {check['stored_output']} on all {len(check['problems'])} problems.")

    print("\n=== Analysis B on the six untransformed problems of the supplementary table ===")
    dims = dimensions(exp05, SUPPLEMENTARY_PROBLEMS)
    with problems_replaced(exp05, dims):
        res = analysis_b(exp05)
        differ = entries_that_differ(exp05, res)
        same_best = {
            prob: res["one_sided"][prob]["best_method"] == res["two_sided"][prob]["best_method"]
            for prob in exp05.PROBLEMS
        }
    for label, key in (("one-sided (paper text)", "one_sided"),
                       ("two-sided (their code's wilcoxon default)", "two_sided")):
        print(f"  {label}:")
        for prob, rec in res[key].items():
            print(f"    {prob:<15} best={rec['best_method']:<8} "
                  f"set: {', '.join(rec['equivalent_to_best'])}")
    print("  entries whose equivalence differs between the two tests:")
    for e in differ:
        print(f"    {e['method']} on {e['problem']}: "
              f"one-sided {'equivalent' if e['equivalent_one_sided'] else 'not equivalent'} "
              f"(Holm p = {e['holm_p_one_sided']}), "
              f"two-sided {'equivalent' if e['equivalent_two_sided'] else 'not equivalent'} "
              f"(Holm p = {e['holm_p_two_sided']})")
    if not differ:
        print("    none")
    print(f"  best-median method the same under both tests on all problems: "
          f"{all(same_best.values())}")

    summary = {
        "provenance": {
            "source": "https://github.com/georgedeath/egreedy",
            "commit": commit,
            "data_dir": home_relative(data_dir),
            "paper": "De Ath et al., Greed is Good (ACM TELO 2021), "
                     "supplementary table of the untransformed functions",
            "file_pattern": "{Problem}_{run}_250_{Method}.npz, runs 1..51, "
                            "eps arms eRandom_eps0.1 / eFront_eps0.1",
            "analysis": "Analysis B of experiments/exp_05_tier1a_reanalysis.py (load_fopt, "
                        "load_best_so_far, regret_at, equivalence_sets), imported and called "
                        "unchanged; only its module-level table of problems (PROBLEMS) is replaced",
            "exp_05_sha256": hashlib.sha256(EXP05_PATH.read_bytes()).hexdigest(),
            "settings": {
                "runs": len(list(exp05.RUNS)),
                "T": exp05.T_FULL,
                "alpha": exp05.ALPHA,
                "test": "paired Wilcoxon signed-rank against the best-median method",
                "alternatives": {"one_sided": "greater", "two_sided": "two-sided"},
                "correction": "holm",
                "methods": exp05.METHODS,
            },
            "versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "statsmodels": statsmodels.__version__,
            },
        },
        "check_table_2": check,
        "problems": dims,
        "f_opt_sources": res["f_opt_sources"],
        "median_regret": res["medians"],
        "equivalence_sets_one_sided": res["one_sided"],
        "equivalence_sets_two_sided": res["two_sided"],
        "best_method_same_under_both_tests": same_best,
        "best_method_same_on_all_problems": all(same_best.values()),
        "entries_that_differ": differ,
        "n_entries_that_differ": len(differ),
    }
    OUT_PATH.parent.mkdir(exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults written to {OUT_PATH.relative_to(PROJECT_ROOT)}")
    print("\nDone.")


if __name__ == "__main__":
    main()
