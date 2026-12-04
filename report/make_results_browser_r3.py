"""Results browser with the round-3 cells added as two data sources.

  python report/make_results_browser_r3.py [OUT.html]

Uses the round-2 generator unchanged and adds, from results/exp_15_curves.json: the
gradient-based arms with the surrogate's noise fixed at 1e-6, the arms run with the
surrogate settings of the released code of De Ath et al. (problems with d <= 2), and EI with
BoTorch's default restart rule (shown with the gradient-based arms of the earlier rounds).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import make_results_browser as b  # noqa: E402

CV3 = json.load(open(HERE.parent / "results" / "exp_15_curves.json"))


def by_problem(block: dict) -> dict:
    out: dict = {}
    for arm, by_p in block.items():
        for p, cur in by_p.items():
            out.setdefault(p, {})[arm] = cur
    return out


def main() -> None:
    if CV3.get("S1"):
        b.data["curves"]["grad_fixed"] = by_problem(CV3["S1"])
        b.SOURCES["grad_fixed"] = ("This study, gradient-based, surrogate noise fixed at 1e-6 "
                                   "(round 3, 30 seeds)")
    if CV3.get("S2"):
        b.data["curves"]["grad_theirs"] = by_problem(CV3["S2"])
        b.SOURCES["grad_theirs"] = ("This study, gradient-based, surrogate settings of their "
                                    "code (round 3, d <= 2, 30 seeds)")
    if CV3.get("J3"):
        for p, cur in by_problem(CV3["J3"]).items():
            b.data["curves"]["grad"][p]["EI-default-rule"] = cur["EIdefault"]
        b.COL["EI-default-rule"] = "#7F7F7F"
        b.NAMES["EI-default-rule"] = "EI (BoTorch's default restart rule, round 3)"
    b.data["sources"] = b.SOURCES
    b.main()


if __name__ == "__main__":
    main()
