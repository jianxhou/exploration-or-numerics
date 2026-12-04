"""Results browser with the round-4 cells added.

  python report/make_results_browser_r4.py [OUT.html]

Uses the generators of rounds 2 and 3 unchanged and adds, from results/exp_16_curves.json,
EI with BoTorch's default restart rule on the fixed-noise surrogate (exp_16, job J4), shown
with the fixed-noise gradient-based arms of round 3.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import make_results_browser_r3 as b3  # noqa: E402

b = b3.b
CV4 = json.load(open(HERE.parent / "results" / "exp_16_curves.json"))


def main() -> None:
    real_main = b.main
    b.main = lambda: None          # the round-3 script adds its sources, then calls b.main()
    try:
        b3.main()
    finally:
        b.main = real_main
    for p, cur in CV4["J4"]["EIdefault"].items():
        b.data["curves"]["grad_fixed"][p]["EI-default-rule"] = cur
    b.NAMES["EI-default-rule"] = ("EI (BoTorch's default restart rule; round 3 with inferred "
                                  "noise, round 4 with fixed noise)")
    b.SOURCES["grad_fixed"] = ("This study, gradient-based, surrogate noise fixed at 1e-6 "
                               "(round 3, exp_15; EI with the default restart rule from round 4, "
                               "exp_16; 30 seeds)")
    b.data["sources"] = b.SOURCES
    b.main()


if __name__ == "__main__":
    main()
