"""Round-5 assets (plain-claims pass; text only). Run from anywhere.

  python report/phase3_paper/make_assets_r5.py

Round 5 runs no cell and computes no number. Everything written here is taken from files that
are frozen: the generated number files of rounds 3 and 4 (figures/r3_numbers.json,
figures/r4_numbers.json), table files of rounds 2 and 4, the two protocol files, and, as a
check of four table cells, results/exp_16_analysis.json.

 figures/r5_numbers.tex, .json   \\rfive{key}. Numbers that the round-4 text printed only inside a
                                 generated sentence are cut out of that sentence, character for
                                 character (each pattern must match exactly once); two values are
                                 repeated without the plus sign for the abstract and Section 8; two appendix
                                 sentences are repeated with the wording of round 5.
 figures/r5_tab_claims.tex       Table 1 of round 2 with a shorter caption; the body is unchanged.
 figures/r5_tab_main.tex         Table 4 of round 4 as it is: caption and body are unchanged (the closing words of
                                 the caption, "Post hoc, rounds 3 and 4.", were dropped at first and put back).
 figures/r5_tab_arms.tex         Table 5 of round 4 without the closing words of its caption ("Post hoc."); the
                                 round labels inside the caption stay; the body is unchanged.
 figures/r5_tab_timeline_r2.tex  event table of round 2 with the wording of round 5 in its last column.
 figures/r5_tab_timeline_r4.tex  event table of rounds 3 and 4, likewise.
 figures/r5_tab_fixed.tex        the sentences that the protocols of rounds 3 and 4 fixed for the
                                 outcomes that occurred, read from docs/posthoc_protocol_r3.md and
                                 docs/posthoc_protocol_r4.md. Nothing in it is typed here.
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
FIG = HERE / "figures"
P3 = ROOT / "docs" / "posthoc_protocol_r3.md"
P4 = ROOT / "docs" / "posthoc_protocol_r4.md"

VAL = r"\$[+-]?\d+\.\d+\$ \[\$[+-]?\d+\.\d+\$, \$[+-]?\d+\.\d+\$\]"      # $-0.22$ [$-0.54$, $+0.11$]
PCT = r"\d+\\%"


def _load(name: str) -> dict:
    return json.loads((FIG / name).read_text())


def _one(pattern: str, text: str, what: str) -> tuple:
    ms = re.findall(pattern, text)
    assert len(ms) == 1, f"{what}: pattern matches {len(ms)} times"
    return ms[0] if isinstance(ms[0], tuple) else (ms[0],)


def _unsigned(v: str) -> str:
    """The same value without plus signs (minus signs stay)."""
    assert re.fullmatch(VAL, v), v
    return v.replace("$+", "$")


def _resub(text: str, pattern: str, new: str, n: int = 1) -> str:
    out, k = re.subn(pattern, lambda m: new, text)
    assert k == n, f"{pattern[:50]!r} matches {k} times, expected {n}"
    return out


def _sub_once(text: str, old: str, new: str, n: int = 1) -> str:
    assert text.count(old) == n, f"{old[:50]!r} occurs {text.count(old)} times, expected {n}"
    return text.replace(old, new)


def numbers() -> dict:
    r3, r4 = _load("r3_numbers.json"), _load("r4_numbers.json")
    n: dict = {}

    # ---- abstract and Section 8: the lead and the recovered part of rule T, without plus signs
    lead, rec = r4["t.eps-PF.all10.lead"], r4["t.eps-PF.all10.recovered"]
    n["abs.lead"] = _unsigned(lead)
    n["abs.recovered"] = _unsigned(rec)

    # ---- EI (default rule) minus Exploit with fixed noise (ten problems, d <= 2)
    a, b = _one(rf"differences are ({VAL}) and ({VAL}),", r4["exploit.default.c"], "exploit.default")
    n["exploit.default.all10"], n["exploit.default.lowd"] = a, b

    # ---- medians: problems on which Exploit is below EI (as run)
    a, b = _one(r"below EI on (\d+) of the 10 problems with fixed noise, against (\d+) with inferred noise",
                r3["exploit.medians"], "exploit.medians")
    n["exploit.med.fixed"], n["exploit.med.inferred"] = a, b

    # ---- rule G: the eps-greedy arms minus EI (as run), T = 250
    for arm in ("eps-PF", "eps-RS"):
        dflt, asrun = _one(rf"\(({VAL}) against EI with BoTorch's default rule, ({VAL}) against EI as run\)",
                           r4[f"g.{arm}.sentence"], f"g.{arm}")
        assert dflt == r4[f"a3.{arm}.T250.all10"], arm
        n[f"g.{arm}.asrun"] = asrun

    # ---- rule G at T = 50: advantage over EI (default rule); the order of the sentence is eps-RS, eps-PF
    a, b = _one(rf"at that budget are ({VAL}) and ({VAL}),", r4["g.early"], "g.early")
    flip = lambda v: v.translate(str.maketrans("+-", "-+"))                    # noqa: E731
    lo_hi = lambda v: re.findall(r"[+-]?\d+\.\d+", v)                          # noqa: E731
    for arm, v in (("eps-RS", a), ("eps-PF", b)):
        p, lo, hi = lo_hi(v)
        q, qlo, qhi = lo_hi(r4[f"a3.{arm}.T50.all10"])                         # arm minus EI, same quantity
        assert flip(p) == q and flip(lo) == qhi and flip(hi) == qlo, (arm, v, r4[f"a3.{arm}.T50.all10"])
        n[f"g.early.{arm}"] = v

    # ---- rule L at T = 50, and two intervals over problems that the round-4 main text printed
    n["l.early"] = _one(rf"default rule is ({VAL}) over the ten problems", r4["l.early"], "l.early")[0]
    CIP = r"\[\$[+-]?\d+\.\d+\$, \$[+-]?\d+\.\d+\$\]"
    n["l.early.cip"] = _one(rf"\(over problems ({CIP}), which includes zero\)", r4["l.early"], "l.early.cip")[0]
    dflt, asrun = _one(rf"Over problems the interval is ({CIP}) against the default rule and ({CIP}) against EI as run",
                       r4["l.problems"], "l.problems")
    assert dflt == r4["a2.all10.cip"]
    n["l.asrun.cip"] = asrun

    # ---- EI's mean absolute gap at d <= 2 (the rounded value of the round-4 short forms)
    n["gap.ei.near"] = _one(r"stays near (\$\d+\.\d+\$) \(", r4["gap.ei.clause"], "gap.ei.near")[0]

    # ---- one problem left out
    n["loo.wf"] = _one(rf"Without WangFreitas LogEI minus EI is ({VAL}),", r4["t.loo"], "loo.wf")[0]
    n["loo.cos"] = _one(rf"eps-PF minus EI is ({VAL}), so no lead", r4["t.loo"], "loo.cos")[0]

    # ---- probe record under fixed noise
    a, b, c, d = _one(rf"in ({PCT}) of its iterations on BraninForrester, ({PCT}) on Branin and ({PCT}) on "
                      rf"WangFreitas, against at most ({PCT}) with inferred noise", r4["a8.block"], "probe zero")
    n["probe.zero.BraninForrester"], n["probe.zero.Branin"], n["probe.zero.WangFreitas"] = a, b, c
    n["probe.zero.inferred.max"] = d
    a, b, c = _one(rf"no positive raw sample in ({PCT}), ({PCT}) and ({PCT}) of its iterations there",
                   r4["a8.block"], "probe fallback")
    n["probe.fallback.BraninForrester"], n["probe.fallback.Branin"], n["probe.fallback.WangFreitas"] = a, b, c

    # ---- sentence directed by the author after the report of round 5 (Section 6.5): the rows of the four
    # problems with d >= 6 in the frozen table of differences to EI (default rule), columns LogEI and
    # eps-PF, with the sign turned so that a lead is positive. Nothing is computed: the cells are read,
    # the sign character is turned, and for the three problems other than Hartmann6Log the smallest and
    # the largest of the six values are taken. Each cell must equal the analysis output at two decimals.
    tab = (FIG / "r4_tab_vsei.tex").read_text()
    ana = json.loads((ROOT / "results" / "exp_16_analysis.json").read_text())
    high = [p for p, d in ana["meta"]["dims"].items() if d >= 6]
    assert sorted(high) == ["GSobolLog", "Hartmann6Log", "RosenbrockLog", "StyblinskiTangLog"], high
    turn = lambda v: v.translate(str.maketrans("+-", "-+"))                   # noqa: E731
    cells = {}
    for prob in high:
        a, b = _one(rf"(?m)^{re.escape(prob)} & \$([+-]\d+\.\d+)\$ \[[^\]]*\] & \$([+-]\d+\.\d+)\$ \[", tab, f"vsei {prob}")
        assert a == f"{ana['A2']['T250']['per_problem'][prob]['diff']:+.2f}", (prob, a)
        assert b == f"{ana['A3']['eps-PF']['T250']['per_problem'][prob]['diff']:+.2f}", (prob, b)
        cells[prob] = (turn(a), turn(b))
    others = sorted((v for prob, vs in cells.items() if prob != "Hartmann6Log" for v in vs), key=float)
    assert len(others) == 6 and float(others[0]) > 0, others
    n["hart.logei"], n["hart.eps-PF"] = (f"${v}$" for v in cells["Hartmann6Log"])
    n["hart.others.min"], n["hart.others.max"] = f"${others[0]}$", f"${others[-1]}$"

    # ---- two appendix sentences of round 4 with the wording of round 5 (INSTRUCTION_R5 Section 4, item 6)
    # The passages that are replaced are matched by the words around them, so that this file does not
    # repeat the wording it removes. Each pattern must match exactly once.
    s = r4["amendments.sentence"]
    s = _resub(s, r"^One amendment followed, after the results and one reading of the build[^.]*\.",
               "One amendment followed, after the results and one reading of the build.")
    s = _resub(s, r"which those \w+ had computed before it was written", "which had been computed before it was written")
    n["amendments.sentence"] = s
    s = r4["t.loo.appendix"]
    s = _resub(s, r"it was added after the results, on the request of [^.]*\.",
               "it was added after the results and a reading of the build.")
    n["t.loo.appendix"] = s
    return n


# ----------------------------------------------------------------------------
# tables of earlier rounds with changed captions or wording
# ----------------------------------------------------------------------------
def _split_caption(t: str) -> tuple[str, str, str]:
    """(before the caption text, caption text, after it); the caption is balanced braces."""
    i = t.index("\\caption{") + len("\\caption{")
    depth, j = 1, i
    while depth:
        depth += {"{": 1, "}": -1}.get(t[j], 0)
        j += 1
    return t[:i], t[i:j - 1], t[j - 1:]


def table_claims() -> str:
    t = (FIG / "r2_tab_claims.tex").read_text()
    head, cap, tail = _split_caption(t)
    cap = _sub_once(cap, "follow the rules of Table~\\ref{tab:r2-rules}; they are post hoc and not blind (see text).",
                    "follow the rules of Table~\\ref{tab:r2-rules}.")
    return head + cap + tail


def table_main() -> str:
    t = (FIG / "r4_tab_main.tex").read_text()
    head, cap, tail = _split_caption(t)
    # The closing words "Post hoc, rounds 3 and 4." were dropped in round 5 and put back on the author's
    # direction: the round-3 protocol has its results labelled with the round wherever they are reported.
    assert cap.endswith(" Post hoc, rounds 3 and 4.")
    return head + cap + tail


def table_arms() -> str:
    t = (FIG / "r4_tab_arms.tex").read_text()
    head, cap, tail = _split_caption(t)
    assert cap.endswith(" Post hoc.")
    cap = cap[: -len(" Post hoc.")]
    return head + cap + tail


def table_timeline_r2() -> str:
    t = (FIG / "r2_tab_timeline.tex").read_text()
    return _resub(t, r"already computed by \w+", "already computed", n=3)


def table_timeline_r4() -> str:
    t = (FIG / "r4_tab_timeline.tex").read_text()
    t = _resub(t, r"the values its \w+ had computed", "the values already computed")
    t = _resub(t, r"the \w+ read and its confirming pass seen", "the reading and the check of its corrections seen")
    return _resub(t, r"one \w+ read seen", "one reading seen", n=2)


# ----------------------------------------------------------------------------
# the sentences fixed by the protocols of rounds 3 and 4
# ----------------------------------------------------------------------------
def _flat(p: Path) -> str:
    return re.sub(r"\s+", " ", p.read_text())


def _quote_after(text: str, anchor: str) -> str:
    """The first double-quoted passage after the one occurrence of `anchor`."""
    assert text.count(anchor) == 1, f"anchor occurs {text.count(anchor)} times: {anchor[:70]}"
    i = text.index(anchor) + len(anchor)
    a = text.index('"', i)
    b = text.index('"', a + 1)
    return text[a + 1:b]


def fixed_rows() -> list[dict]:
    t3, t4 = _flat(P3), _flat(P4)
    r3, r4 = _load("r3_numbers.json"), _load("r4_numbers.json")
    rows: list[dict] = []

    def add(rnd, rule, outcome, sentence, note=""):
        rows.append({"round": rnd, "rule": rule, "outcome": outcome, "sentence": sentence, "note": note})

    # ---- round 3 (docs/posthoc_protocol_r3.md, Part 2 and Amendments R3-A1, R3-A3)
    assert r3["gap.phrase"] == "accounts for part of"                 # the Gap rule gave "part"
    add("3", "Gap", "part", _quote_after(t3, "- Exactly one holds: "))
    add("3", "Gap, their other settings", "any", _quote_after(t3, "Where S2 was run, one sentence follows without a rule: "))
    add("3", "Ordering", "neither changes", _quote_after(t3, 'The sentence for "neither changes" becomes: '),
        "as amended by R3-A1")
    add("3", "Claims", "any", _quote_after(t3, "Summary sentence: "))
    add("3", "LogEI", "below zero", _quote_after(t3, "- The interval lies below zero (LogEI has the lower regret): "),
        "replaced in round 4")
    add("3", "Seeding, EI", "excludes zero", _quote_after(t3, "over All 10: - The interval excludes zero: "))
    add("3", "Seeding, LogEI", "above zero", _quote_after(t3, "*Sentence for an interval above zero.* "),
        "added by R3-A3")
    scope = _quote_after(t3, "**In every case.** The paper states which surrogate each result belongs to: ")
    i = t3.index("*First scope sentence.*")
    old = _quote_after(t3[i:], "*First scope sentence.* ")
    new = _quote_after(t3[i:], f'*First scope sentence.* "{old}" becomes ')
    add("3", "In every case", "any", _sub_once(scope, old, new), "as amended by R3-A1")
    add("3", "Abstract", "part", _quote_after(t3, "**Abstract.** One sentence on this round, built from the outcomes above: "),
        "clause on Exploit replaced by R3-A1")

    # ---- round 4 (docs/posthoc_protocol_r4.md, Rules)
    assert r4["l.word"] == "as-run only" and r4["g.eps-PF.word"] == "ahead" and r4["g.eps-RS.word"] == "ahead"
    assert r4["t.word"] == "none" and r4["t.eps-PF.highd.word"] == "all" and r4["t.eps-PF.lowd.word"] == "none"
    add("4", "L", "as-run only", _quote_after(t4, "- `as-run only` (interval includes zero): "))
    add("4", "L, in place of the round-3 sentence", "as-run only",
        _quote_after(t4, "depends on the restart rule.\" The round-3 sentence is replaced by: "))
    add("4", "G (eps-PF, eps-RS)", "ahead", _quote_after(t4, "- `ahead` (interval below zero): "))
    add("4", "T", "none", _quote_after(t4, "- `none` (G is `ahead`, L is not `both`): "))
    add("4", "T, d at least 6", "all",
        _quote_after(t4, "- `all` (G is `ahead`, L is `both`, the interval of remaining includes zero or lies below it): "))
    add("4", "closing sentence of the paragraph", "any", _quote_after(t4, "The paragraph ends, whatever the outcome, with: "))
    return rows


def _tex(s: str) -> str:
    """Protocol text to LaTeX: nothing is reworded; signs and brackets are set so that they print."""
    s = s.replace("\\", "\\textbackslash{}")
    s = re.sub(r"(?<![\w.])-(\d+(?:\.\d+)?)", r"$-$\1", s)              # minus signs of numbers
    s = s.replace("<", "\\textless{}").replace(">", "\\textgreater{}")
    s = s.replace("|", "\\textbar{}").replace("%", "\\%").replace("&", "\\&").replace("_", "\\_").replace("#", "\\#")
    s = re.sub(r"`([^`]*)`", r"\1", s)
    return s


def table_fixed() -> str:
    rows = fixed_rows()
    out = ["\\begin{table}[p]", "\\centering",
           "\\caption{Sentences that the protocols of rounds 3 and 4 fixed in advance for the outcomes that occurred, "
           "word for word as the protocol files have them (\\texttt{docs/posthoc\\_protocol\\_r3.md}, "
           "\\texttt{docs/posthoc\\_protocol\\_r4.md}). The table is generated from those files. Text between \\textless{} and "
           "\\textgreater{} is a slot of the protocols for a number or for alternatives; the numbers are in "
           "Section~\\ref{sec:r3} and Appendix~\\ref{app:r3}. Outcome: the case of the rule that occurred; any: the sentence was fixed for every "
           "case. The main text states these outcomes in its own words (Amendment R4-A2).}",
           "\\label{tab:r5-fixed}", "\\scriptsize", "\\setlength{\\tabcolsep}{4pt}",
           "\\begin{tabular}{@{}l>{\\raggedright\\arraybackslash}p{2.5cm}>{\\raggedright\\arraybackslash}p{2.2cm}p{9.8cm}@{}}",
           "\\toprule", "Round & Rule & Outcome & Sentence fixed by the protocol \\\\", "\\midrule"]
    for r in rows:
        outcome = r["outcome"] + (f" ({r['note']})" if r["note"] else "")
        out.append(f"{r['round']} & {_tex(r['rule'])} & {_tex(outcome)} & {_tex(r['sentence'])} \\\\[2pt]")
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(out)


TABLES = {
    "r5_tab_claims.tex": table_claims, "r5_tab_main.tex": table_main, "r5_tab_arms.tex": table_arms,
    "r5_tab_timeline_r2.tex": table_timeline_r2, "r5_tab_timeline_r4.tex": table_timeline_r4,
    "r5_tab_fixed.tex": table_fixed,
}


def numbers_tex(n: dict) -> str:
    out = ["% Generated by make_assets_r5.py from figures/r3_numbers.json and figures/r4_numbers.json. Do not edit.",
           "\\makeatletter",
           "\\newcommand{\\rfive}[1]{\\ifcsname rfive@#1\\endcsname\\csname rfive@#1\\endcsname\\else"
           "\\errmessage{undefined round-5 key: #1}\\fi}"]
    for k in sorted(n):
        out.append("\\expandafter\\def\\csname rfive@%s\\endcsname{%s}" % (k, n[k]))
    out += ["\\makeatother", ""]
    return "\n".join(out)


def main() -> None:
    n = numbers()
    (FIG / "r5_numbers.json").write_text(json.dumps(n, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    (FIG / "r5_numbers.tex").write_text(numbers_tex(n))
    for name, fn in TABLES.items():
        (FIG / name).write_text(fn())
    print(f"r5 assets: {len(n)} keys, {len(TABLES)} tables, {len(fixed_rows())} protocol sentences")


if __name__ == "__main__":
    main()
