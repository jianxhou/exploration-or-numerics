"""Round-4 assets for the Version 2 working paper (docs/posthoc_protocol_r4.md).

Reads results/exp_16_analysis.json (and the round-3 output through make_assets_r3, which is
imported and not changed). Writes only r4_* files in figures/: r4_numbers.tex/.json with the
macro \\rfour{key}, and the tables. A table that replaces a round-3 table carries the
round-3 values unchanged and adds a column, rows or a changed phrase.

Every sentence that a rule of the protocol fixes is generated here from the outcome word.
Nothing is typed by hand in the paper.

Usage:  python report/phase3_paper/make_assets_r4.py
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
# EXP16_RESULTS_DIR and EXP16_FIG_DIR point a dry run at a scratch directory; unset in real runs.
RES = Path(os.environ.get("EXP16_RESULTS_DIR", ROOT / "results"))
FIG = Path(os.environ.get("EXP16_FIG_DIR", HERE / "figures"))

import make_assets_r3 as m3  # noqa: E402  (round-3 values, formatting helpers)

A = json.load(open(RES / "exp_16_analysis.json"))
R3 = m3.A
N3 = m3.numbers()
PROV3 = json.load(open(ROOT / "results" / "exp_15_provenance.json"))
PROV4 = json.load(open(RES / "exp_16_provenance.json"))
PILOT = json.load(open(RES / "exp_16_pilot_summary.json"))
SENS_PATH = RES / "exp_16_sensitivity.json"
S = json.load(open(SENS_PATH)) if SENS_PATH.exists() else None
HAS_J4 = bool(A["meta"]["J4_included"])
TEN, LOWD, HIGHD = m3.TEN, m3.LOWD, m3.HIGHD
GROUPS = ("all10", "lowd", "highd")
GROUP_TEX = m3.GROUP_TEX
GROUP_AT = {"lowd": "at $d\\leq2$", "highd": "at $d\\geq6$"}
ARM_TEX = dict(m3.ARM_TEX, EIdef="EI (default rule)")
ARM_TEX_TABLE = dict(ARM_TEX, EI="EI (as run)")
EPS = ("eps-PF", "eps-RS")
SEC = "Section~\\ref{sec:r3}"
ci, cip, pm, sci_tex = m3.ci, m3.cip, m3.pm, m3.sci_tex
ASRUN_L = N3["logei.S1.all10"]  # LogEI minus EI as run with fixed noise, the round-3 value


def includes_zero(iv: list) -> bool:
    return iv[0] <= 0 <= iv[1]


def pct(x: float) -> str:
    """A share as a percentage; a positive share below 0.5% is given as 'under 1%'."""
    if x == 0:
        return "0\\%"
    if x < 0.005:
        return "under 1\\%"
    return f"{100 * x:.0f}\\%"


def share(x: float | None) -> str:
    return "--" if x is None else f"${x:.3f}$"


def failed_note() -> str:
    j = A["meta"]["J4"]
    if j["n_failed"] == 0:
        return "No cell of EI with the default rule failed."
    where = "; ".join(f"{p}, {n} of 30 seeds" for p, n in j["failed_by_problem"].items())
    return (f"Under the failure rule {j['n_failed']} of the 300 cells of EI with the default "
            f"rule failed ({where}).")


def failed_beside() -> str:
    """Protocol: with more than 15 failed cells each rule sentence carries the failed count."""
    j = A["meta"]["J4"]
    return (f" ({j['n_failed']} of the 300 cells of EI with the default rule failed)"
            if j["more_than_15_failed"] else "")


def _failed_by_arm(arms: tuple) -> dict:
    """Failed fixed-noise cells of the given arms: {arm label: {problem: n}}."""
    out: dict = {}
    for job in m3.FIXED_JOBS:
        for prob, arm, _seed, _n in m3.META["failed_attempts"][job]["failed_cells"]:
            if arm in arms:
                out.setdefault(ARM_TEX_TABLE[arm], {}).setdefault(prob, 0)
                out[ARM_TEX_TABLE[arm]][prob] += 1
    if "EIdef" in arms and A["meta"]["J4"]["n_failed"]:
        out[ARM_TEX["EIdef"]] = dict(A["meta"]["J4"]["failed_by_problem"])
    return out


def _failed_list(arms: tuple) -> str:
    parts = []
    for label, by_p in _failed_by_arm(arms).items():
        items = [f"{p} ({n})" for p, n in by_p.items()]
        lst = items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]
        parts.append(f"{label} on {lst}")
    return "; ".join(parts)


def paired_note(arms: tuple) -> str:
    """For paired quantities of the given fixed-noise arms: seeds with a failed cell are dropped."""
    lst = _failed_list(arms)
    if not lst:
        return "No cell of these arms failed, so every difference uses 30 pairs per problem."
    return ("A seed whose fixed-noise cell failed in either arm is dropped from the pair. Failed "
            f"cells, as seeds of 30: {lst}.")


# ----------------------------------------------------------------------------
# Rule sentences (protocol, section Rules; verbatim apart from the numbers)
# ----------------------------------------------------------------------------

def _zero_tail(ivs: list, names: list | None = None) -> str:
    """'; both include zero', '; neither includes zero', or which of them does."""
    z = [includes_zero(iv) for iv in ivs]
    if all(z):
        return "; both include zero" if len(z) == 2 else "; all include zero"
    if not any(z):
        return "; neither includes zero" if len(z) == 2 else "; none includes zero"
    which = [n for n, f in zip(names or ["the first", "the second", "the third"], z, strict=False) if f]
    return "; " + " and ".join(which) + (" include zero" if len(which) > 1 else " includes zero")


def l_scope() -> tuple[str, str]:
    """Amendment R4-A1, A2: the replacement sentence of rule L is for the ten problems at
    T = 250. Names the group word where it differs, and gives the value at T = 50."""
    word = A["rules"]["L"]["all10"]
    parts = []
    for g in ("lowd", "highd"):
        wg = A["rules"]["L"][g]
        if wg == word:
            continue
        f = A["A2"]["T250"]["groups"][g]
        inf = R3["J3"]["LogEI_minus_EIdefault"][g]
        probs = LOWD if g == "lowd" else HIGHD
        per = {q: A["A2"]["T250"]["per_problem"][q]["diff"] for q in probs}
        top = max(per, key=lambda q: abs(per[q]))
        most = (f", most of it on {top}" if abs(per[top]) > 0.5 * abs(sum(per.values())) else "")
        if wg == "both":
            if inf["ci95"][1] < 0:
                parts.append(f"{GROUP_AT[g].capitalize()} LogEI is ahead of EI with the default rule "
                             f"under both noise treatments ({ci(f)} with fixed and {ci(inf)} with "
                             f"inferred noise){most}.")
            else:
                parts.append(f"{GROUP_AT[g].capitalize()} LogEI is ahead of EI with the default rule "
                             f"with fixed noise ({ci(f)}){most}.")
        elif wg == "reversed":
            parts.append(f"{GROUP_AT[g].capitalize()} EI with the default rule is ahead of LogEI with "
                         f"fixed noise ({ci(f)}).")
        else:
            parts.append(f"{GROUP_AT[g].capitalize()} LogEI is not separated from EI with the default "
                         f"rule with fixed noise ({ci(f)}).")
    scope = "That sentence is for the ten problems at $T=250$." + (" " + " ".join(parts) if parts else "")
    if len(parts) == 1 and parts[0].startswith("At $d\\geq6$ LogEI is ahead of EI with the default rule under both"):
        f6, i6 = A["A2"]["T250"]["groups"]["highd"], R3["J3"]["LogEI_minus_EIdefault"]["highd"]
        scope = ("That sentence is for the ten problems at $T=250$. At $d\\geq6$ LogEI is ahead of "
                 f"that arm under both noise treatments (fixed {ci(f6)}, inferred {ci(i6)}).")
    e = A["A2"]["T50"]["groups"]["all10"]
    we = ("LogEI is ahead of that arm" if e["ci95"][1] < 0 else "that arm is ahead of LogEI"
          if e["ci95"][0] > 0 else "the two are not separated")
    we_it = ("it is ahead" if e["ci95"][1] < 0 else "that arm is ahead"
             if e["ci95"][0] > 0 else "the two are not separated")
    # Section 6.5 gives the value at T = 50 beside the scope (Amendment R4-A1, A2).
    scope += (f" At $T=50$ with fixed noise {we_it} over the ten problems ({ci(e)}; over problems "
              f"{cip(e)}).")
    ztail = ", which includes zero" if includes_zero(e["ci95_problems"]) else ""
    early = (f"At $T=50$ with fixed noise LogEI minus EI with the default rule is {ci(e)} over the "
             f"ten problems (over problems {cip(e)}{ztail}), so on the interval over seeds {we} at "
             f"that budget (Table~\\ref{{tab:r4-early-b}}).")
    return scope, early


def l_group_clause() -> str:
    """Short clause for the summary sentences: the word of rule L where a group differs."""
    word = A["rules"]["L"]["all10"]
    out = []
    for g in ("lowd", "highd"):
        wg = A["rules"]["L"][g]
        if wg == word:
            continue
        inf = R3["J3"]["LogEI_minus_EIdefault"][g]
        if wg == "both":
            out.append(f"{GROUP_AT[g]} it is ahead under both" if inf["ci95"][1] < 0
                       else f"{GROUP_AT[g]} it is ahead with fixed noise")
        elif wg == "reversed":
            out.append(f"{GROUP_AT[g]} EI is ahead with fixed noise")
        else:
            out.append(f"{GROUP_AT[g]} the two are not separated with fixed noise")
    return ("; " + " and ".join(out)) if out else ""


def l_group_fixed() -> str:
    """Clause for a sentence that opens with "With the noise fixed": the word of rule L in a
    dimension group where it differs from that of the ten problems."""
    word = A["rules"]["L"]["all10"]
    out = []
    for g in ("lowd", "highd"):
        wg = A["rules"]["L"][g]
        if wg == word:
            continue
        out.append(f"{GROUP_AT[g]} " + {"both": "it is ahead", "reversed": "EI is ahead",
                                        "as-run only": "the two are not separated"}[wg])
    return ("; " + " and ".join(out)) if out else ""


def rule_l() -> dict:
    s = A["A2"]["T250"]["groups"]["all10"]
    word = A["rules"]["L"]["all10"]
    x = ci(s)
    fb = failed_beside()
    asrun = R3["R6"]["S1"]["all10"]
    if word == "both":
        sent = ("With the noise fixed, LogEI has the lower mean log regret than EI under both "
                f"restart rules (LogEI minus EI {x} against EI with BoTorch's default rule, "
                f"{ASRUN_L} against EI as run){fb}.")
        keep = "The absence of a LogEI advantage is specific to the inferred-noise surrogate."
    elif word == "as-run only":
        sent = (f"With the noise fixed, LogEI is ahead of EI as run ({ASRUN_L}) and is not "
                f"separated from EI with BoTorch's default restart rule ({x}){fb}. The "
                "fixed-noise advantage of LogEI depends on the restart rule.")
        keep = ("With BoTorch's default restart rule for EI, LogEI is not ahead of EI under "
                "either noise treatment.")
    else:
        sent = ("With the noise fixed and BoTorch's default restart rule, EI has the lower mean "
                f"log regret (LogEI minus EI {x}){fb}. The advantage of LogEI over EI as run "
                f"({ASRUN_L}) belongs to the restart rule that was run.")
        keep = ("With BoTorch's default restart rule for EI, LogEI is not ahead of EI under "
                "either noise treatment.")
    prob = (f"Over problems the interval is {cip(s)} against the default rule and {cip(asrun)} "
            f"against EI as run{_zero_tail([s['ci95_problems'], asrun['ci95_problems']])}.")
    scope, early = l_scope()
    grp = l_group_clause()
    if word == "both":
        short = ("With the noise fixed, the gradient-based LogEI arm has the lower mean log regret "
                 f"than EI under both restart rules for EI ({x} against EI with BoTorch's default "
                 "rule), so the absence of a LogEI advantage is specific to the inferred-noise "
                 f"surrogate ({SEC}).")
        disc = ("That null belongs to the inferred-noise surrogate: with the noise fixed, the "
                "gradient-based LogEI arm is ahead of EI under both restart rules for EI on ten "
                f"of these problems ({SEC}).")
    elif word == "as-run only":
        short = ("With the noise fixed, the gradient-based LogEI arm is ahead of EI as run and is "
                 f"not separated from EI with BoTorch's default restart rule ({x}). Over the ten "
                 "problems, with that rule, LogEI is not ahead of EI under either noise "
                 f"treatment{grp} ({SEC}).")
        disc = ("With the noise fixed, the gradient-based LogEI arm is ahead of EI as run and is "
                "not separated from EI with BoTorch's default restart rule on ten of these "
                f"problems{l_group_fixed()} ({SEC}).")
    else:
        short = ("With the noise fixed and BoTorch's default restart rule, the gradient-based EI "
                 f"arm has the lower mean log regret (LogEI minus EI {x}). Over the ten problems, "
                 f"with that rule, LogEI is not ahead of EI under either noise treatment{grp} "
                 f"({SEC}).")
        disc = ("With the noise fixed and BoTorch's default restart rule for EI, the "
                f"gradient-based EI arm is ahead of LogEI over ten of these problems{grp} ({SEC}).")
    if word == "as-run only":
        lim = ("With the noise fixed, LogEI is ahead of EI as run and, over the ten problems, is "
               f"not separated from EI with BoTorch's default restart rule ({x}{l_group_fixed()}; "
               f"{SEC}).")
    else:
        lim = short
    return {"word": word, "sentence": sent, "problems": prob, "keep": keep, "scope": scope,
            "early": early, "short": short, "discussion": disc, "limitation": lim}


def rule_g(arm: str, t: str = "T250") -> dict:
    s = A["A3"][arm][t]["groups"]["all10"]
    y = A["as_run"][f"{arm}_minus_EI"][t]["groups"]["all10"]
    word = A["rules"]["G"][arm][t]["all10"]
    name = ARM_TEX[arm]
    fb = failed_beside()
    if word == "ahead":
        sent = (f"With the noise fixed, {name} has the lower mean log regret than EI under both "
                f"restart rules ({ci(s)} against EI with BoTorch's default rule, {ci(y)} against "
                f"EI as run){fb}.")
    elif word == "not separated":
        sent = (f"With the noise fixed, {name} is ahead of EI as run ({ci(y)}) and is not "
                f"separated from EI with BoTorch's default restart rule ({ci(s)}){fb}.")
    else:
        sent = ("With the noise fixed and BoTorch's default restart rule, EI has the lower mean "
                f"log regret than {name} ({ci(s)}){fb}.")
    return {"word": word, "sentence": sent, "s": s}


def g_problems() -> str:
    """The intervals over problems of the two rule-G differences, with the zero remark."""
    a, b = (A["A3"][x]["T250"]["groups"]["all10"] for x in EPS)
    za, zb = includes_zero(a["ci95_problems"]), includes_zero(b["ci95_problems"])
    if za and zb:
        tail = "; both include zero"
    elif za or zb:
        tail = f"; the one for {EPS[0] if za else EPS[1]} includes zero"
    else:
        tail = ""
    return (f"Over problems the two intervals against the default rule are {cip(a)} for "
            f"{EPS[0]} and {cip(b)} for {EPS[1]}{tail}.")


T_PHRASE = {"no lead": "{arm} does not lead EI", "none": "LogEI recovers none of the lead of {arm}",
            "part": "LogEI recovers part of the lead of {arm}",
            "all": "LogEI and {arm} are not separated"}


def t_numbers(arm: str, g: str, form: str = "A5") -> tuple[str, str, str]:
    q = A[form][arm][g]
    return ci(q["lead"]), ci(q["recovered"]), ci(q["remaining"])


def t_sentence(arm: str = "eps-PF") -> str:
    """The sentence of rule T for the ten problems, as the protocol fixes it."""
    word = A["rules"]["T"][arm]["all10"]
    lead, rec, rem = t_numbers(arm, "all10")
    name = ARM_TEX[arm]
    fb = failed_beside()
    if word == "no lead":
        return ("With the noise fixed and BoTorch's default restart rule, "
                f"{name} does not lead EI ({lead}){fb}, so there is no lead of eps-greedy "
                "over EI for a numerically stable EI to recover.")
    if word == "none":
        return (f"With the noise fixed, {name} leads EI by {lead} and LogEI does not "
                f"({rec}){fb}. A numerically stable EI recovers none of that lead.")
    if word == "part":
        return (f"With the noise fixed, {name} leads EI by {lead}{fb}. LogEI recovers {rec} "
                f"of that lead, and {name} stays ahead of LogEI by {rem}.")
    return (f"With the noise fixed, {name} leads EI by {lead}, LogEI leads EI by {rec}, and "
            f"LogEI and {name} are not separated ({rem}){fb}.")



def t_none() -> str:
    """Amendment R4-A1, A1 and A4: which EI and which seeds the sentences of rule T use, and
    what the case named none means."""
    word = A["rules"]["T"]["eps-PF"]["all10"]
    lead = ("In the next sentences EI is EI with the default rule, on the seeds complete in "
            "the three arms.")
    if word == "none":
        return lead, "The case none means that the part LogEI recovers is not separated from zero."
    return lead, ""


def t_clause(arm: str, g: str) -> str:
    """The case of rule T for one arm and group as a clause with its numbers."""
    word = A["rules"]["T"][arm][g]
    lead, rec, rem = t_numbers(arm, g)
    name = ARM_TEX[arm]
    if word == "no lead":
        return f"{name} does not lead EI ({lead})"
    if word == "none":
        return f"{name} leads EI by {lead} and the recovered part is {rec}"
    if word == "part":
        return f"{name} leads EI by {lead}, LogEI recovers {rec} and {rem} remains"
    return f"LogEI and {name} lead EI by {rec} and {lead}, and the two are not separated ({rem})"



def t_groups() -> str:
    w = A["rules"]["T"]["eps-PF"]
    out = []
    for g in ("lowd", "highd"):
        if w[g] == w["all10"]:
            out.append(f"{GROUP_AT[g]} the case is the same")
        else:
            out.append(f"{GROUP_AT[g]} {t_clause('eps-PF', g)}")
    txt = "; ".join(out)
    return txt[0].upper() + txt[1:] + " (Table~\\ref{tab:r4-rulet})."



def t_rs() -> str:
    """One clause in Section 6.5; the numbers are in Appendix H (t_rs_full)."""
    w = A["rules"]["T"]
    same = all(w["eps-RS"][g] == w["eps-PF"][g] for g in GROUPS)
    if same:
        return "The cases are the same for eps-RS."
    return ("For eps-RS the case over the ten problems is the one in which "
            + T_PHRASE[w["eps-RS"]["all10"]].format(arm="eps-RS") + ".")


def t_rs_full() -> str:
    lead, rec, rem = t_numbers("eps-RS", "all10")
    return (f"For eps-RS, with EI with the default rule, the lead over the ten problems is "
            f"{lead}, the part that LogEI recovers {rec} and the remainder {rem}.")


def _pt(x: float) -> str:
    """A point value; one that would print as zero is given with three decimals."""
    return f"${x:+.3f}$" if (x != 0 and abs(x) < 0.005) else f"${x:+.2f}$"


L_WOULD = {"both": "LogEI would be ahead", "as-run only": "LogEI would not be separated",
           "reversed": "EI would be ahead"}
T_WOULD = {"no lead": "lead nothing", "none": "recover no separated part",
           "part": "recover part of eps-PF's lead", "all": "recover eps-PF's lead"}


def t_loo() -> tuple[str, str, str]:
    """Amendment R4-A1, B1: leave one problem out. Two sentences for Section 6.5 and a longer
    text for Appendix H. The third value is the part of the appendix text on the problem on
    which the lead rests (added after the confirming pass; values of rounds 3 and 4)."""
    if S is None:
        return "", "", ""
    L = S["B1_leave_one_out"]
    per, ch = L["per_left_out_problem"], L["changes_word"]
    bits = []
    for p in ch["L"]:
        q = per[p]
        wt = q["T"]["eps-PF"]["word"]
        tail = f" and {T_WOULD[wt]}" if wt != A["rules"]["T"]["eps-PF"]["all10"] else ""
        bits.append(f"without {p} LogEI minus EI is {ci(q['L'])}, so {L_WOULD[q['L']['word']]}{tail}")
    far = []
    for p in ch["G"]["eps-PF"]:
        q = per[p]
        wg = q["G"]["eps-PF"]["word"]
        cons = {"not separated": "no lead would be separated", "behind": "EI would be ahead",
                "ahead": "eps-PF would be ahead"}[wg]
        m = A["A6"]["medians"][p]
        above = all(m[k]["median"] > 10 * m["their30"]["median"]
                    for k in ("EIdef_fixed", "EIdef_inferred", "EI_fixed", "EI_inferred"))
        ctx = ""
        if above:
            far.append(p)
            ctx = (", where our EI's median regret stays over ten times theirs "
                   "(Table~\\ref{tab:r3-main}),")
        bits.append(f"without {p}{ctx} eps-PF minus EI is {ci(q['G']['eps-PF'])}, so {cons}")
    if not bits:
        main = ("Leaving out any one problem changes no case of the three rules "
                "(Table~\\ref{tab:r4-loo}).")
    else:
        body = ". ".join(b[0].upper() + b[1:] for b in bits)
        main = body + " (Table~\\ref{tab:r4-loo})."
    rl, rg = L["range_of_points"]["L"], L["range_of_points"]["G"]
    only_l = (f"{ch['L'][0]} is the only problem whose removal changes the case of rule L"
              if len(ch["L"]) == 1 else f"the removal of {len(ch['L'])} problems changes the case of rule L")
    gset = sorted(set(ch["G"]["eps-PF"]) | set(ch["G"]["eps-RS"]))
    only_g = (f"{gset[0]} the only one whose removal changes the case of rule G"
              if len(gset) == 1 else f"the removal of {len(gset)} problems changes the case of rule G")
    app = ("Table~\\ref{tab:r4-loo} leaves each problem out in turn; it was added after the "
           "results, on the request of the readers of the build. Over the ten leave-one-outs "
           f"LogEI minus EI with the default rule lies between {_pt(rl[0])} and {_pt(rl[1])}, "
           f"eps-PF minus that arm between {_pt(rg['eps-PF'][0])} and {_pt(rg['eps-PF'][1])} "
           f"and eps-RS minus it between {_pt(rg['eps-RS'][0])} and {_pt(rg['eps-RS'][1])}. "
           f"{only_l[0].upper()}{only_l[1:]}, and {only_g}. The words of the rules are those of "
           "the ten problems.")
    note = ""
    for p in far:
        x1 = R3["R5"]["exploit_detail"]["per_problem"]["S1"][p]
        xt = R3["R5"]["exploit_detail"]["per_problem"]["their30"][p]
        mdef = A["A6"]["medians"][p]["EIdef_inferred"]["median"]
        note += (f" On {p} the median regret of EI on our stack is more than ten times that of "
                "their EI runs with either restart rule and either noise treatment "
                "(Table~\\ref{tab:r3-main}; with the default rule and inferred noise it is "
                f"{sci_tex(mdef)})")
        if x1["excludes_zero"] and xt["excludes_zero"] and x1["diff"] * xt["diff"] < 0:
            note += (f". With fixed noise EI as run minus Exploit there is {ci(x1)} on our stack, "
                     f"and EI minus Exploit is {ci(xt)} in their runs")
        note += (f". The lead of the eps-greedy arms over EI rests on {p}, so it need not carry "
                 "over to their stack.")
    return main, app + note, note.strip()


def t_problems() -> str:
    q = A["A5"]["eps-PF"]["all10"]
    ivs = [q[k]["ci95_problems"] for k in ("lead", "recovered", "remaining")]
    names = ["lead", "recovered part", "remainder"]
    zero = [n for n, iv in zip(names, ivs, strict=True) if includes_zero(iv)]
    if len(zero) == 3:
        tail = "; all three include zero"
    elif zero:
        tail = ("; that of the " + " and that of the ".join(zero)
                + (" include zero" if len(zero) > 1 else " includes zero"))
    else:
        tail = "; none includes zero"
    return ("Over problems the intervals of lead, recovered part and remainder are "
            f"{cip(q['lead'])}, {cip(q['recovered'])} and {cip(q['remaining'])}{tail}.")



def t_short() -> str:
    word = A["rules"]["T"]["eps-PF"]["all10"]
    q = A["A5"]["eps-PF"]["all10"]
    lead, rec, rem = t_numbers("eps-PF", "all10")
    zl = includes_zero(q["lead"]["ci95_problems"])
    zr = includes_zero(q["recovered"]["ci95_problems"])
    prob = ("over problems both intervals include zero" if zl and zr else
            "over problems the first interval includes zero" if zl else
            "over problems the second interval includes zero" if zr else "")
    tail = f"(post hoc{'; ' + prob if prob else ''}; {SEC})"
    if word == "no lead":
        s1 = ("With the noise fixed and BoTorch's default restart rule, the gradient-based eps-PF "
              f"arm does not lead EI ({lead}), so there is no lead for a numerically stable EI to "
              f"recover {tail}.")
    elif word == "none":
        s1 = ("With the noise fixed, the gradient-based eps-PF arm leads EI with BoTorch's default "
              f"restart rule by {lead}, and the part LogEI recovers, {rec}, is not separated from "
              f"zero {tail}.")
    elif word == "part":
        s1 = ("With the noise fixed, the gradient-based eps-PF arm leads EI with BoTorch's default "
              f"restart rule by {lead}, and LogEI recovers {rec} of that lead {tail}.")
    else:
        s1 = ("With the noise fixed, the gradient-based eps-PF arm leads EI with BoTorch's default "
              f"restart rule by {lead}, LogEI leads it by {rec}, and LogEI and eps-PF are not "
              f"separated {tail}.")
    return s1 + t_group_difference()


def t_group_difference() -> str:
    """Names the group word where it differs from the ten-problem word (protocol)."""
    w = A["rules"]["T"]["eps-PF"]
    diff = [g for g in ("lowd", "highd") if w[g] != w["all10"]]
    if not diff:
        return ""
    parts = [f"{GROUP_AT[g]} " + T_PHRASE[w[g]].format(arm="eps-PF") for g in diff]
    s = " and ".join(parts)
    return " " + s[0].upper() + s[1:] + "."



def a1_sentence() -> str:
    f = A["A1"]["EIdef_minus_EI_fixed"]["T250"]["groups"]
    inf = A["A1"]["EIdef_minus_EI_inferred_T250_round3"]["all10"]
    j = A["meta"]["J4"]
    failed = (f", and {j['n_failed']} of its 300 cells failed (Appendix~\\ref{{app:r3}})"
              if j["n_failed"] else "")
    return ("Round 4 added EI with BoTorch's default restart rule on the fixed-noise surrogate. "
            "EI as run picks its restart points by another rule (Appendix~\\ref{app:methods}). "
            f"The round is post hoc and not blind (Appendix~\\ref{{app:prereg}}){failed}. The new "
            f"arm's mean log regret minus that of EI as run is {ci(f['all10'])} over the ten "
            f"problems, against {ci(inf)} with inferred noise.")


def _share_list(sh: dict, hit: list) -> str:
    """'86% of its iterations on A, 81% on B and 35% on C'."""
    first = f"{pct(sh[hit[0]])} of its iterations on {hit[0]}"
    if len(hit) == 1:
        return first
    rest = [f"{pct(sh[p])} on {p}" for p in hit[1:]]
    return first + (", " + ", ".join(rest[:-1]) if len(rest) > 1 else "") + " and " + rest[-1]



def a8_block() -> str:
    pr = A["A8"]["probe"]["EI"]
    fixed = {p: pr["fixed"][p]["all_zero"]["all"] for p in TEN}
    hit = sorted([p for p in TEN if fixed[p] >= 0.005], key=lambda p: -fixed[p])
    inf_max = max(pr["inferred"][p]["all_zero"]["all"] for p in hit)
    s1 = ("With fixed noise the EI arm as run finds EI exactly zero at all 64 raw samples in "
          f"{_share_list(fixed, hit)}, against at most {pct(inf_max)} with inferred noise "
          "(Table~\\ref{tab:r4-probe}).")
    fb = A["A8"].get("fallback", {})
    tail = ""
    if fb.get("recorded"):
        sh = {p: fb["per_problem"][p]["share"]["all"] for p in TEN}
        hit2 = sorted([p for p in TEN if sh[p] >= 0.005], key=lambda p: -sh[p])
        if not hit2:
            tail = (", and EI with the default rule then found a positive raw sample in all but "
                    "under 1\\% of its iterations")
        elif hit2 == hit:
            tail = (", and EI with the default rule still had no positive raw sample in "
                    + _and([pct(sh[q]) for q in hit2]) + " of its iterations there")
        elif len(hit2) <= 4:
            tail = (", and EI with the default rule still had no positive raw sample in "
                    f"{_share_list(sh, hit2)}")
        else:
            tail = (", and EI with the default rule still had no positive raw sample in "
                    f"{pct(sh[hit2[-1]])} to {pct(sh[hit2[0]])} of its iterations on "
                    f"{num_word(len(hit2))} problems")
    s2 = ("The arm then proposes a random raw sample; the stock call first redraws three larger "
          f"pools{tail} (Appendix~\\ref{{app:methods}}).")
    return s1 + " " + s2


def num_word(n: int) -> str:
    return ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
            "ten"][n]



def g_early() -> str:
    """Completion of the Section 7 sentence on a budget of 50 evaluations (rule G at T = 50),
    with the remark on the intervals over problems (Amendment R4-A1, A3)."""
    w = {x: A["rules"]["G"][x]["T50"]["all10"] for x in ("eps-RS", "eps-PF")}
    t50 = {x: A["A3"][x]["T50"]["groups"]["all10"] for x in ("eps-RS", "eps-PF")}
    adv = {x: ci(turned(t50[x])) for x in t50}
    head = ("Against EI with BoTorch's default restart rule the two advantages at that budget "
            f"are {adv['eps-RS']} and {adv['eps-PF']}")
    z = [includes_zero(t50[x]["ci95_problems"]) for x in ("eps-RS", "eps-PF")]
    prob = ("; over problems both intervals include zero" if all(z) else
            "; over problems neither interval includes zero" if not any(z) else
            "; over problems one of the two intervals includes zero")
    if w["eps-RS"] == w["eps-PF"] == "ahead":
        return head + f", so both arms are ahead of EI there under both restart rules{prob}."
    if w["eps-RS"] == w["eps-PF"] == "not separated":
        return head + f", and neither arm is separated from EI with that rule{prob}."
    if w["eps-RS"] == w["eps-PF"] == "behind":
        return head + f", so EI with that rule is ahead of both arms there{prob}."
    ph = {"ahead": "is ahead of EI with that rule", "not separated": "is not separated from EI "
          "with that rule", "behind": "is behind EI with that rule"}
    return head + f", so eps-RS {ph[w['eps-RS']]} and eps-PF {ph[w['eps-PF']]}{prob}."


def turned(s: dict) -> dict:
    out = {"diff": -s["diff"], "ci95": [-s["ci95"][1], -s["ci95"][0]]}
    if "ci95_problems" in s:
        out["ci95_problems"] = [-s["ci95_problems"][1], -s["ci95_problems"][0]]
    return out


ABS_GROUP = {"no lead": "no lead", "none": "none", "part": "part", "all": "all"}



def abstract_fixed() -> str:
    """Fixed-noise sentences of the abstract. Amendment R4-A1: the case none is given as a part
    not separated from zero, the EI arm is named, and the intervals over problems are remarked.
    LogEI against EI is given as an advantage, as in the abstract's sentence on inferred noise."""
    lw = A["rules"]["L"]["all10"]
    w = A["rules"]["T"]["eps-PF"]
    tw = w["all10"]
    s_l = A["A2"]["T250"]["groups"]["all10"]
    x = ci(turned(s_l))
    q = A["A5"]["eps-PF"]["all10"]
    if lw == "both":
        s1 = ("With fixed noise, LogEI is ahead of EI under both restart rules "
              f"(advantage {x} against BoTorch's default).")
    elif lw == "as-run only":
        s1 = ("With fixed noise, LogEI leads EI as run, not EI with BoTorch's default restart "
              f"rule (advantage {x}).")
    else:
        s1 = ("With fixed noise and BoTorch's default restart rule, EI is ahead of LogEI "
              f"(LogEI's advantage {x}).")
    diff = [g for g in ("lowd", "highd") if w[g] != tw]
    grp = ""
    if diff and tw != "no lead":
        grp = ", and " + " and ".join(f"{ABS_GROUP[w[g]]} {GROUP_AT[g]}" for g in diff)
    z = [includes_zero(s_l["ci95_problems"]), includes_zero(q["lead"]["ci95_problems"])]
    prob = ("; intervals over problems include zero" if all(z) else
            "; one interval over problems includes zero" if any(z) else "")
    prob10 = (" (" + prob[2:] + ")") if prob else ""
    if tw == "no lead":
        s2 = (f"That arm is not behind eps-PF ({ci(q['lead'])}), so a numerically stable EI has "
              f"no lead to recover (post hoc{prob}).")
    elif tw == "none":
        s2 = (f"That arm trails eps-PF by {ci(q['lead'])}; LogEI recovers a part not "
              f"separated from zero{prob10}{grp} (post hoc).")
    elif tw == "part":
        s2 = (f"That arm trails eps-PF by {ci(q['lead'])}; LogEI recovers part of it{grp}, and "
              f"eps-PF stays ahead of LogEI (post hoc{prob}).")
    else:
        s2 = (f"That arm trails eps-PF by {ci(q['lead'])}; LogEI recovers it{grp}, and the two "
              f"are not separated (post hoc{prob}).")
    return s1 + " " + s2


def seeding_limitation() -> str:
    return ("The restart points of the gradient-based EI arm were not picked by BoTorch's default "
            "rule for EI (Appendix~\\ref{app:methods}). " + SEC + " reports EI with the default "
            "rule, which was run under the gradient-based optimiser with inferred and with fixed "
            "noise, and with no other surrogate setting.")



def seeding_appendix() -> str:
    f = A["A1"]["EIdef_minus_EI_fixed"]["T250"]["groups"]["all10"]
    j = A["A1"]["J4_minus_J3"]["T250"]["groups"]
    lg = A["A2"]["T250"]["groups"]["all10"]
    return ("Round 3 reran EI with the default rule and inferred noise, with that redraw active, "
            "and round 4 reran it with fixed noise. With inferred noise EI's mean log regret is "
            f"lower with the default rule by {N3['seeding.sentence.a'].split('lower by ')[1][:-1]}, "
            f"and LogEI has the higher mean log regret against that arm ({N3['seeding.logei.all10']}). "
            f"With fixed noise EI with the default rule minus EI as run is {ci(f)}, and LogEI "
            f"minus EI with the default rule is {ci(lg)}. Fixing the noise changes the mean log "
            f"regret of EI with the default rule by {ci(j['all10'])} over the ten problems "
            f"({ci(j['lowd'])} at $d\\leq2$, {ci(j['highd'])} at $d\\geq6$). Results for EI under "
            "the gradient-based optimiser are given for each restart rule and are labelled. "
            "Table~\\ref{tab:r3-seeding} gives the problems and the groups.")



def source_statement() -> str:
    """Appendix E: the gradient share of the probe record beside the all-zero share, the
    control, when the all-zero pools occur and where the record is empty."""
    pr = A["A8"]["probe"]
    ei_f = pr["EI"]["fixed"]
    hit = [p for p in TEN if ei_f[p]["all_zero"]["all"] >= 0.005]
    d = max(abs(ei_f[p]["all_zero"]["all"] - ei_f[p]["no_gradient"]["all"]) for p in hit)
    grad = ("Table~\\ref{tab:r4-probe} also gives the share of iterations at which no raw sample "
            "has a non-zero gradient. With fixed noise it differs from the all-zero share by at "
            f"most ${d:.3f}$ on the {num_word(len(hit))} problems where pools are all zero.")
    lg = max(pr["LogEI"][n][p]["no_gradient"]["all"] for n in ("inferred", "fixed") for p in TEN)
    ctl = ("LogEI, the control, has a non-zero gradient at a raw sample in every iteration under "
           "both noise treatments." if lg == 0 else
           f"For LogEI, the control, that share is at most {pct(lg)} under either noise treatment.")
    fb = A["A8"].get("fallback", {})
    early = [p for p in hit if ei_f[p]["all_zero"]["first"] == 0
             and (not fb.get("recorded") or fb["per_problem"][p]["share"]["first"] == 0)]
    when = ""
    if early:
        when = (f" On {' and '.join(early)} neither EI arm has an all-zero pool"
                + (" or a fallback" if fb.get("recorded") else "") + " in its first 50 iterations.")
    rest = [p for p in TEN if p not in hit]
    big = sorted(rest, key=lambda p: -abs(A["A3"]["eps-PF"]["T250"]["per_problem"][p]["diff"]))[:2]
    silent = (f" On the other {num_word(len(rest))} problems no pool is all zero, so the record "
              f"says nothing about the differences there, the largest of which are on {big[0]} "
              f"and {big[1]} (Table~\\ref{{tab:r4-vsei}}).")
    return grad + " " + ctl + when + silent



def cells_sentence() -> str:
    j = A["meta"]["J4"]
    errs = j["failed_attempts_by_error_type"]
    s = (f"Of the 300 cells of EI with the default restart rule and fixed noise {j['n_failed']} "
         "failed")
    if j["n_failed"]:
        s += " (" + "; ".join(f"{p}, {n} of 30 seeds" for p, n in j["failed_by_problem"].items()) + ")"
    s += (f". A further {j['n_cells_with_one_retry']} completed with one or more steps repeated "
          "once")
    if S is not None and j["n_cells_with_one_retry"]:
        rec = S["B2_records"]["per_problem"]
        rep = [(p, r["n_complete_with_a_repeated_step"]) for p, r in rec.items()
               if r["n_complete_with_a_repeated_step"]]
        s += (", all of them on " + ", ".join(f"{p} ({n})" for p, n in rep[:-1])
              + (" and " if len(rep) > 1 else "") + f"{rep[-1][0]} ({rep[-1][1]})")
    s += "."
    if errs:
        if set(errs) == {"ModelFittingError"}:
            s += (" In every failed attempt BoTorch reported that all its attempts to fit the "
                  "model had failed.")
        else:
            s += " The failed attempts were " + ", ".join(
                f"{n} of type \\texttt{{{e}}}" for e, n in errs.items()) + "."
    s += failed_stops()
    if j["n_cells_with_jitter"] == 0:
        s += " GPyTorch added jitter in none of them."
    else:
        s += (f" GPyTorch added jitter to a factorisation in {j['n_cells_with_jitter']} of them, "
              f"at most {sci_tex(j['largest_jitter'])}.")
    return s


def pilot_sentence() -> str:
    ag = PILOT["leading_agreement"]["Branin"]
    kept = PILOT["decision"]["recording"] == "kept"
    s = ("In the pilot, on one Branin cell with a seed that is never analysed, two runs of the "
         f"round-3 class agreed on the first {ag['n_j3a_j3b']} evaluations, and the run with the "
         f"record agreed with them on the first {ag['n_rec_j3a']} and {ag['n_rec_j3b']}.")
    s += (" By the rule of the protocol the record was kept." if kept else
          " By the rule of the protocol the record was dropped, and the cells ran with the "
          "round-3 class unchanged.")
    return s


def a6_sentence() -> str:
    a6 = A["A6"]
    e = a6["ei_pairs"]["their30"]
    d = a6["distance_lowd"]
    c = a6["count40"]
    hi = e["EIdef_fixed"]["ours_higher_problems"]
    lo = e["EIdef_fixed"]["theirs_higher_problems"]
    where_hi = f" ({', '.join(hi)})" if hi else ""
    where_lo = f" ({', '.join(lo)})" if lo else ""
    return ("With fixed noise the median regret of EI with the default rule is more than ten "
            f"times that of their runs 1 to 30 on {e['EIdef_fixed']['ours_higher']} of the 10 "
            f"problems{where_hi} and less than a tenth of it on "
            f"{e['EIdef_fixed']['theirs_higher']}{where_lo}. For EI as run the two counts are "
            f"{e['EI_fixed']['ours_higher']} and {e['EI_fixed']['theirs_higher']} with fixed noise "
            f"and {e['EI_inferred']['ours_higher']} and {e['EI_inferred']['theirs_higher']} with "
            "inferred noise. At $d\\leq2$ the mean absolute per-problem difference in mean log "
            f"regret to their runs is ${d['EIdef_fixed']['mean_abs']:.2f}$ for EI with the "
            f"default rule, against ${d['EI_fixed']['mean_abs']:.2f}$ and "
            f"${d['EI_inferred']['mean_abs']:.2f}$ for EI as run with fixed and with inferred "
            "noise. With EI with the default rule in place of EI as run, the count over the 40 "
            "shared pairs of Section~\\ref{sec:r3} is "
            f"{c['with_EIdef']['S1']['their30']['ours_higher']} with fixed noise and "
            f"{c['with_EIdef']['S0']['their30']['ours_higher']} with inferred noise, against "
            f"{c['round3']['S1']['their30']['ours_higher']} and "
            f"{c['round3']['S0']['their30']['ours_higher']} "
            "(Table~\\ref{tab:r4-eimed}).")



def a7_sentence() -> str:
    m = A["A7"]["with_EIdef_fixed"]
    r = A["A7"]["round3"]["S1"]
    c = m["M3_change_50_minus_250"]

    def n(src, key, x):
        return src[key]["counts_of_10"][x]

    out = ("Table~\\ref{tab:r3-measures} repeats the measures of round 2 with EI with the default "
           "rule as the fixed-noise EI arm. Against that arm eps-RS is at least as effective on "
           f"{n(m, 'M1_ale_250', 'eps-RS')} of 10 problems at $T=250$ and on "
           f"{n(m, 'M2_ale_50', 'eps-RS')} at $T=50$ ({n(r, 'M1_ale_250', 'eps-RS')} and "
           f"{n(r, 'M2_ale_50', 'eps-RS')} against EI as run). For eps-PF the counts are "
           f"{n(m, 'M1_ale_250', 'eps-PF')} and {n(m, 'M2_ale_50', 'eps-PF')} "
           f"({n(r, 'M1_ale_250', 'eps-PF')} and {n(r, 'M2_ale_50', 'eps-PF')}). The advantage at "
           f"$T=50$ minus that at $T=250$ is {ci(c['eps-RS'])} for eps-RS and {ci(c['eps-PF'])} "
           "for eps-PF.")
    if S is not None:
        cnt = S["B3_claims_direction"]["counts_with_EIdef"]
        r3c = S["B3_claims_direction"]["counts_round3"]
        same = ", as with EI as run" if cnt == r3c else f" ({r3c['toward']} and {r3c['away']} with EI as run)"
        out += (f" With that arm {cnt['toward']} of the twelve measures of the count in "
                f"Section~\\ref{{sec:r3}} lie closer to their values on the published runs than "
                f"with inferred noise and {cnt['away']} further{same}.")
    return out + " No status is assigned."


def added_line() -> str:
    return ("A fourth post-hoc round, run after the round-3 build, adds EI with BoTorch's default "
            "restart rule on the fixed-noise surrogate (300 cells). It compares the fixed-noise "
            "arms with that arm and with LogEI and adds the probe record under fixed noise "
            "(Section~\\ref{sec:r3}, Appendices~\\ref{app:prereg}, \\ref{app:methods} and~"
            "\\ref{app:r3}). It replaces the round-3 sentences on LogEI under fixed noise by the "
            "sentences of its rules, and it corrects the description of where the round-3 "
            "hypothesis came from (Appendix~\\ref{app:prereg}). It changes no status, no verdict "
            "and no number of the earlier rounds.")



def _up(x: float) -> str:
    """A bound, rounded up to two decimals."""
    import math

    return f"${math.ceil(x * 100 - 1e-9) / 100:.2f}$"


def crosscheck_sentence() -> str:
    cc = A["crosscheck"]
    n_diff, n_probe = len(cc["rows"]), len(cc["probe_rows"])
    bad = cc["outside_tolerance"]
    head = (f"The analysis recomputed the listed quantities from the cells: {n_diff} differences "
            f"with their intervals, and the shares of {n_probe} problems.")
    if not bad:
        return head + " All agree within the tolerances of the protocol."
    if not cc["outside_only_in_ends_of_the_interval_over_problems"]:
        return (head + f" {len(bad)} of them do not agree within the tolerances of the protocol, "
                f"by at most {_up(cc['largest_interval_end_deviation'])}.")
    n_ends = sum(len(r["outside"]) for r in bad)
    st = cc["monte_carlo_study_of_problem_intervals"]
    rep_dev = max(abs(v) for q in st.values() for v in q["reported_minus_large_B"])
    seen_dev = max(abs(v) for q in st.values() for v in q["seen_minus_large_B"])
    out = (head + " Every point estimate and every end of an interval over seeds agrees within "
           f"the tolerances of the protocol. {num_word(n_ends).capitalize()} ends of intervals over "
           f"the ten problems do not, by at most {_up(cc['largest_interval_end_deviation'])}. The "
           "listed ends came from a separate bootstrap. Against the same intervals from two "
           f"million resamples, the ends reported here differ by at most {_up(rep_dev)} and the "
           f"listed ones by at most {_up(seen_dev)}.")
    for r in cc["rows"]:
        if len(r["seen"]) == 5 and abs(r["seen"][4]) < 0.005 and r["recomputed"][4] > 0.005:
            name = r["quantity"].replace("_minus_", " minus ").replace("EI", "EI as run", 1) \
                if r["quantity"].endswith("_EI") else r["quantity"].replace("_minus_", " minus ")
            out += (f" For {name} the listed interval over problems ended at "
                    f"${r['seen'][4]:+.2f}$ and the one reported here ends at "
                    f"${r['recomputed'][4]:+.2f}$.")
    return out


def _exploit_tail(v: dict) -> str:
    lo, hi = v["ci95"]
    return ("so Exploit is behind that arm" if hi < 0 else "so Exploit is ahead of that arm"
            if lo > 0 else "an interval that includes zero")



def exploit_both() -> str:
    """EI minus Exploit at d <= 2 with fixed noise for both EI arms (round-3 value for EI as
    run, A7 for EI with the default rule), against the round-3 value with inferred noise."""
    m5 = R3["R5"]["measures"]
    a, b = m5["S1"]["M5_exploit_vs_EI"]["lowd"], A["A7"]["with_EIdef_fixed"]["M5_exploit_vs_EI"]["lowd"]
    c = m5["S0"]["M5_exploit_vs_EI"]["lowd"]
    za = ", which includes zero," if includes_zero(a["ci95"]) else ""
    zb = ", which includes zero," if includes_zero(b["ci95"]) else ","
    s1 = ("With fixed noise, EI minus Exploit at $d\\leq2$ (mean log regret, gradient-based; "
          f"negative: Exploit worse) is {ci(a)} for EI as run{za} and {ci(b)} for EI with "
          f"the default restart rule{zb} against {ci(c)} with inferred noise.")
    if za or zb:
        return s1
    zs = [includes_zero(v["ci95"]) for v in (a, b, c)]
    zp = [includes_zero(v["ci95_problems"]) for v in (a, b, c)]
    names = ["the first", "the second", "the third"]
    seeds = ("all three intervals over seeds include zero" if all(zs) else
             "no interval over seeds includes zero" if not any(zs) else
             "of the intervals over seeds only " + " and ".join(n for n, f in zip(names, zs, strict=True) if f)
             + (" includes zero" if sum(zs) == 1 else " include zero"))
    probs = ("over problems all three do" if all(zp) else "over problems none does" if not any(zp)
             else "over problems the two fixed-noise ones do" if zp == [True, True, False]
             else "over problems " + " and ".join(n for n, f in zip(names, zp, strict=True) if f) + " do")
    del probs  # the intervals over problems are in Table 38 and in Section 6.5
    return s1 + " " + seeds[0].upper() + seeds[1:] + "."


def exploit_medians_both() -> str:
    md = R3["R5"]["exploit_detail"]["median_below_EI"]
    n_def = S["B3_exploit_median_below_EIdef"]["n_of_10"] if S is not None else None
    mid = f" and below EI with the default rule on {n_def}" if n_def is not None else ""
    return (f"By median regret Exploit is below EI as run on {md['S1']['n_all10']} of the 10 "
            f"problems with fixed noise{mid}, against {md['S0']['n_all10']} with inferred noise.")


def exploit_default_c() -> str:
    """Section 6.5, after the round-3 sentences on EI minus Exploit, which are for EI as run."""
    m5 = A["A7"]["with_EIdef_fixed"]["M5_exploit_vs_EI"]
    low, allp = m5["lowd"], m5["all10"]
    zs = [includes_zero(allp["ci95"]), includes_zero(low["ci95"])]
    zp = [includes_zero(allp["ci95_problems"]), includes_zero(low["ci95_problems"])]
    seeds = ("both intervals over seeds include zero" if all(zs) else
             "neither interval over seeds includes zero" if not any(zs) else
             "one of the two intervals over seeds includes zero")
    probs = ("both intervals over problems do" if all(zp) else "neither interval over problems does"
             if not any(zp) else "one of the two intervals over problems does")
    n_def = S["B3_exploit_median_below_EIdef"]["n_of_10"] if S is not None else None
    med = (f" By median regret Exploit is below that arm on {n_def} of the 10 problems."
           if n_def is not None else "")
    del med  # the median count is in Appendix H
    del probs  # in Table 38 and Appendix H
    return ("These comparisons are with EI as run. Against EI with BoTorch's default restart "
            f"rule (round 4) the two fixed-noise differences are {ci(allp)} and {ci(low)}, and "
            f"{seeds}.")


def claims_rows() -> str:
    """Amendment R4-A1, A6: the round-3 count of measures leaves out four tabulated rows."""
    if S is None:
        return ""
    t = S["B3_claims_direction"]["terms_as_run"]
    n_away = sum(v == "away" for v in t.values())
    how = ("all four move away from them" if n_away == len(t) else
           f"{num_word(n_away)} of the four move away from them")
    return ("The four rows of Table~\\ref{tab:r3-measures} on the advantage at one budget are "
            f"outside that count; with EI as run {how.replace('from them', 'from the values on their runs')}.")


def gap_ei() -> str:
    """Amendment R4-A1, A6: what the round-3 sentence on the gap does not cover for EI."""
    d = R3["R5"]["distance_to_their30"]
    vals = [d[v]["EI"]["mean_abs"] for v in d] + [A["A6"]["distance_lowd"]["EIdef_fixed"]["mean_abs"]]
    return ("The acquisition optimiser is ours in every variant, and for EI the mean absolute "
            "per-problem difference to their runs at $d\\leq2$ stays between "
            f"${min(vals):.2f}$ and ${max(vals):.2f}$, the default rule with fixed noise included.")


def gap_ei_near() -> str:
    """The value that EI's mean absolute per-problem difference to their runs stays near, for
    the short forms beside the gap sentence (abstract, Section 2, Limitations)."""
    d = R3["R5"]["distance_to_their30"]
    vals = [d[v]["EI"]["mean_abs"] for v in d] + [A["A6"]["distance_lowd"]["EIdef_fixed"]["mean_abs"]]
    one = {f"{v:.1f}" for v in vals}
    assert max(vals) - min(vals) < 0.25, "EI's distance to their runs moves; reword the short forms"
    return f"near ${one.pop()}$" if len(one) == 1 else f"between ${min(vals):.2f}$ and ${max(vals):.2f}$"


def gap_ei_short() -> str:
    d = R3["R5"]["distance_to_their30"]
    vals = [d[v]["EI"]["mean_abs"] for v in d] + [A["A6"]["distance_lowd"]["EIdef_fixed"]["mean_abs"]]
    return ("For EI the mean absolute per-problem difference to those runs at $d\\leq2$ stays "
            f"between ${min(vals):.2f}$ and ${max(vals):.2f}$ ({SEC}).")


def failed_stops() -> str:
    cells = json.load(open(RES / "exp_16_summary.json"))["cells"]
    n = sorted(c["n_evaluated"] for c in cells if c["status"] == "failed")
    if not n:
        return ""
    out = f" The failed cells stopped after between {n[0]} and {n[-1]} evaluations"
    if S is not None:
        r = S["B2_records"]
        out += (f", {r['n_failed_below_median_of_complete']} of the {r['n_failed']} with a regret "
                "below the median final regret of the complete cells of their problem")
    out += ". Nothing is imputed for them, and a paired difference drops their seeds"
    if S is not None and S["B2_records"]["n_failed_with_a_value_at_T50"] == S["B2_records"]["n_failed"]:
        out += ", also at $T=50$, where each of them has a value"
    out += "."
    if S is not None:
        cf = S["B2_failed_cells_carried_forward"]
        w = cf["T250"]
        same = ("no case of the three rules changes, for the ten problems, for either group or at "
                "$T=50$" if cf["words_unchanged"] else "a case of the rules changes")
        out += (" With the regret at the stop carried forward for every failed fixed-noise cell, "
                "which is an upper bound on its regret, LogEI minus EI with the default rule is "
                f"{ci(w['L'])}. The two eps-greedy arms minus that arm are then "
                f"{ci(w['G']['eps-PF'])} (eps-PF) and {ci(w['G']['eps-RS'])} (eps-RS), and {same}.")
    return out


def amendments_sentence() -> str:
    n = sum(r["event"].startswith("Protocol amendment R4-") for r in PROV4["events"])
    if n == 0:
        return "No amendment followed."
    if n == 1:
        return ("One amendment followed, after the results and one reading of the build by two "
                "automated readers. It changes no rule, threshold, outcome word or rule sentence. "
                "It corrects the wording beside the rule sentences, so that the summary sentences "
                "state no more than the intervals support, and it adds Table~\\ref{tab:r4-loo} "
                "and the bound for the failed cells (Appendix~\\ref{app:r3}), which those readers "
                "had computed before it was written (Table~\\ref{tab:r3-timeline}). One check of "
                "the corrected sentences followed. After it the wording was corrected again under "
                "the same amendment, and the remarks on Cosines in Appendix~\\ref{app:r3} were "
                "added; they use values of the analysis outputs of rounds 3 and 4.")
    return (f"{num_word(n).capitalize()} amendments followed after the results; none changes a "
            "rule, threshold, outcome word or rule sentence (Table~\\ref{tab:r3-timeline}).")


def fallback_sentence() -> str:
    fb = A["A8"].get("fallback", {})
    if not fb.get("recorded"):
        return ""
    pp = fb["per_problem"]
    hit = sorted([p for p in TEN if pp[p]["share"]["all"] >= 0.005],
                 key=lambda p: -pp[p]["share"]["all"])
    n_cells = sum(pp[p]["n_cells_with_fallback"] for p in TEN)
    if not hit:
        return (f"With fixed noise, EI with the default rule ended in the fallback in under 1\\% "
                f"of its iterations on every problem ({n_cells} of its cells had one or more; "
                "Table~\\ref{tab:r4-probe}).")
    top = hit[:3]
    lst = _share_list({p: pp[p]["share"]["all"] for p in TEN}, top)
    more = "" if len(hit) <= 3 else f" and in a smaller share on {num_word(len(hit) - 3)} more"
    lasts = [f"{pct(pp[p]['share']['last'])} on {p}" for p in top]
    last = lasts[0] if len(lasts) == 1 else ", ".join(lasts[:-1]) + " and " + lasts[-1]
    return (f"With fixed noise, EI with the default rule ended in the fallback in {lst}{more}. "
            f"In its last 100 iterations the shares are {last} (Table~\\ref{{tab:r4-probe}}).")


def t_asrun_sentence() -> str:
    w = A["rules"]["T_as_run"]["eps-PF"]["all10"]
    q = A["A5_as_run"]["eps-PF"]["all10"]
    w0 = A["rules"]["T"]["eps-PF"]["all10"]
    same = ("the same case" if w == w0 else
            "another case, the one in which " + T_PHRASE[w].format(arm="eps-PF") + ",")
    return ("With EI as run in place of EI with the default rule, the rule on the title question "
            f"gives {same} over the ten problems. There eps-PF leads EI by {ci(q['lead'])}, "
            f"EI minus LogEI is {ci(q['recovered'])}, and LogEI minus eps-PF is "
            f"{ci(q['remaining'])} (Table~\\ref{{tab:r4-rulet}}).")


def stall_sentence_b() -> str:
    """The round-3 sentence with the wording of the review replaced; its number is unchanged."""
    old = N3["stall.sentence.b"]
    key = "For the six rows of the review's table our inferred-noise values agree with it"
    assert old.startswith(key), old
    return "For those six rows our inferred-noise values agree with them" + old[len(key):]


def numbers() -> dict[str, str]:
    N: dict[str, str] = {}
    pr = A["A8"]["probe"]
    for arm in ("EI", "LogEI"):
        for noise in ("inferred", "fixed"):
            for p in TEN:
                for kind in ("all_zero", "no_gradient"):
                    for w in ("all", "first", "last"):
                        N[f"probe.{arm}.{noise}.{p}.{kind}.{w}"] = share(pr[arm][noise][p][kind][w])
    N["stall.sentence.b"] = stall_sentence_b()
    N["added.line"] = added_line()
    N["pilot.sentence"] = pilot_sentence()
    N["cells.n"] = "300"
    cc = A["crosscheck"]
    N["crosscheck.n"] = str(cc["n_checked"])
    N["crosscheck.sentence"] = crosscheck_sentence()
    N["amendments.sentence"] = amendments_sentence()
    for arm in ("eps-PF", "eps-RS", "UCB", "Exploit"):
        for t in ("T250", "T50"):
            for g in GROUPS:
                s = A["A4"][arm][t]["groups"][g]
                N[f"a4.{arm}.{t}.{g}"] = ci(s)
                N[f"a4.{arm}.{t}.{g}.cip"] = cip(s)
    if not HAS_J4:
        return N
    L = rule_l()
    N.update({"l.word": L["word"], "l.sentence": L["sentence"], "l.problems": L["problems"],
              "l.keep": L["keep"], "l.short": L["short"], "l.discussion": L["discussion"],
              "l.scope": L["scope"], "l.early": L["early"], "l.limitation": L["limitation"],
              "l.block": f"{L['sentence']} {L['problems']} {L['keep']} {L['scope']}"})
    for arm in EPS:
        gk = rule_g(arm)
        N[f"g.{arm}.word"] = gk["word"]
        N[f"g.{arm}.sentence"] = gk["sentence"]
        N[f"g.{arm}.word.early"] = A["rules"]["G"][arm]["T50"]["all10"]
    N["g.problems"] = g_problems()
    N["g.block"] = f"{N['g.eps-PF.sentence']} {N['g.eps-RS.sentence']} {N['g.problems']}"
    N["g.early"] = g_early()
    for arm in EPS:
        for g in GROUPS:
            N[f"t.{arm}.{g}.word"] = A["rules"]["T"][arm][g]
            N[f"t.{arm}.{g}.word.asrun"] = A["rules"]["T_as_run"][arm][g]
    N["t.word"] = A["rules"]["T"]["eps-PF"]["all10"]
    N["t.sentence"] = t_sentence("eps-PF")
    N["t.problems"] = t_problems()
    N["t.groups"] = t_groups()
    N["t.rs"] = t_rs()
    N["t.rs.full"] = t_rs_full()
    N["t.lead"], N["t.none"] = t_none()
    N["t.loo"], N["t.loo.appendix"], N["cosines.note"] = t_loo()
    N["t.closing"] = ("These are post-hoc descriptions of gradient-based arms on ten problems. "
                      "They are not a test of H1, and the three pre-registered verdicts stand.")
    N["t.block"] = " ".join(x for x in (N["t.lead"], N["t.sentence"], N["t.none"], N["t.problems"],
                                        N["t.groups"], N["t.rs"], N["t.loo"]) if x)
    N["t.short"] = t_short()
    N["a1.sentence"] = a1_sentence()
    N["a8.block"] = a8_block()
    N["a8.source"] = source_statement()
    N["abstract.fixed"] = abstract_fixed()
    N["seeding.limitation"] = seeding_limitation()
    N["seeding.appendix"] = seeding_appendix()
    N["cells.sentence"] = cells_sentence()
    N["a6.sentence"] = a6_sentence()
    N["a7.sentence"] = a7_sentence()
    N["t.asrun.sentence"] = t_asrun_sentence()
    N["exploit.both"] = exploit_both()
    N["exploit.medians.both"] = exploit_medians_both()
    N["exploit.default.c"] = exploit_default_c()
    N["claims.rows"] = claims_rows()
    N["gap.ei"] = gap_ei()
    N["gap.ei.short"] = gap_ei_short()
    near = gap_ei_near()
    N["gap.ei.clause"] = f"For EI the mean absolute per-problem gap in log regret stays {near} ({SEC})."
    N["gap.ei.paren"] = f"(for EI the mean absolute gap stays {near})"
    N["abstract.gapei"] = "EI's mean absolute gap stays."
    N["fallback.sentence"] = fallback_sentence()
    j = A["meta"]["J4"]
    N["cells.failed"] = str(j["n_failed"])
    N["cells.complete"] = str(j["n_complete"])
    ml = A["mean_log_regret"]
    for noise in ("inferred", "fixed"):
        for g in GROUPS:
            N[f"meanlog.{noise}.EIdef.{g}"] = pm(ml[noise]["EIdef"][g])
    for g in GROUPS:
        N[f"a1.fixed.{g}"] = ci(A["A1"]["EIdef_minus_EI_fixed"]["T250"]["groups"][g])
        N[f"a1.fixed.early.{g}"] = ci(A["A1"]["EIdef_minus_EI_fixed"]["T50"]["groups"][g])
        N[f"a1.noise.{g}"] = ci(A["A1"]["J4_minus_J3"]["T250"]["groups"][g])
        N[f"a2.{g}"] = ci(A["A2"]["T250"]["groups"][g])
        N[f"a2.{g}.cip"] = cip(A["A2"]["T250"]["groups"][g])
        N[f"l.word.{g}"] = A["rules"]["L"][g]
        for arm in ("eps-PF", "eps-RS", "UCB", "Exploit"):
            for t in ("T250", "T50"):
                N[f"a3.{arm}.{t}.{g}"] = ci(A["A3"][arm][t]["groups"][g])
                N[f"a3.{arm}.{t}.{g}.cip"] = cip(A["A3"][arm][t]["groups"][g])
        for arm in EPS:
            for k in ("lead", "recovered", "remaining"):
                N[f"t.{arm}.{g}.{k}"] = ci(A["A5"][arm][g][k])
                N[f"t.{arm}.{g}.{k}.cip"] = cip(A["A5"][arm][g][k])
            N[f"g.{arm}.word.{g}"] = A["rules"]["G"][arm]["T250"][g]
    fb = A["A8"].get("fallback", {})
    N["fallback.recorded"] = "yes" if fb.get("recorded") else "no"
    if fb.get("recorded"):
        for p in TEN:
            for w in ("all", "first", "last"):
                N[f"fallback.{p}.{w}"] = share(fb["per_problem"][p]["share"][w])
    return N


def write_numbers(N: dict[str, str]) -> None:
    lines = ["% Generated by make_assets_r4.py from results/exp_16_analysis.json. Do not edit.",
             "\\makeatletter",
             "\\newcommand{\\rfour}[1]{\\ifcsname rfour@#1\\endcsname\\csname rfour@#1"
             "\\endcsname\\else\\errmessage{undefined round-4 number: #1}\\fi}"]
    for k in sorted(N):
        lines.append(f"\\expandafter\\def\\csname rfour@{k}\\endcsname{{{N[k]}}}")
    lines += ["\\makeatother", ""]
    (FIG / "r4_numbers.tex").write_text("\n".join(lines))
    (FIG / "r4_numbers.json").write_text(json.dumps(N, indent=1, sort_keys=True))


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------
def group_rows(cols: list[dict], first: str = "") -> list[str]:
    """Rows for the three groups: the seed interval, and below it the interval over problems.
    ``cols`` is a list of {group: summary}."""
    lines = []
    for g in GROUPS:
        lines.append(f"{GROUP_TEX[g]}{first} & " + " & ".join(ci(c[g]) for c in cols) + " \\\\")
        lines.append(" & " + " & ".join("\\phantom{$+0.00$} " + cip(c[g]) for c in cols) + " \\\\")
    return lines


def diff_table(label: str, caption: str, heads: list, cols: list[dict],
               size: str = "\\scriptsize") -> str:
    """Per-problem and group table of paired differences. ``cols`` is a list of contrasts with
    ``per_problem`` and ``groups``; ``heads`` holds two header lines per column. The note on the
    pairs is appended to the caption."""
    lines = ["\\begin{table}[t]", "\\centering",
             f"\\caption{{{caption} {GROUP_NOTE} {pairs_note(cols)} Post hoc.}}",
             f"\\label{{{label}}}",
             size, "\\setlength{\\tabcolsep}{4pt}",
             "\\begin{tabular}{l" + "l" * len(cols) + "}", "\\toprule",
             " & " + " & ".join(h[0] for h in heads) + " \\\\",
             "Problem or group & " + " & ".join(h[1] for h in heads) + " \\\\", "\\midrule"]
    for p in TEN:
        lines.append(f"{p} & " + " & ".join(ci(c["per_problem"][p]) for c in cols) + " \\\\")
    lines.append("\\midrule")
    lines += group_rows([c["groups"] for c in cols])
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


GROUP_NOTE = ("Problem rows give the 95\\% interval over seeds. Group rows give the interval over "
              "seeds and, on the line below, the interval over problems. Negative values favour "
              "the first-named arm.")


def _and(items: list) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def pairs_note(cols: list) -> str:
    """Protocol, shared definitions: the number of pairs is printed wherever it is below 30."""
    per = [{q: c["per_problem"][q]["n_pairs"][0] for q in TEN if c["per_problem"][q]["n_pairs"][0] < 30}
           for c in cols]
    if not any(per):
        return "Every difference uses 30 pairs per problem."
    groups: dict = {}
    for i, d in enumerate(per, 1):
        groups.setdefault(_and([f"{q} {n}" for q, n in d.items()]) if d else "", []).append(i)
    head = "A seed whose cell failed in either arm is dropped from the pair."
    if len(groups) == 1:
        return f"{head} That leaves fewer than 30 pairs on {next(iter(groups))}."
    parts = []
    for key, idx in groups.items():
        which = f"column {idx[0]}" if len(idx) == 1 else "columns " + _and([str(i) for i in idx])
        parts.append(f"{which}: {key if key else '30 throughout'}")
    return f"{head} Pairs where fewer than 30, by {'; '.join(parts)}."


def tab_arms() -> str:
    ml = A["mean_log_regret"]
    rows = ["eps-PF", "eps-RS", "UCB", "LogEI", "EIdef", "EI", "Exploit"]
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Mean log regret (natural logarithm) at $T=250$ by arm under the "
             "gradient-based optimiser, with inferred and with fixed noise. Lower is better. EI "
             "(as run) picks its restart points by the rule of the earlier sections, EI (default "
             "rule) by BoTorch's default rule for EI (Appendix~\\ref{app:methods}); its row is "
             "from round 3 with inferred noise and from round 4 with fixed noise. The other rows "
             "repeat Table~\\ref{tab:r3-meanlog}. Means are unpaired and use the complete cells "
             "of each column (failed cells: Appendix~\\ref{app:r3}). Post hoc.}",
             "\\label{tab:r4-arms}", "\\footnotesize", "\\setlength{\\tabcolsep}{5pt}",
             "\\begin{tabular}{lrrr@{\\hskip 14pt}rrr}", "\\toprule",
             " & \\multicolumn{3}{c}{Inferred noise} & \\multicolumn{3}{c}{Fixed noise} \\\\",
             "Arm & All 10 & $d\\leq2$ & $d\\geq6$ & All 10 & $d\\leq2$ & $d\\geq6$ \\\\",
             "\\midrule"]
    for arm in rows:
        cells = [pm(ml[n][arm][g]) for n in ("inferred", "fixed") for g in GROUPS]
        lines.append(f"{ARM_TEX_TABLE[arm]} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def tab_main() -> str:
    """Table 4 of the round-3 build with one added column: EI (default rule), fixed noise."""
    variants = ["S0", "S1"] + (["S2"] if m3.HAS_S2 else []) + ["their30"]
    head = {"S0": "inferred", "S1": "fixed", "S2": "their settings", "their30": "their runs"}
    k = len(variants)
    s2 = (" Their settings: the surrogate settings of their released code "
          "(Appendix~\\ref{app:r3})." if m3.HAS_S2 else "")
    ei_heads = []
    for v in variants:
        ei_heads.append(head[v])
        if v == "S1":
            ei_heads.append("fixed$^{\\dagger}$")
    fails = _failed_list(("Exploit", "EI", "EIdef"))
    fail_note = (f" Failed cells, as seeds of 30: {fails}." if fails else " No cell failed.")
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Median regret at $T=250$ on the six problems with $d\\leq2$, "
             "gradient-based optimiser. Inferred: the surrogate of the earlier sections, which "
             f"infers the noise. Fixed: the same surrogate with the noise variance {m3.FIXED} in "
             f"raw units.{s2} Their runs: the published runs 1 to 30 of De~Ath et al., which "
             "share the initial designs of our 30 seeds. $\\dagger$: EI with BoTorch's "
             "default restart rule and fixed noise (round 4); the other EI columns use the rule "
             "that was run. Regret definition and reference optimum are ours. Each entry uses "
             f"the complete cells of its column.{fail_note} Post hoc, rounds 3 and 4.}}",
             "\\label{tab:r3-main}", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
             "\\begin{tabular}{l" + "r" * k + "@{\\hskip 10pt}" + "r" * (k + 1) + "}", "\\toprule",
             f" & \\multicolumn{{{k}}}{{c}}{{Exploit}} & \\multicolumn{{{k + 1}}}{{c}}{{EI}} \\\\",
             "Problem & " + " & ".join(head[v] for v in variants) + " & "
             + " & ".join(ei_heads) + " \\\\", "\\midrule"]
    for p in LOWD:
        cells = [m3.med(p, "Exploit", v) for v in variants]
        for v in variants:
            cells.append(m3.med(p, "EI", v))
            if v == "S1":
                cells.append(sci_tex(A["A6"]["medians"][p]["EIdef_fixed"]["median"]))
        lines.append(f"{p} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def tab_timeline() -> str:
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Event order of rounds 3 and 4, from the git history of the author's "
             "working repository, in days relative to the Phase-3 freeze $F$ as in "
             "Table~\\ref{tab:timeline}. Rows are in commit order. The receipts of a job and "
             "the analysis output that first includes it can share one commit; a job enters "
             "the analysis only with a passed receipt.}",
             "\\label{tab:r3-timeline}", "\\footnotesize",
             "\\begin{tabular}{p{5.6cm}llp{5.4cm}}", "\\toprule",
             "Event & Commit & Day & Data in existence / analyses visible \\\\", "\\midrule"]
    old, new = "the reviewer's table", "the six stall-diagnostic rows"
    n_old = 0
    for r in PROV3["events"]:
        state = r["state"]
        n_old += state.count(old)
        lines.append(f"{r['event']} & \\texttt{{{r['commit']}}} & $F{{+}}{r['day']}$ & "
                     f"{state.replace(old, new)} \\\\")
    assert n_old == 1, "the round-3 event table no longer holds the phrase to replace"
    lines.append("\\midrule")
    for r in PROV4["events"]:
        lines.append(f"{r['event']} & \\texttt{{{r['commit']}}} & $F{{+}}{r['day']}$ & "
                     f"{r['state']} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def tab_seeding() -> str:
    """The restart-rule table of round 3 with the fixed-noise columns of round 4."""
    j = R3["J3"]
    f1 = A["A1"]["EIdef_minus_EI_fixed"]["T250"]
    f2 = A["A2"]["T250"]
    c1 = {"per_problem": {q: j["per_problem"][q]["EIdefault_minus_EI"] for q in TEN}}
    c2 = {"per_problem": {q: j["per_problem"][q]["LogEI_minus_EIdefault"] for q in TEN}}
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{EI with BoTorch's default restart rule "
             "(\\texttt{initialize\\_q\\_batch\\_nonneg}) against EI as run in the earlier "
             "sections (\\texttt{initialize\\_q\\_batch}), and LogEI as run against EI with "
             "the default rule, in mean log regret at $T=250$, gradient-based optimiser, "
             "paired by seed. Inferred noise: round 3, default surrogate. Fixed noise: round 4. "
             f"{GROUP_NOTE} {pairs_note([c1, c2, f1, f2])} Post hoc.}}",
             "\\label{tab:r3-seeding}", "\\scriptsize", "\\setlength{\\tabcolsep}{4pt}",
             "\\begin{tabular}{lllll}", "\\toprule",
             " & \\multicolumn{2}{c}{Inferred noise} & \\multicolumn{2}{c}{Fixed noise} \\\\",
             " & EI (default rule) & LogEI minus & EI (default rule) & LogEI minus \\\\",
             "Problem or group & minus EI (as run) & EI (default rule) & minus EI (as run) & "
             "EI (default rule) \\\\", "\\midrule"]
    for p in TEN:
        cols = [c1["per_problem"][p], c2["per_problem"][p], f1["per_problem"][p], f2["per_problem"][p]]
        lines.append(f"{p} & " + " & ".join(ci(c) for c in cols) + " \\\\")
    lines.append("\\midrule")
    lines += group_rows([j["EIdefault_minus_EI"], j["LogEI_minus_EIdefault"], f1["groups"],
                         f2["groups"]])
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def tab_probe() -> str:
    pr = A["A8"]["probe"]
    fb = A["A8"].get("fallback", {})
    rec = bool(fb.get("recorded"))
    cap_fb = (" Fallback: the share of iterations of EI with BoTorch's default restart rule and "
              "fixed noise at which the initialiser found no positive raw sample after its "
              "redraws (round 4)." if rec else "")
    less = []
    for label, src in (("EI as run with fixed noise", pr["EI"]["fixed"]),
                       ("LogEI with fixed noise", pr["LogEI"]["fixed"]),
                       ("EI with the default rule", fb.get("per_problem", {}) if rec else {})):
        d = [f"{q} {src[q]['n_cells']}" for q in TEN if q in src and src[q]["n_cells"] < 30]
        if d:
            less.append(f"{label}: {_and(d)}")
    cells = (" Failed cells are left out, which leaves fewer than 30 cells for "
             + "; ".join(less) + "." if less else "")
    ncol = 9 + (3 if rec else 0)
    head2 = ("Problem & inferred & fixed & first 50 & last 100 & inferred & fixed & inferred & "
             "fixed" + (" & all & first 50 & last 100" if rec else "") + " \\\\")
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{The probe record with inferred and with fixed noise, gradient-based "
             "optimiser. All zero: the share of iterations at which EI is exactly zero at all 64 "
             "raw samples of the EI arm as run, over the whole run and, with fixed noise, over "
             "the first 50 and the last 100 iterations. No gradient: the share of iterations at "
             "which no raw sample has a non-zero gradient, for EI as run and for LogEI, the "
             f"control.{cap_fb} Shares pool the iterations of the complete cells of the 30 "
             f"seeds.{cells} Inferred noise: the cells of the earlier sections. Post hoc.}}",
             "\\label{tab:r4-probe}", "\\scriptsize", "\\setlength{\\tabcolsep}{4pt}",
             "\\begin{tabular}{l" + "r" * (ncol - 1) + "}", "\\toprule",
             " & \\multicolumn{4}{c}{EI as run, all zero} & \\multicolumn{2}{c}{EI as run, no "
             "gradient} & \\multicolumn{2}{c}{LogEI, no gradient}"
             + (" & \\multicolumn{3}{c}{EI (default rule), fallback}" if rec else "") + " \\\\",
             head2, "\\midrule"]
    for p in TEN:
        e, lg = pr["EI"], pr["LogEI"]
        row = [share(e["inferred"][p]["all_zero"]["all"]), share(e["fixed"][p]["all_zero"]["all"]),
               share(e["fixed"][p]["all_zero"]["first"]), share(e["fixed"][p]["all_zero"]["last"]),
               share(e["inferred"][p]["no_gradient"]["all"]),
               share(e["fixed"][p]["no_gradient"]["all"]),
               share(lg["inferred"][p]["no_gradient"]["all"]),
               share(lg["fixed"][p]["no_gradient"]["all"])]
        if rec:
            row += [share(fb["per_problem"][p]["share"][w]) for w in ("all", "first", "last")]
        lines.append(f"{p} & " + " & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def tab_vsei_a() -> str:
    cap = ("Round 4: LogEI, eps-PF and eps-RS, each minus EI with BoTorch's default restart "
           "rule, in mean log regret at $T=250$ with fixed noise, gradient-based optimiser, "
           "paired by seed. These are the differences of rules L and G.")
    return diff_table("tab:r4-vsei", cap, [("LogEI minus", "EI (default rule)"),
                                           ("eps-PF minus", "EI (default rule)"),
                                           ("eps-RS minus", "EI (default rule)")],
                      [A["A2"]["T250"], A["A3"]["eps-PF"]["T250"], A["A3"]["eps-RS"]["T250"]])


def tab_vsei_b() -> str:
    cap = ("Round 4: differences in mean log regret at $T=250$, gradient-based optimiser, "
           "paired by seed. The first two columns give UCB ($\\beta=2$) and Exploit, each minus "
           "EI with BoTorch's default restart rule, and the third gives that arm minus EI as "
           "run, all with fixed noise. The last column is the effect of fixing the noise on EI "
           "with the default rule, the cells of round 4 against those of round 3.")
    return diff_table("tab:r4-vsei-b", cap,
                      [("UCB minus", "EI (default rule)"), ("Exploit minus", "EI (default rule)"),
                       ("EI (default rule)", "minus EI (as run)"),
                       ("EI (default rule):", "fixed minus inferred")],
                      [A["A3"]["UCB"]["T250"], A["A3"]["Exploit"]["T250"],
                       A["A1"]["EIdef_minus_EI_fixed"]["T250"], A["A1"]["J4_minus_J3"]["T250"]])


def tab_vslogei(t: str) -> str:
    when = "$T=250$" if t == "T250" else "$T=50$"
    label = "tab:r4-vslogei" if t == "T250" else "tab:r4-vslogei-early"
    cap = (f"Round 4: eps-PF, eps-RS, UCB ($\\beta=2$) and Exploit, each minus LogEI, in mean log "
           f"regret at {when} with fixed noise, gradient-based optimiser, paired by seed. All "
           "cells are those of round 3.")
    return diff_table(label, cap, [("eps-PF", "minus LogEI"), ("eps-RS", "minus LogEI"),
                                   ("UCB", "minus LogEI"), ("Exploit", "minus LogEI")],
                      [A["A4"][a][t] for a in ("eps-PF", "eps-RS", "UCB", "Exploit")])


EARLY_NOTE = ("Every failed cell has a value at $T=50$; the pairing rule drops its seed here as "
              "well.")


def tab_early_a() -> str:
    cap = ("Round 4, $T=50$: eps-PF, eps-RS, UCB ($\\beta=2$) and Exploit, each minus EI with "
           "BoTorch's default restart rule, in mean log regret with fixed noise, gradient-based "
           f"optimiser, paired by seed. {EARLY_NOTE}")
    return diff_table("tab:r4-early", cap,
                      [("eps-PF minus", "EI (default rule)"), ("eps-RS minus", "EI (default rule)"),
                       ("UCB minus", "EI (default rule)"), ("Exploit minus", "EI (default rule)")],
                      [A["A3"][a]["T50"] for a in ("eps-PF", "eps-RS", "UCB", "Exploit")])


def tab_early_b() -> str:
    inf50 = A["A1"]["EIdef_minus_EI_inferred_T50"]
    cap = ("Round 4, $T=50$: differences in mean log regret, gradient-based optimiser, paired "
           "by seed. The first two columns give EI with BoTorch's default restart rule minus EI "
           "as run, with fixed and with inferred noise. The third gives LogEI minus EI with the "
           "default rule with fixed noise, and the last the effect of fixing the noise on EI "
           f"with the default rule. {EARLY_NOTE}")
    return diff_table("tab:r4-early-b", cap,
                      [("EI (default rule) minus", "EI (as run), fixed noise"),
                       ("EI (default rule) minus", "EI (as run), inferred noise"),
                       ("LogEI minus EI", "(default rule), fixed noise"),
                       ("EI (default rule):", "fixed minus inferred")],
                      [A["A1"]["EIdef_minus_EI_fixed"]["T50"], inf50, A["A2"]["T50"],
                       A["A1"]["J4_minus_J3"]["T50"]])


def tab_rulet() -> str:
    def seeds(form: str) -> str:
        n = dict(zip(TEN, A[form]["eps-PF"]["all10"]["n_common_seeds"], strict=True))
        d = [f"{q} {v}" for q, v in n.items() if v < 30]
        return _and(d) if d else "30 throughout"

    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Round 4: the three quantities of the rule on the title question, in mean "
             "log regret at $T=250$ with fixed noise, gradient-based optimiser. Lead: EI minus "
             "the eps-greedy arm. Recovered: EI minus LogEI. Remaining: LogEI minus the "
             "eps-greedy arm. Each row uses the seeds complete in all three arms, so the lead is "
             "the sum of the other two. Default rule: EI with BoTorch's default restart rule. "
             "As run: EI with the rule of the earlier sections. Seeds per problem where fewer "
             f"than 30: {seeds('A5')} with the default rule, {seeds('A5_as_run')} as run. Each "
             "entry has the interval over seeds and, on the line below, the interval over "
             "problems. The case is decided on the intervals over seeds: no lead if the "
             "eps-greedy arm is not ahead of EI; none if it is ahead and LogEI is not; part if "
             "both are ahead and the remainder lies above zero; all otherwise. None means that "
             "the recovered part is not separated from zero. Entries can differ in the second "
             "decimal from Tables~\\ref{tab:r4-vsei} and~\\ref{tab:r3-measures}, which use the "
             "pairs of two arms and resamples of their own. Post hoc.}",
             "\\label{tab:r4-rulet}", "\\scriptsize", "\\setlength{\\tabcolsep}{4pt}",
             "\\begin{tabular}{llllll}", "\\toprule",
             "EI arm, eps-greedy arm & Group & Lead & Recovered & Remaining & Case \\\\",
             "\\midrule"]
    for form, rules_key, ei in (("A5", "T", "default rule"), ("A5_as_run", "T_as_run", "as run")):
        for arm in EPS:
            for g in GROUPS:
                q = A[form][arm][g]
                word = A["rules"][rules_key][arm][g]
                lines.append(f"{ei}, {arm} & {GROUP_TEX[g]} & {ci(q['lead'])} & "
                             f"{ci(q['recovered'])} & {ci(q['remaining'])} & {word} \\\\")
                lines.append(" & & " + " & ".join("\\phantom{$+0.00$} " + cip(q[k])
                                                  for k in ("lead", "recovered", "remaining"))
                             + " & \\\\")
        if form == "A5":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def tab_loo() -> str:
    """Amendment R4-A1, B1: the quantities of rules L, G and T with one problem left out."""
    L = S["B1_leave_one_out"]
    per = L["per_left_out_problem"]

    def words(q, key):
        a, b = q[key]["eps-PF"]["word"], q[key]["eps-RS"]["word"]
        return a if a == b else f"{a}; {b}"

    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Round 4, added after the results: the quantities of rules L, G and T over "
             "nine problems, with each problem left out in turn, in mean log regret at $T=250$ "
             "with fixed noise, gradient-based optimiser, paired by seed, with the interval over "
             "seeds. EI is EI with BoTorch's default restart rule. Recovered is EI minus LogEI on "
             "the seeds complete in EI, LogEI and eps-PF. The case columns give the case each "
             "rule would have on those nine problems; where eps-PF and eps-RS differ, both are "
             "given in that order. The last row repeats the ten problems. The words of the rules "
             "are those of the ten problems. Post hoc.}",
             "\\label{tab:r4-loo}", "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
             "\\begin{tabular}{lllllll}", "\\toprule",
             " & LogEI minus & & eps-PF minus & & Recovered & \\\\",
             "Left out & EI & Rule L & EI & Rule G & (eps-PF) & Rule T \\\\", "\\midrule"]
    for p in TEN:
        q = per[p]
        lines.append(f"{p} & {ci(q['L'])} & {q['L']['word']} & {ci(q['G']['eps-PF'])} & "
                     f"{words(q, 'G')} & {ci(q['T']['eps-PF']['recovered'])} & {words(q, 'T')} \\\\")
    lines.append("\\midrule")
    r = A["rules"]
    wg = (r["G"]["eps-PF"]["T250"]["all10"], r["G"]["eps-RS"]["T250"]["all10"])
    wt = (r["T"]["eps-PF"]["all10"], r["T"]["eps-RS"]["all10"])
    lines.append(f"none & {ci(A['A2']['T250']['groups']['all10'])} & {r['L']['all10']} & "
                 f"{ci(A['A3']['eps-PF']['T250']['groups']['all10'])} & "
                 f"{wg[0] if wg[0] == wg[1] else '; '.join(wg)} & "
                 f"{ci(A['A5']['eps-PF']['all10']['recovered'])} & "
                 f"{wt[0] if wt[0] == wt[1] else '; '.join(wt)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def tab_eimed() -> str:
    a6 = A["A6"]

    def far(p: str) -> str:
        e = a6["ei_pairs"]["their30"]["EIdef_fixed"]
        return ("above" if p in e["ours_higher_problems"] else
                "below" if p in e["theirs_higher_problems"] else "")

    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Round 4: median regret of EI at $T=250$ on the ten problems under the "
             "gradient-based optimiser, with each restart rule and noise treatment, beside "
             "their published runs 1 to 30 and all 51. Default rule: BoTorch's default restart "
             "rule for EI (round 3 with inferred noise, round 4 with fixed noise). The last "
             "column says where the median of EI with the default rule and fixed noise is more "
             "than ten times that of their runs 1 to 30 (above) or less than a tenth of it "
             f"(below). One regret definition and reference optimum, ours. {failed_note()} "
             "Each entry uses the complete cells of its column. Post hoc.}",
             "\\label{tab:r4-eimed}", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
             "\\begin{tabular}{lrrrrrrl}", "\\toprule",
             " & \\multicolumn{2}{c}{Inferred noise} & \\multicolumn{2}{c}{Fixed noise} & "
             "\\multicolumn{2}{c}{Their runs} & \\\\",
             "Problem & as run & default rule & as run & default rule & 1--30 & all 51 & "
             "Factor of ten \\\\", "\\midrule"]
    for p in TEN:
        m = a6["medians"][p]
        cells = [sci_tex(m[k]["median"]) for k in ("EI_inferred", "EIdef_inferred", "EI_fixed",
                                                    "EIdef_fixed", "their30", "their51")]
        lines.append(f"{p} & " + " & ".join(cells) + f" & {far(p)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def _measure_pairs() -> str:
    """Pairs of the eps-greedy arms with each fixed-noise EI arm where fewer than 30."""
    out = []
    for label, src in (("EI as run", R3["R5"]["measures"]["S1"]),
                       ("EI with the default rule", A["A7"]["with_EIdef_fixed"])):
        n = dict(zip(TEN, src["M3_terms"]["eps-PF"]["T250"]["n_pairs"], strict=True))
        d = [f"{q} {v}" for q, v in n.items() if v < 30]
        if d:
            out.append(f"{_and(d)} with {label}")
    return (", which leaves fewer than 30 pairs on " + "; ".join(out)) if out else ""


def tab_measures() -> str:
    """The measures table of round 3 with one added column (EI with the default rule as the
    fixed-noise EI arm) and the two terms of the budget measure as added rows."""
    ms, items = R3["R5"]["measures"], m3.FR["claims"]["items"]
    new = A["A7"]["with_EIdef_fixed"]
    cols = ("S0", "S1", "their30")

    def row(label, key, fmt, fmt_new):
        it = items[key]
        return (f"{label} & {fmt('S0')} & {fmt('S1')} & {fmt_new()} & {fmt('their30')} & "
                f"{m3.DIRECTION[it['direction']]} \\\\")

    def second(get, get_new):
        ph = "\\phantom{$+0.00$} "
        return (f" & {ph}{cip(get('S0'))} & {ph}{cip(get('S1'))} & {ph}{cip(get_new())} & "
                f"{ph}{cip(get('their30'))} & \\\\")

    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{The measures of round 2 in their gradient-based form, with "
             "inferred and with fixed noise, beside the same quantity on their published runs 1 "
             "to 30. The column fixed noise, EI (default rule) is from round 4: the same "
             "measures with EI with BoTorch's default restart rule as the fixed-noise EI arm. "
             "The other columns are those of round 3, in which EI is the arm as run. "
             "Counts are problems of 10. The relation at least as effective uses the "
             "test of round 2 with one Holm family in every column, the two eps-greedy arms "
             "against EI. The counts on their runs can therefore differ from "
             "Table~\\ref{tab:r2-baseline}, whose family includes their UCB. Differences carry "
             "the interval that resamples seeds and, on the line below, the interval that "
             "resamples problems. The intervals on their runs are drawn anew here and can "
             "differ in the second decimal from Table~\\ref{tab:r2-baseline}. The last column "
             "says whether the fixed-noise point value with EI as run lies closer to the one on "
             "their runs (toward), further from it (away) or at the same distance. The arm "
             "eps-PF is the gradient-side arm here and eFront in their runs. The four rows on "
             "the advantage at one budget are outside the count of twelve measures in "
             "Section~\\ref{sec:r3}. A seed whose fixed-noise cell failed in either arm is "
             f"dropped from the pair{_measure_pairs()}. The intervals of the round-4 column are "
             "drawn anew and can differ in the second decimal from "
             "Tables~\\ref{tab:r4-vsei} to~\\ref{tab:r4-early}. No status is assigned. Post "
             "hoc.}",
             "\\label{tab:r3-measures}", "\\scriptsize", "\\setlength{\\tabcolsep}{2.5pt}",
             "\\begin{tabular}{p{3.8cm}lllll}", "\\toprule",
             " & & & Fixed noise, & & \\\\",
             "Measure & Inferred noise & Fixed noise & EI (default rule) & Their runs & Moves "
             "\\\\", "\\midrule"]
    for x in ("eps-RS", "eps-PF"):
        lines.append(row(f"{x} at least as effective as EI, $T=250$", f"M1.{x}",
                         lambda v, x=x: str(ms[v]["M1_ale_250"]["counts_of_10"][x]),
                         lambda x=x: str(new["M1_ale_250"]["counts_of_10"][x])))
        lines.append(row(f"{x} at least as effective as EI, $T=50$", f"M2.{x}",
                         lambda v, x=x: str(ms[v]["M2_ale_50"]["counts_of_10"][x]),
                         lambda x=x: str(new["M2_ale_50"]["counts_of_10"][x])))
        lines.append(row(f"{x}: advantage over EI at $T=50$ minus at $T=250$", f"M3.{x}",
                         lambda v, x=x: ci(ms[v]["M3_change_50_minus_250"][x]),
                         lambda x=x: ci(new["M3_change_50_minus_250"][x])))
        lines.append(second(lambda v, x=x: ms[v]["M3_change_50_minus_250"][x],
                            lambda x=x: new["M3_change_50_minus_250"][x]))
        for t, when in (("T50", "$T=50$"), ("T250", "$T=250$")):
            move = (m3.DIRECTION[S["B3_claims_direction"]["terms_as_run"][f"TERM.{x}.{t}"]]
                    if S is not None else "")
            lines.append(f"{x}: advantage over EI at {when} & "
                         + " & ".join([ci(ms["S0"]["M3_terms"][x][t]), ci(ms["S1"]["M3_terms"][x][t]),
                                       ci(new["M3_terms"][x][t]),
                                       ci(ms["their30"]["M3_terms"][x][t])]) + f" & {move} \\\\")
            ph = "\\phantom{$+0.00$} "
            lines.append(" & " + " & ".join(ph + cip(v) for v in (
                ms["S0"]["M3_terms"][x][t], ms["S1"]["M3_terms"][x][t], new["M3_terms"][x][t],
                ms["their30"]["M3_terms"][x][t])) + " & \\\\")
        lines.append(row(f"{x}: EI has the higher median at $T=50$", f"M4.{x}.a",
                         lambda v, x=x: str(ms[v]["M4_s1_counts"][x]["n_a_of_10"]),
                         lambda x=x: str(new["M4_s1_counts"][x]["n_a_of_10"])))
        lines.append(row(f"{x}: EI's ratio to the arm shrinks by $T=250$", f"M4.{x}.b",
                         lambda v, x=x: str(ms[v]["M4_s1_counts"][x]["n_b_of_10"]),
                         lambda x=x: str(new["M4_s1_counts"][x]["n_b_of_10"])))
    for grp in ("lowd", "highd"):
        lines.append(row(f"EI minus Exploit, {GROUP_TEX[grp]} (negative: Exploit worse)",
                         f"M5.{grp}", lambda v, grp=grp: ci(ms[v]["M5_exploit_vs_EI"][grp]),
                         lambda grp=grp: ci(new["M5_exploit_vs_EI"][grp])))
        lines.append(second(lambda v, grp=grp: ms[v]["M5_exploit_vs_EI"][grp],
                            lambda grp=grp: new["M5_exploit_vs_EI"][grp]))
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def main() -> None:
    N = numbers()
    FIG.mkdir(parents=True, exist_ok=True)
    write_numbers(N)
    out = {"r4_tab_timeline.tex": tab_timeline(),
           "r4_tab_vslogei.tex": tab_vslogei("T250"),
           "r4_tab_vslogei_early.tex": tab_vslogei("T50")}
    pending = "% Round 4: job J4 not complete in this build.\n"
    j4_tabs = {"r4_tab_arms.tex": tab_arms, "r4_tab_main.tex": tab_main,
               "r4_tab_seeding.tex": tab_seeding, "r4_tab_probe.tex": tab_probe,
               "r4_tab_vsei.tex": tab_vsei_a, "r4_tab_vsei_b.tex": tab_vsei_b,
               "r4_tab_early.tex": tab_early_a, "r4_tab_early_b.tex": tab_early_b,
               "r4_tab_rulet.tex": tab_rulet, "r4_tab_eimed.tex": tab_eimed,
               "r4_tab_loo.tex": tab_loo,
               "r4_tab_measures.tex": tab_measures}
    for name, fn in j4_tabs.items():
        ready = HAS_J4 and (S is not None or name != "r4_tab_loo.tex")
        out[name] = fn() if ready else pending
    for name, text in out.items():
        (FIG / name).write_text(text)
    print(f"round-4 assets: {len(out)} tables, {len(N)} numbers; J4 included: {HAS_J4}")


if __name__ == "__main__":
    main()
