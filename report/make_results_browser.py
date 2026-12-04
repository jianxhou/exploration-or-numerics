# ruff: noqa: E501
"""Results browser: one self-contained HTML file (no external requests) to look at
per-problem convergence curves with toggles for arm, optimiser and budget. Generated
from results/exp_13_curves.json and results/exp_13_analysis.json, the artefacts behind
the paper's round-2 tables and figures.

Usage:  python report/make_results_browser.py [OUT.html]
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
CV = json.load(open(ROOT / "results" / "exp_13_curves.json"))
AN = json.load(open(ROOT / "results" / "exp_13_analysis.json"))
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "report" / "results_browser.html"

COL = {"eps-PF": "#0072B2", "UCB": "#009E73", "EI": "#E69F00", "LogEI": "#CC79A7",
       "Exploit": "#D55E00", "eps-PF-exact": "#56B4E9", "eps-RS": "#000000",
       "UCB-sched": "#F0E442", "Random": "#999999", "Explore": "#999933"}
HAS_SCHED = any("UCB-sched" in AN["meta"]["arms"][o] for o in ("grad", "nsga"))
NAMES = {"UCB": "UCB (beta = 2)" if HAS_SCHED else "UCB", "UCB-sched": "UCB (schedule)",
         "eps-PF-exact": "eps-PF (exact front)"}
SOURCES = {"nsga": "This study, NSGA-II (30 seeds)",
           "grad": "This study, gradient-based (30 seeds)",
           "his_runs": "De Ath et al. (2021), published runs (51 runs)"}

data = {
    "curves": {k: CV[k] for k in ("nsga", "grad", "his_runs")},
    "n_init": CV["meta"]["n_init"],
    "dims": AN["meta"]["dims"],
    "colors": COL, "names": NAMES, "sources": SOURCES,
    "interim": bool(AN["meta"]["interim"]),
    "included": AN["meta"]["exp13_arms_included"],
}

HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Exploration or Numerics? Results browser</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--ink:#1b1f24;--mute:#5c6670;--line:#d9dee3;--bg:#fbfbf9;--panel:#ffffff}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 -apple-system,"Segoe UI",Helvetica,Arial,sans-serif}
header{padding:20px 28px 8px}
h1{font-size:20px;margin:0 0 4px;font-weight:650}
p.sub{margin:0;color:var(--mute);max-width:70em}
main{display:grid;grid-template-columns:270px 1fr;gap:20px;padding:14px 28px 28px}
@media(max-width:820px){main{grid-template-columns:1fr}}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:14px 16px}
fieldset{border:0;padding:0;margin:0 0 14px}
legend{font-weight:600;font-size:13px;padding:0;margin-bottom:6px;color:var(--mute);text-transform:uppercase;letter-spacing:.04em}
label{display:flex;align-items:center;gap:7px;padding:2px 0;cursor:pointer}
select{width:100%;padding:6px 8px;font:inherit;border:1px solid var(--line);border-radius:6px;background:#fff}
.sw{display:inline-block;width:14px;height:4px;border-radius:2px}
canvas{width:100%;height:auto;display:block}
table{border-collapse:collapse;margin-top:12px;font-size:13.5px;font-variant-numeric:tabular-nums}
th,td{padding:3px 12px 3px 0;text-align:right;border-bottom:1px solid var(--line)}
th:first-child,td:first-child{text-align:left}
th{color:var(--mute);font-weight:600}
.note{color:var(--mute);font-size:13px;margin-top:10px;max-width:68em}
.seg{display:flex;gap:6px;flex-wrap:wrap}
.seg label{border:1px solid var(--line);border-radius:6px;padding:3px 9px}
.seg input{accent-color:#333}
</style></head><body>
<header>
<h1>Exploration or Numerics? Results browser</h1>
<p class="sub">Median regret against the number of evaluations, with the interquartile range as a band. Regret is the optimum minus the best value observed so far, floored at 1e-12. The dotted line marks the end of the initial design. All data on this page are post hoc and descriptive. <span id="interim"></span></p>
</header>
<main>
<div class="panel" id="controls">
 <fieldset><legend>Problem</legend><select id="problem"></select></fieldset>
 <fieldset><legend>Data</legend><div id="source"></div></fieldset>
 <fieldset><legend>Budget shown</legend><div class="seg" id="budget"></div></fieldset>
 <fieldset><legend>Arms</legend><div id="arms"></div></fieldset>
 <fieldset><legend>Display</legend>
  <label><input type="checkbox" id="band" checked> interquartile band</label>
  <label><input type="checkbox" id="logy" checked> logarithmic regret axis</label>
 </fieldset>
</div>
<div class="panel">
 <canvas id="plot" width="1100" height="560" role="img" aria-label="Convergence curves"></canvas>
 <table id="tab"></table>
 <p class="note" id="foot"></p>
</div>
</main>
<script>
const D = __DATA__;
const $ = id => document.getElementById(id);
const state = {problem:null, source:"nsga", T:250, arms:{}, band:true, logy:true};
const THEIR = {"eps-PF-exact":"eps-PF","UCB-sched":"UCB"};
const nm = a => (state.source==="his_runs" && THEIR[a]) || D.names[a] || a;
function problems(){ return Object.keys(D.curves[state.source]); }
function arms(){ return Object.keys(D.curves[state.source][state.problem] || {}); }
function build(){
  $("interim").textContent = D.interim ? "Interim: some arms of the second post-hoc round were not complete when this page was generated." : "";
  const src=$("source"); src.innerHTML="";
  for(const k of Object.keys(D.sources)){ const l=document.createElement("label");
    l.innerHTML=`<input type="radio" name="src" value="${k}" ${k===state.source?"checked":""}> ${D.sources[k]}`; src.appendChild(l); }
  src.onchange=e=>{state.source=e.target.value; fillProblems(); fillArms(); draw();};
  const b=$("budget"); for(const t of [50,100,150,250]){ const l=document.createElement("label");
    l.innerHTML=`<input type="radio" name="bud" value="${t}" ${t===state.T?"checked":""}> T = ${t}`; b.appendChild(l); }
  b.onchange=e=>{state.T=+e.target.value; draw();};
  $("problem").onchange=e=>{state.problem=e.target.value; fillArms(); draw();};
  $("band").onchange=e=>{state.band=e.target.checked; draw();};
  $("logy").onchange=e=>{state.logy=e.target.checked; draw();};
  fillProblems(); fillArms(); draw();
}
function fillProblems(){ const s=$("problem"); const keep=state.problem; s.innerHTML="";
  for(const p of problems()){ const o=document.createElement("option"); o.value=p; o.textContent=`${p} (d = ${D.dims[p]})`; s.appendChild(o); }
  state.problem = problems().includes(keep) ? keep : problems()[0]; s.value=state.problem; }
function fillArms(){ const box=$("arms"); box.innerHTML="";
  for(const a of arms()){ if(!(a in state.arms)) state.arms[a]=true; const l=document.createElement("label");
    l.innerHTML=`<input type="checkbox" data-arm="${a}" ${state.arms[a]?"checked":""}><span class="sw" style="background:${D.colors[a]||"#444"}"></span>${nm(a)}`; box.appendChild(l); }
  box.onchange=e=>{state.arms[e.target.dataset.arm]=e.target.checked; draw();}; }
function fmt(v){ if(v===0) return "0"; if(v>=0.1&&v<1000) return v.toPrecision(3); return v.toExponential(1); }
function draw(){
  const c=$("plot"), g=c.getContext("2d"), W=c.width, H=c.height, m={l:86,r:22,t:22,b:58};
  g.clearRect(0,0,W,H); g.font="15px -apple-system,Segoe UI,Helvetica,Arial,sans-serif";
  const cur=D.curves[state.source][state.problem], T=state.T, vis=arms().filter(a=>state.arms[a]);
  let lo=Infinity, hi=-Infinity;
  for(const a of vis){ for(let i=0;i<T;i++){ const q1=state.band?cur[a].q25[i]:cur[a].median[i], q3=state.band?cur[a].q75[i]:cur[a].median[i];
      if(q1<lo) lo=q1; if(q3>hi) hi=q3; } }
  if(!isFinite(lo)){ g.fillStyle="#5c6670"; g.fillText("Select at least one arm.", m.l, m.t+30); $("tab").innerHTML=""; return; }
  let y0,y1,ty;
  if(state.logy){ y0=Math.floor(Math.log10(Math.max(lo,1e-12))); y1=Math.ceil(Math.log10(Math.max(hi,1e-12))); if(y1===y0) y1=y0+1;
    ty=v=>m.t+(H-m.t-m.b)*(1-(Math.log10(Math.max(v,1e-12))-y0)/(y1-y0)); }
  else { y0=0; y1=hi*1.05||1; ty=v=>m.t+(H-m.t-m.b)*(1-(v-y0)/(y1-y0)); }
  const tx=i=>m.l+(W-m.l-m.r)*(i-1)/(T-1);
  g.strokeStyle="#d9dee3"; g.fillStyle="#5c6670"; g.lineWidth=1; g.textAlign="right"; g.textBaseline="middle";
  if(state.logy){ const step=Math.max(1,Math.ceil((y1-y0)/8)); for(let e=y0;e<=y1;e+=step){ const y=ty(Math.pow(10,e)); g.beginPath(); g.moveTo(m.l,y); g.lineTo(W-m.r,y); g.stroke(); g.fillText("1e"+e, m.l-8, y); } }
  else { for(let k=0;k<=5;k++){ const v=y0+(y1-y0)*k/5, y=ty(v); g.beginPath(); g.moveTo(m.l,y); g.lineTo(W-m.r,y); g.stroke(); g.fillText(fmt(v), m.l-8, y); } }
  g.textAlign="center"; g.textBaseline="top";
  const xt=T<=50?10:(T<=100?20:50); for(let i=xt;i<=T;i+=xt){ const x=tx(i); g.beginPath(); g.moveTo(x,H-m.b); g.lineTo(x,H-m.b+5); g.stroke(); g.fillText(i, x, H-m.b+9); }
  g.fillText("evaluations", (m.l+W-m.r)/2, H-26);
  g.save(); g.translate(20,(m.t+H-m.b)/2); g.rotate(-Math.PI/2); g.fillText("median regret", 0, 0); g.restore();
  const ni=D.n_init[state.problem]; if(ni<=T){ g.save(); g.setLineDash([3,4]); g.strokeStyle="#1b1f24"; g.beginPath(); g.moveTo(tx(ni),m.t); g.lineTo(tx(ni),H-m.b); g.stroke(); g.restore(); }
  g.save(); g.beginPath(); g.rect(m.l,m.t,W-m.l-m.r,H-m.t-m.b); g.clip();
  if(state.band){ for(const a of vis){ g.fillStyle=(D.colors[a]||"#444")+"26"; g.beginPath();
      for(let i=1;i<=T;i++){ const x=tx(i), y=ty(cur[a].q75[i-1]); i===1?g.moveTo(x,y):g.lineTo(x,y); }
      for(let i=T;i>=1;i--){ g.lineTo(tx(i), ty(cur[a].q25[i-1])); } g.closePath(); g.fill(); } }
  for(const a of vis){ const path=()=>{ g.beginPath(); for(let i=1;i<=T;i++){ const x=tx(i), y=ty(cur[a].median[i-1]); i===1?g.moveTo(x,y):g.lineTo(x,y); } g.stroke(); };
    g.setLineDash(a==="Random"?[6,4]:[]);
    if(a==="UCB-sched"){ g.strokeStyle="#555555"; g.lineWidth=3.6; path(); }
    g.strokeStyle=D.colors[a]||"#444"; g.lineWidth=2.2; path(); }
  g.restore(); g.setLineDash([]); g.strokeStyle="#1b1f24"; g.lineWidth=1; g.strokeRect(m.l,m.t,W-m.l-m.r,H-m.t-m.b);
  let rows="<tr><th>Arm</th><th>Median regret at T = "+T+"</th><th>25th percentile</th><th>75th percentile</th></tr>";
  for(const a of vis.slice().sort((p,q)=>cur[p].median[T-1]-cur[q].median[T-1])){
    rows+=`<tr><td><span class="sw" style="background:${D.colors[a]||"#444"}"></span> ${nm(a)}</td><td>${fmt(cur[a].median[T-1])}</td><td>${fmt(cur[a].q25[T-1])}</td><td>${fmt(cur[a].q75[T-1])}</td></tr>`; }
  $("tab").innerHTML=rows;
  $("foot").textContent = state.source==="his_runs"
    ? "Published runs of De Ath et al. (2021) for the five methods this study shares with them, recomputed with this study's regret definition. Their surrogate and NSGA-II implementation differ from this study's, so compare orderings, not absolute regret."
    : "Arms share initial designs within a problem and seed. Values are medians over seeds; the band is descriptive and is not a confidence interval.";
}
build();
</script></body></html>
"""


def main() -> None:
    OUT.write_text(HTML.replace("__DATA__", json.dumps(data, separators=(",", ":"))))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB); arms nsga: "
          f"{list(CV['nsga']['Branin'])}; interim={data['interim']}")


if __name__ == "__main__":
    main()
