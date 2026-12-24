"""Fill the unfinished-run slots of a draft template from the saved results. python logs/fill_paper.py TEMPLATE OUT"""
import json, sys, glob
from pathlib import Path
R=lambda n,s=30000:[json.load(open(f)) for f in sorted(glob.glob(f"results/discover_n{n}/base/seed*_{s}.json"))]
k2=lambda js:[100*j["test_acc"]["2"] for j in js]
rg=lambda v:f"{min(v):.1f}" if len(v)==1 or f"{min(v):.1f}"==f"{max(v):.1f}" else f"{min(v):.1f}--{max(v):.1f}"
n32=R(32); l16=k2(R(16,120000))
st=[100*j["sens"] for n in (6,7,8,16,32) for j in R(n)]; m32=[100*j["mode"] for j in n32]
sub={"@N32@":f"at $n=32$, {sum(k2(n32))/len(n32):.1f} against 11.0"+("" if len(n32)==5 else f" ({len(n32)} seeds)"),
 "@M32@":f"{min(m32):.0f}--{max(m32):.0f}\\%","@S32@":f"{rg(st)}\\%","@L16@":" and ".join(f"{v:.1f}" for v in l16),
 "@E12@":Path("logs/e12_sentence.tex").read_text().strip()}
rows=[]
def row(n,arm,lab,steps=30000):
    js=[json.load(open(f)) for f in sorted(glob.glob(f"results/discover_n{n}/{arm}/seed*_{steps}.json"))]
    m=arm.startswith(("fix","grow")); a=[100*(j["acc_m"] if m else j["test_acc"]["2"]) for j in js]; mo=[100*(j["mode_m"] if m else j["mode"]) for j in js]
    rows.append(f"{lab} & {n} & {', '.join(f'{v:.1f}' for v in a)} & {rg(mo).replace('.0','.0')} \\\\")
for n in (4,5,6,7,8,16,32): row(n,"base","base")
for n in (6,16): row(n,"base","base, 120k steps",120000)
rows.append("\\midrule")
for a,l in (("float","no rounding"),("deep","4 layers first"),("bc","to all tokens"),("deepbc","4 layers + all tokens"),("mq","16 questions"),("scaf","rounds, faded out"),("drop256","taught, then not"),("fix4","$m=4$ asked"),("fix8","$m=8$ asked")): row(16,a,l)
sub["@TABLE@"]="""\\begin{table*}[t]
\\centering\\small
\\begin{tabular}{lrll}
\\toprule
model & $n$ & accuracy at $k=2$ (\\%), one value per seed & most common value (\\%) \\\\
\\midrule
"""+"\n".join(rows)+"""
\\bottomrule
\\end{tabular}
\\caption{Every one-exchange run behind Figure~\\ref{fig:stall}. Last column: share of answers that are a most common value of the
sender's table (seed range). For $m$ asked entries, both columns are measured on those entries.}
\\label{tab:stall}
\\end{table*}"""
t=Path(sys.argv[1]).read_text()
for a,b in sub.items(): t=t.replace(a,b)
assert "@" not in t.replace("@{}",""), "slot left"
Path(sys.argv[2]).write_text(t); print({k:v[:70] for k,v in sub.items()}, "n32 seeds",len(n32),"n16 long",len(l16))
