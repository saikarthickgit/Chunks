"""Every number of the stall section, recomputed from results/ and looked up in both drafts."""
import json, glob, re, sys
sys.path.insert(0,"paper")
from pathlib import Path
from make_figures import mode_score
def J(n,a,s=30000): return [json.load(open(f)) for f in sorted(glob.glob(f"results/discover_n{n}/{a}/seed*_{s}.json"))]
k=lambda js:[100*j["test_acc"]["2"] for j in js]; f=lambda v:f"{v:.1f}"; mean=lambda v:sum(v)/len(v)
E=[]
for n in (6,7,8,16,32): E+= [f(mean(k(J(n,"base")))), f(mode_score(n))]
E+=[f(v) for n in (6,16) for v in k(J(n,"base",120000))]
v=sum((k(J(16,a)) for a in ("float","deep","bc","deepbc","mq")),[]); E.append(f"{min(v):.1f}--{max(v):.1f}")
for a in ("scaf","drop256"): v=k(J(16,a)); E.append(f"{min(v):.1f}--{max(v):.1f}")
v=sorted(100*j["acc_m"] for j in J(16,"fix8")); E+=[f"{v[0]:.1f}--{v[3]:.1f}",f(v[4])]
v=[max(100*h["acc_m"] for h in j["history"] if h["m"]==8) for j in J(16,"grow")]; E.append(f"{min(v):.1f}--{max(v):.1f}")
ms=[j["history"][-1]["m"] for j in J(16,"grow")+J(16,"grow80")]; E.append(f"$m={min(ms)}$--{max(ms)}")
off=[j["tab_off"] for j in J(16,"drop256")]; E+=[f"{30000-max(off):,}--{30000-min(off):,}"]
v=[100*j["sens"] for n in (6,7,8,16,32) for j in J(n,"base")]; E.append(f"{min(v):.1f}--{max(v):.1f}")
assert min(100*j["mode"] for n in (6,7,8) for j in J(n,"base"))>=98
assert all(abs(x-mode_score(n))<2 for n in (6,7,8,16,32) for x in k(J(n,"base")))
bad=0
for d in ("latex","latex_short"):
    t=Path(f"paper/{d}/main.tex").read_text(); miss=[e for e in E if e not in t]; bad+=len(miss)
    print(d,len(E),"checked; missing:",miss)
    F=Path("FINDINGS.md").read_text().replace("−","-"); body="\n".join(l for l in t.split("\\begin{document}")[1].split("\n") if not re.search(r"minimum|draw|scope|node|includegraphics|xshift|def.dy|resizebox|foreach",l))
    print("  decimals not in FINDINGS:",sorted({x for x in re.findall(r"(?<![\d.,])\d+\.\d+",body) if x not in F}))
sys.exit(bad>0)
