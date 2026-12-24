"""Pilot check: can B's message learn its facts when told what to contain? teach arm, n = 4, 400 steps per setting."""
import random, time, torch, torch.nn.functional as F
torch.cuda.set_per_process_memory_fraction(5.5/25.2)
from bidir import lang as L
T=L.Text("train")
for lr,hlr in ((1e-5,3e-4),(1e-5,3e-3),(3e-5,3e-3)):
    torch.manual_seed(900); rng=random.Random(900); m=L.Net("teach",T.city).cuda().train(); t0=time.time()
    new=[p for x in (m.send,m.recv,m.tab) for p in x.parameters()]; ids=set(map(id,new))
    o=torch.optim.AdamW([dict(params=[p for p in m.parameters() if id(p) not in ids],lr=lr),dict(params=new,lr=hlr)],fused=True)
    acc=[]
    for s in range(1,401):
        for g,b in zip(o.param_groups,(lr,hlr)): g["lr"]=b*min(1,s/100)
        A,B,y,t,*_=T.batch(16,4,rng)
        with L.amp(): z=m(A,B)
        q=m.tab(m.msg).view(-1,L.V); k=t.view(-1)>=0; tl=F.cross_entropy(q,t.view(-1))
        (F.cross_entropy(z.float(),y)+2*tl).backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.); o.step(); o.zero_grad()
        acc.append((q.argmax(-1)==t.view(-1))[k].float().mean().item())
        if s%100==0: print(f"enc {lr} msg {hlr} step {s} table loss {tl.item():.2f} facts right in message {100*sum(acc[-50:])/50:.1f} {time.time()-t0:.0f}s",flush=True)
    r=L.evaluate(m,T,4,950,200); print("   question accuracy",{a:round(100*b,1) for a,b in r.items()},flush=True); del m,o; torch.cuda.empty_cache()
