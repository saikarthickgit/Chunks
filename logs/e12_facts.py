"""Pilot: taught arm, n = 4: how many facts does B's message carry? argv: module, steps"""
import importlib, random, sys, time, torch, torch.nn.functional as F
torch.cuda.set_per_process_memory_fraction(5.5/25.2)
L=importlib.import_module("bidir."+sys.argv[1]); T=L.Text("train"); torch.manual_seed(900); rng=random.Random(900); m=L.Net("teach",T.city).cuda().train()
new=m.new() if hasattr(m,"new") else [p for x in (m.send,m.recv,m.tab) for p in x.parameters()]; ids=set(map(id,new))
o=torch.optim.AdamW([dict(params=[p for p in m.parameters() if id(p) not in ids],lr=1e-5),dict(params=new,lr=1e-3)],weight_decay=.01,fused=True); acc=[]; t0=time.time()
for s in range(1,int(sys.argv[2])+1):
    for g,b in zip(o.param_groups,(1e-5,1e-3)): g["lr"]=b*min(1,s/500)
    A,B,y,t,*_=T.batch(16,4,rng)
    with L.amp(): z=m(A,B)
    q=m.tab(m.msg.float()).view(-1,L.V); (F.cross_entropy(z.float(),y)+2*F.cross_entropy(q,t.view(-1))).backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(),1.); o.step(); o.zero_grad(); k=t.view(-1)>=0; acc.append((q.argmax(-1)==t.view(-1))[k].float().mean().item())
    if s%250==0: print(s,"facts right in message",round(sum(acc[-100:]),1),{a:round(100*b,1) for a,b in L.evaluate(m,T,4,950,300).items()},f"{time.time()-t0:.0f}s",flush=True)
