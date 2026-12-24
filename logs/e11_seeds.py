"""Seeds 2-4 of the arms used in the paper; same code, same 30k steps, same frozen predictions.
Starts a run only when >= 4.5 GB of GPU memory is free (the GPU is shared), at most 3 at once, 2 min apart."""
import os, subprocess, sys, time
jobs  = [(16, "discover", "base", s) for s in (2,3,4)] + [(16, "discover2", "drop256", s) for s in (2,3,4)]
jobs += [(8, "discover", "base", s) for s in (2,3,4)] + [(4, "discover", "base", s) for s in (2,3,4)]
jobs += [(16, "discover", "scaf", s) for s in (2,3,4)]
def free():
    r = subprocess.run([sys.executable,"-W","ignore","-c","import torch;print(torch.cuda.mem_get_info()[0]/1e9)"], capture_output=True, text=True)
    try: return float(r.stdout)
    except ValueError: return 0.0
run, tries = [], {}
while jobs or run:
    for x in run[:]:
        j, p = x
        if p.poll() is not None:
            run.remove(x); out, err = p.communicate()
            if p.returncode == 0: print(out.strip(), flush=True)
            else:
                tries[j] = tries.get(j, 0) + 1
                print(f"FAILED {j} try {tries[j]}: {err.strip()[-200:]}", flush=True)
                if tries[j] < 4: jobs.append(j)
    if jobs and len(run) < 3 and free() >= 4.5:
        j = jobs.pop(0); n, mod, arm, s = j
        run.append((j, subprocess.Popen([sys.executable,"-W","ignore","-m",f"bidir.{mod}","one",arm,str(s),"30000"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=dict(os.environ, P2_N=str(n)))))
        time.sleep(120)
    time.sleep(20)
