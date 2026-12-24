"""E11e: does the most-common-value stage end with longer training? base only, code unchanged.
Starts a run only when >= 4.5 GB of GPU memory is free (the GPU is shared), at most 3 at once, 2 min apart."""
import os, subprocess, sys, time
jobs  = [(5, "discover", "base", s, 30000) for s in (2,3,4)] + [(n, "discover", "base", s, 120000) for n in (6,16) for s in (0,1)]
def free():
    r = subprocess.run([sys.executable,"-W","ignore","-c","import torch;print(torch.cuda.mem_get_info()[0]/1e9)"], capture_output=True, text=True)
    try: return float(r.stdout)
    except ValueError: return 0.0
def others():   # my other training processes; keeps the total at 8
    r = subprocess.run(["pgrep","-fc",r"bidir\.discover[23]? one"], capture_output=True, text=True)
    return int(r.stdout or 0) - len(run)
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
    if jobs and len(run) < 3 and others() + len(run) < 8 and free() >= 4.5:
        j = jobs.pop(0); n, mod, arm, s, steps = j
        run.append((j, subprocess.Popen([sys.executable,"-W","ignore","-m",f"bidir.{mod}","one",arm,str(s),str(steps)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=dict(os.environ, P2_N=str(n)))))
        time.sleep(120)
    time.sleep(20)
