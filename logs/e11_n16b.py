import subprocess, sys
from concurrent.futures import ThreadPoolExecutor
jobs = [("0","scaf"),("0","deepbc")] + [("1",a) for a in ("base","bc","deep","float","mq","scaf","deepbc")]
def go(j):
    r = subprocess.run([sys.executable,"-W","ignore","-m","bidir.discover","one",j[1],j[0],"30000"],capture_output=True,text=True)
    print(r.stdout.strip() or f"FAILED {j}: {r.stderr[-600:]}", flush=True)
with ThreadPoolExecutor(4) as ex: list(ex.map(go, jobs))
