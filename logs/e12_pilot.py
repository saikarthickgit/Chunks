import pathlib, sys
from bidir import lang as L
arm, n, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
L.one(arm, n, 900, steps, out=L.OUT.parent / "lang_pilot_v9")     # seed 900: never used in the real runs
