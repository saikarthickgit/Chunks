#!/bin/bash
# start E11b (n = 6, 5, 7) once the n = 8/4/32 sweep ($1) has exited
while kill -0 "$1" 2>/dev/null; do sleep 10; done
for n in 6 5 7; do P2_N=$n python -m bidir.discover sweep 30000 2 0,1 base; done
