#!/bin/bash
for n in {4..30}; do
    python src/runSimulations/mh_sim.py $n > mh_$n.log 2>&1 &
done