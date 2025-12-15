#!/bin/bash
for n in {4..30}; do
    python src/runSimulations/sa_sim.py $n > sa_$n.log 2>&1 &
done
