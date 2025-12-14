#!/bin/bash

MAX_JOBS=4

for n in {4..20}; do
    python sa_sim.py $n > sa_$n.log 2>&1 &

    while (( $(jobs -r | wc -l) >= MAX_JOBS )); do
        sleep 1
    done
done

wait
echo "All SA simulations completed."
