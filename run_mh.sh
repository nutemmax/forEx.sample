#!/bin/bash

for n in {4..20}; do
    python mh_sim.py $n > $n.log 2>&1 &
done