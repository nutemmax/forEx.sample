#!/bin/bash

for n in {4..20}; do
    python mhSim.py $n > $n.log 2>&1 &
done