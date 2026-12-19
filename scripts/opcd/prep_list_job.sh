#!/bin/bash
cd ~/msl-opcd
for d in tasks/tbs-harder-1; do ~/msl-port/.venv/bin/python scripts/hpcsb/build_prepared.py --tasks-dir /groups/gai51740/aci18914wh/msl/data/science-rl/$d --list | awk -F: "{print \$1, \$2, \$3}" | sed -E "s/\(e.g.*//" ; done
echo; echo verifier-side:
mkdir -p /dev/shm/opcd-vlist; for t in /groups/gai51740/aci18914wh/msl/data/science-rl/tasks/tbs-harder-1/*; do mkdir -p /dev/shm/opcd-vlist/$(basename $t)/environment; cp $t/tests/Dockerfile /dev/shm/opcd-vlist/$(basename $t)/environment/; done
~/msl-port/.venv/bin/python scripts/hpcsb/build_prepared.py --tasks-dir /dev/shm/opcd-vlist --list | sed -E "s/\(e.g.*//"; rm -rf /dev/shm/opcd-vlist
