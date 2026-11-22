#!/bin/bash
# Exit when at least one pending ID has a finished saved-state render (ready for actual review), or after $1 seconds.
limit=${1:-2400}; start=$(date +%s)
while true; do
  n=$(python3 /home/yixuan41/prb-B12-20261019/outputs/claims/full_plan_20261022/takeover_20261027/pending_reviews.py | grep '"render": true' | grep -c '"raw_sheet": true')
  if [ "$n" -gt 0 ]; then echo "READY $n"; python3 /home/yixuan41/prb-B12-20261019/outputs/claims/full_plan_20261022/takeover_20261027/pending_reviews.py | grep '"render": true'; exit 0; fi
  if [ $(( $(date +%s) - start )) -gt $limit ]; then echo TIMEOUT; python3 /home/yixuan41/prb-B12-20261019/outputs/claims/full_plan_20261022/takeover_20261027/pending_reviews.py; exit 0; fi
  sleep 60
done
