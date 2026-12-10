#!/bin/bash
# R2: train PlayWM from scratch, grade the result, then stop this pod.
# Everything lives on the network volume (/workspace); a rerun resumes the long stages.
set -u
R=/workspace/r2
RUN=/workspace/runs/playwm
eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | sed 's/^/export /')"
export OMP_NUM_THREADS=9 MKL_NUM_THREADS=9 DEV=cuda
log(){ echo "$(date -u +%FT%TZ) $*" >> $R/status.log; }
stop_pod(){ log "stopping pod"; curl -s -X POST -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'Content-Type: application/json' -d '{"action":"stop"}' https://api.runpod.io/v2/pods/$RUNPOD_POD_ID/action >> $R/status.log 2>&1; }
trap stop_pod EXIT
log "start"
cd /workspace
[ -d playwm ] || git clone https://github.com/halcdev/playwm >> $R/setup.log 2>&1
cd playwm && git rev-parse HEAD > $R/commit.txt
pip install -e . >> $R/setup.log 2>&1 || { log "INSTALL FAILED"; exit 1; }
log "install ok, training"
bash playwm/train/all.sh $RUN >> $R/train.log 2>&1; rc=$?
log "train exit $rc"
[ $rc -eq 0 ] || exit $rc
ls -la $RUN >> $R/status.log
log "grading"
python -m jepa_dojo.pusht_pro.grade --policy playwm.policy --split test --policy-arg "{\"weights_dir\": \"$RUN\"}" > $R/R2_raw.txt 2> $R/grade.log; rc=$?
log "grade exit $rc"
python -I -c "import json; d=open('$R/R2_raw.txt').read(); j=json.loads(d[d.index('\n{')+1:]); open('$R/R2_result.json','w').write(json.dumps(j,indent=1)); print('R2 solved', j['solved'], j['ci95'], 'policy_arg', j['policy_arg'])" >> $R/status.log 2>&1
log "done"
