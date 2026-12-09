#!/bin/bash
# Re-runs for the ICASSP rebuttal (node-level RAGFAS code). Started with nohup.
# Usage: run_queue.sh <epochs> <parallel_slots>
cd ~/ragfas_rerun
PY=~/anaconda3/envs/airwayatlas/bin/python
EP=${1:-100}; SLOTS=${2:-2}
D=/home/hassan-hossein/single_image_graph_face_anti_spoofing/train
OM="data.train_list=$D/graph_train_O_M.txt data.test_list=$D/graph_test_C.txt"
MI="data.train_list=$D/graph_train_M_I.txt data.test_list=$D/graph_test_O.txt"
COMMON="train.epochs=$EP train.resume=false output.save_scores=false train.log_every=100000"
NOSELF="train.w_self=0"; NODROP="model.dropnode.enable_prob=0"
mkdir -p rebuttal_runs
run() { # name conv extra...
  name=$1; conv=$2; shift 2
  [ -f rebuttal_runs/$name.done ] && return
  echo "$(date '+%F %T') START $name" >> rebuttal_runs/queue.log
  RAGFAS_CONV=$conv $PY train.py --config configs/default.yaml --set output.dir=rebuttal_runs/$name $COMMON "$@" \
     > rebuttal_runs/$name.stdout 2>&1 && touch rebuttal_runs/$name.done
  echo "$(date '+%F %T') END $name rc=$?" >> rebuttal_runs/queue.log
}
jobs_list=(
 "T3_full_node cheb $OM"
 "T3_global cheb $OM model.discriminator.pooling=global_mlp"
 "T3_adv_node cheb $OM $NOSELF $NODROP"
 "T3_adv_self_node cheb $OM $NODROP"
 "T3_no_adv cheb $OM train.w_adv=0 $NOSELF $NODROP"
 "L_cheb cheb $MI"
 "L_sage sage $MI"
 "L_ssg ssg $MI"
 "L_gatv2 gatv2 $MI"
)
for j in "${jobs_list[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge "$SLOTS" ]; do sleep 30; done
  run $j &
  sleep 60
done
wait
echo "$(date '+%F %T') ALL DONE" >> rebuttal_runs/queue.log
