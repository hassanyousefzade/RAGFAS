#!/bin/bash
# OM->C, node vs global discriminator, 50 epochs, cosine LR (1e-4 -> 1e-6), 2 new seeds. Everything else = T3_full_node / T3_global.
# Usage: nohup ./run_cosine.sh > rebuttal_runs_cosine.out 2>&1 &
cd ~/ragfas_rerun
PY=~/anaconda3/envs/airwayatlas/bin/python
SLOTS=${SLOTS:-2}
D=/home/hassan-hossein/single_image_graph_face_anti_spoofing/train
OM="data.train_list=$D/graph_train_O_M.txt data.test_list=$D/graph_test_C.txt"
COMMON="train.epochs=50 train.lr_schedule=cosine train.lr_min_ratio=0.01 train.resume=false output.save_scores=false train.log_every=100000"
run() { name=$1; seed=$2; shift 2
  [ -f rebuttal_runs/$name.done ] && return
  echo "$(date '+%F %T') START $name" >> rebuttal_runs/queue.log
  RAGFAS_CONV=cheb $PY train.py --config configs/default.yaml --set output.dir=rebuttal_runs/$name train.seed=$seed $COMMON $OM "$@" \
     > rebuttal_runs/$name.stdout 2>&1 && touch rebuttal_runs/$name.done
  echo "$(date '+%F %T') END $name rc=$?" >> rebuttal_runs/queue.log; }
jobs_list=(
 "C50_node_s42 42"
 "C50_global_s42 42 model.discriminator.pooling=global_mlp"
 "C50_node_s2024 2024"
 "C50_global_s2024 2024 model.discriminator.pooling=global_mlp"
)
for j in "${jobs_list[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge "$SLOTS" ]; do sleep 30; done
  run $j &
  sleep 60
done
wait
echo "$(date '+%F %T') COSINE ALL DONE" >> rebuttal_runs/queue.log
