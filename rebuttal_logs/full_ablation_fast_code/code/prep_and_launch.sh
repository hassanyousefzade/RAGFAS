#!/bin/bash
# data -> feature check -> features -> checkpoint tests -> ONE training process with the runs given:
#   arguments  seed:cfg,cfg,...  (cfg in full global advself adv cls knn nograph single, or "all")
#   W=/content nohup bash /content/code/prep_and_launch.sh 42:all 2024:full,global,nograph > /content/logs/pipeline.txt 2>&1 &
# Finished runs are skipped and interrupted ones resume from their Drive checkpoint.
set -o pipefail
W=${W:-/content}                           # local work dir
D=${D:-/content/drive/MyDrive/RAGFAS_raw}   # Drive copy (crops, support, ckpt, ref)
CODE=${CODE:-$W/code}
OUT=${OUT:-$D/colab_runs}
SPECS="$@"
cd $CODE
t() { echo "$(date '+%F %T') $*"; }

t "data"
mkdir -p $W/pkg $W/crops $W/ref_pt $W/logs
cp $D/crops/*_landmarks.npz.xz $W/pkg/ || exit 1
tar -xzf $D/ref/ref_pt_samples.tar.gz -C $W/ref_pt || exit 1
ls $D/crops/*_crops_*.tar.gz | xargs -P 8 -I@ tar -xzf @ -C $W/crops || exit 1
t "crops: $(find $W/crops -name '*.jpg' | wc -l) jpg (expected 174179)"

t "feature check vs original .pt"
python rf_extract.py --crops $W/crops --lm-dir $W/pkg --h5 $D/support/dense_net_model.h5 \
    --out $W/feats --lists none=none --check $W/ref_pt --check-only 2>&1 \
    | grep -v -i warning | grep -E "CHECK" | tail -n 16

t "features"
python rf_extract.py --crops $W/crops --lm-dir $W/pkg --h5 $D/support/dense_net_model.h5 \
    --out $W/feats --lists train_O_M=lists/graph_train_O_M.txt test_C=lists/graph_test_C.txt 2>&1 \
    | grep -v -i warning | tail -n 5 || exit 1
ls -la $W/feats

t "checkpoint tests (server epoch-100 checkpoints, server: node 5.11/97.41, global 4.67/98.81)"
python rf_selftest.py --ckpt $D/ckpt/T3_full_node_last.pth --feats $W/feats 2>&1 | tail -n 1
python rf_selftest.py --ckpt $D/ckpt/T3_global_last.pth --pooling global_mlp --feats $W/feats 2>&1 | tail -n 1

declare -A G=([full]=mesh [global]=mesh [advself]=mesh [adv]=mesh [cls]=mesh [knn]=knn [nograph]=none [single]=mesh)
declare -A O=([full]= [global]=model.discriminator.pooling=global_mlp [advself]=model.dropnode.enable_prob=0
              [adv]=train.w_self=0,model.dropnode.enable_prob=0
              [cls]=train.w_adv=0,train.w_self=0,model.dropnode.enable_prob=0 [knn]= [nograph]= [single]=single=1)
R=""
for spec in $SPECS; do
  s=${spec%%:*}; cfgs=${spec#*:}
  [ "$cfgs" = all ] && cfgs=full,global,advself,adv,cls,knn,nograph,single
  for c in ${cfgs//,/ }; do R="$R --run ${c}_s$s:$s:${G[$c]}:${O[$c]}"; done
done
t "launch:$R"
nohup python rf_train.py --feats $W/feats --lm-dir $W/pkg --out $OUT --epochs 50     --data-on cpu $R > $W/logs/train.txt 2>&1 &
sleep 120; grep -v -i warn $W/logs/train.txt | tail -n 5
t "launched"
