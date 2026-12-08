#!/bin/bash
# wait for any running pip in this venv, make sure the deps are there, then count MediaPipe misses on all videos
# home disk is full: the venv lives in /dev/shm (RAM), pip without cache
cd ~/mp_miss
V=/dev/shm/mp_miss_venv
export TMPDIR=/dev/shm PIP_NO_CACHE_DIR=1
[ -x $V/bin/python ] || ~/anaconda3/envs/airwayatlas/bin/python -m venv $V
rm -rf venv; ln -s $V venv
venv/bin/python -c "import mediapipe as mp; mp.solutions.face_mesh" 2>/dev/null || \
  venv/bin/pip install -q --default-timeout=120 "mediapipe==0.10.21" "numpy<2" matplotlib
venv/bin/python -c "import mediapipe as mp, cv2; print('mediapipe', mp.__version__, 'cv2', cv2.__version__); mp.solutions.face_mesh" || exit 1
export OMP_NUM_THREADS=1 GLOG_minloglevel=2 TF_CPP_MIN_LOG_LEVEL=3
venv/bin/python -u mp_miss.py all.csv --workers 15 2>&1 | grep -v -E "^W0000|^I0000|inference_feedback|gl_context|absl::InitializeLog"
venv/bin/python mp_sum.py all.csv
