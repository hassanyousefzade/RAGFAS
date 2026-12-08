"""Count MediaPipe FaceMesh failures with the exact RAGFAS preprocessing (preprocees.ipynb):
every 5th frame (frame_id <= 1000), rotation from metadata, saved as JPEG, then
  stage 1 (align, cell 14):  FaceMesh(static_image_mode=False, max_num_faces=2), 5x process  -> frame removed if no face
  stage 2 (crop,  cell 20):  same FaceMesh on the aligned frame                               -> no crop if no face
Raw videos are only read; nothing is written next to them.

usage: python mp_miss.py <out_csv> [--limit N] [--workers W]
"""
import argparse, csv, glob, json, os, re, subprocess, sys, time
from multiprocessing import Pool

import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

B = '/media/hassan-hossein/B660FEE360FEA8EF'


def list_videos():
    v = []
    # OULU-NPU: Phone_Session_User_File.avi, File 1 = live, 2-5 = print/replay
    for split, d in (('train', 'Train_files'), ('dev', 'Dev_files'), ('test', 'Test_files')):
        for p in sorted(glob.glob(f'{B}/oulu/{d}/*.avi')):
            f = int(os.path.basename(p)[:-4].split('_')[-1])
            v.append(('O', split, 'live' if f == 1 else 'spoof', p))
    # CASIA-FASD: 1, 2, HR_1 live; 3-8, HR_2-4 spoof
    for split, d in (('train', 'train_release'), ('test', 'test_release')):
        for p in sorted(glob.glob(f'{B}/casia-ds/{d}/*/*.avi')):
            n = os.path.basename(p)[:-4]
            v.append(('C', split, 'live' if n in ('1', '2', 'HR_1') else 'spoof', p))
    # MSU-MFSD: scene01/real, scene01/attack
    for lab, d in (('live', 'real'), ('spoof', 'attack')):
        for p in sorted(glob.glob(f'{B}/MSU_MSFD_ds/MSU_MFSD/scene01/{d}/*')):
            if p.lower().endswith(('.mp4', '.mov')):
                v.append(('M', 'all', lab, p))
    # Idiap Replay-Attack: {train,devel,test}/real, /attack/{fixed,hand}
    for split, d in (('train', 'train'), ('dev', 'devel'), ('test', 'test')):
        for p in sorted(glob.glob(f'{B}/Replay_attack_dataset/{d}/real/*.mov')):
            v.append(('I', split, 'live', p))
        for p in sorted(glob.glob(f'{B}/Replay_attack_dataset/{d}/attack/*/*.mov')):
            v.append(('I', split, 'spoof', p))
    return v


def check_rotation(path):
    try:
        meta = json.loads(subprocess.check_output(
            ['ffprobe', '-v', 'quiet', '-print_format', 'json', '-show_streams', path]))
    except Exception:
        return -1
    tags = meta['streams'][0].get('tags', {})
    if 'rotate' in tags:
        r = int(tags['rotate'])
        return {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(r, -1)
    return -1


def detect5(rgb, fm):
    for _ in range(5):
        res = fm.process(rgb)
    return res.multi_face_landmarks


def align(rgb, lms):
    h, w = rgb.shape[:2]
    L = [(int(l.x * w), int(l.y * h)) for l in lms[0].landmark]
    le = np.mean(L[33:36] + L[133:136], axis=0)
    re_ = np.mean(L[362:365] + L[263:266], axis=0)
    ang = np.degrees(np.arctan2(re_[1] - le[1], re_[0] - le[0]))
    M = cv2.getRotationMatrix2D((w // 2, h // 2), ang, 1.0)
    return cv2.warpAffine(rgb, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def imread_rgb(p):
    return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)


def work(job):
    import mediapipe as mp
    ds, split, lab, path = job
    fmc = mp.solutions.face_mesh
    tmp = f'/dev/shm/mpmiss_{os.getpid()}.jpg'
    rot = check_rotation(path)
    cap = cv2.VideoCapture(path)
    fid, n, f1, f2, miss_ids = 0, 0, 0, 0, []
    while True:
        ok, frame = cap.read()
        if not ok or fid > 1000:
            break
        if fid % 5 == 0:
            n += 1
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if rot > -1:
                frame = cv2.rotate(frame, rot)
            plt.imsave(tmp, frame)
            img = imread_rgb(tmp)
            with fmc.FaceMesh(static_image_mode=False, max_num_faces=2) as fm:
                lms = detect5(img, fm)
            if not lms:
                f1 += 1; miss_ids.append(fid)
            else:
                plt.imsave(tmp, align(img, lms))
                with fmc.FaceMesh(static_image_mode=False, max_num_faces=2) as fm:
                    lms2 = detect5(imread_rgb(tmp), fm)
                if not lms2:
                    f2 += 1; miss_ids.append(fid)
        fid += 1
    cap.release()
    if os.path.exists(tmp):
        os.remove(tmp)
    return ds, split, lab, path, n, f1, f2, ' '.join(map(str, miss_ids))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=14)
    a = ap.parse_args()
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    vids = list_videos()
    from collections import Counter
    print('videos per dataset/label:', dict(Counter((d, l) for d, _, l, _ in vids)), flush=True)
    done = set()
    if os.path.exists(a.out):
        done = {r['path'] for r in csv.DictReader(open(a.out))}
    todo = [v for v in vids if v[3] not in done]
    if a.limit:
        todo = todo[:a.limit]
    new = not os.path.exists(a.out)
    fh = open(a.out, 'a', newline='')
    w = csv.writer(fh)
    if new:
        w.writerow(['dataset', 'split', 'label', 'path', 'sampled', 'fail_align', 'fail_crop', 'missed_frame_ids'])
    t0 = time.time()
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(work, todo, chunksize=1), 1):
            w.writerow(r); fh.flush()
            if i % 50 == 0 or i == len(todo):
                el = time.time() - t0
                print(f'{time.strftime("%H:%M:%S")} {i}/{len(todo)} videos, {el / 60:.1f} min, '
                      f'ETA {el / i * (len(todo) - i) / 60:.1f} min', flush=True)
    fh.close()
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
