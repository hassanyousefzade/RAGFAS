"""RAGFAS node features on Colab, computed exactly like preprosses_for_V3_code.ipynb:
Keras DenseNet121(40x40, include_top=False) + dense_net_model.h5, densenet.preprocess_input,
GAP(conv3_block12_concat) | GAP(conv2_block2_concat) -> 640 features per 40x40 landmark patch.

Speed-ups (same maths): JPEG decode in threads, patch gather + DenseNet on the GPU, many frames
per call.  Output is uint8 with one affine scale per feature channel (rel. error ~0.4 %), so the
whole OM->C set (174k frames) fits in RAM:

  <out>/<name>.u8        uint8 memmap [N, 468, 640]
  <out>/<name>_meta.npz  rel (jpg paths), y (1 live), dom (letter), vid (video folder)
  <out>/qparams.npz      lo, sc (640,)  ->  x = u8 * sc + lo

Usage:
  python rf_extract.py --crops /content/crops --lm-dir /content/pkg --h5 dense_net_model.h5 \
      --out /content/feats --lists train_O_M=graph_train_O_M.txt test_C=graph_test_C.txt \
      [--check /content/ref_pt]
"""
import argparse, glob, io, lzma, os, sys, time, threading, queue
import numpy as np
import cv2

K = 20                      # kernel_size of the notebook (patch = 2K x 2K)
N_LM = 468
SERVER_B = '/media/hassan-hossein/B660FEE360FEA8EF/'
FRAMES_PER_CALL = 32        # 32 x 468 = 14976 patches per DenseNet call


def label_of(folder):
    parts = folder.split('_')
    if 'live' in parts or 'real' in parts:
        return 1
    if 'spoof' in parts or 'attack' in parts:
        return 0
    raise ValueError(folder)


def domain_of(rel):
    for part in rel.split('/'):
        low = part.lower()
        for key, letter in (('oulu', 'O'), ('casia', 'C'), ('msu', 'M'), ('replay', 'I')):
            if key in low:
                return letter
    raise ValueError(rel)


def read_list(path):
    rel = []
    for line in open(path):
        p = line.strip().strip('"').split(',')[0].strip()
        if not p:
            continue
        if p.startswith(SERVER_B):
            p = p[len(SERVER_B):]
        if p.endswith('.pt'):
            p = p[:-3]
        rel.append(p)                       # e.g. oulu/preposess/<video>/cropped_0000.jpg
    return rel


def load_landmarks(lm_dir):
    table = {}
    for f in sorted(glob.glob(os.path.join(lm_dir, '*_landmarks.npz.xz'))):
        d = np.load(io.BytesIO(lzma.decompress(open(f, 'rb').read())))
        for n, l in zip(d['names'], d['lm']):
            table[str(n)[:-4] + '.jpg'] = l        # int16, = round(clip(x,0,256)+K) - K
        print(f'  {os.path.basename(f)}: {len(d["names"])} frames', flush=True)
    return table


def build_tf(h5):
    import tensorflow as tf
    for g in tf.config.list_physical_devices('GPU'):
        tf.config.experimental.set_memory_growth(g, True)
    try:
        import tf_keras as keras                 # Keras 2 API, as in the original notebook
    except ImportError:
        keras = tf.keras
    model = keras.applications.DenseNet121(input_shape=(2 * K, 2 * K, 3), weights=None, include_top=False)
    fe = keras.Model(inputs=model.input, outputs=[model.get_layer('conv2_block2_concat').output,
                                                   model.get_layer('conv3_block12_concat').output])
    fe.load_weights(h5)
    fe.trainable = False
    pre = keras.applications.densenet.preprocess_input
    S = 256 + 2 * K                              # padded image side
    off = tf.range(-K, K)

    @tf.function(input_signature=[tf.TensorSpec([None, 256, 256, 3], tf.uint8),
                                  tf.TensorSpec([None, N_LM, 2], tf.int32)])
    def feats(img, lm):
        F = tf.shape(img)[0]
        pad = tf.pad(img, [[0, 0], [K, K], [K, K], [0, 0]])               # zero padding as np.pad
        c = lm + K                                                        # patch centres (x, y)
        ys = c[:, :, 1, None] + off                                       # [F,468,2K]
        xs = c[:, :, 0, None] + off
        idx = ys[:, :, :, None] * S + xs[:, :, None, :]                   # [F,468,2K,2K]
        flat = tf.reshape(pad, [F, S * S, 3])
        p = tf.gather(flat, tf.reshape(idx, [F, -1]), batch_dims=1)       # [F,468*4K^2,3]
        p = tf.reshape(p, [F * N_LM, 2 * K, 2 * K, 3])
        x = pre(tf.cast(p, tf.float32))
        a, b = fe(x, training=False)
        out = tf.concat([tf.reduce_mean(b, [1, 2]), tf.reduce_mean(a, [1, 2])], 1)   # [512 | 128]
        return tf.reshape(out, [F, N_LM, 640])
    return feats


def frame_stream(rel, crops, lms, n_threads=8, depth=6):
    """Yields (start, imgs uint8 [F,256,256,3], lm int32 [F,468,2]) in list order."""
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(n_threads)

    def load(i):
        img = cv2.imread(os.path.join(crops, rel[i]))
        if img is None:
            raise FileNotFoundError(rel[i])
        if img.shape[:2] != (256, 256):
            raise ValueError(f'{rel[i]} has shape {img.shape}')
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    q = queue.Queue(depth)

    def producer():
        for s in range(0, len(rel), FRAMES_PER_CALL):
            ids = range(s, min(s + FRAMES_PER_CALL, len(rel)))
            imgs = np.stack(list(pool.map(load, ids)))
            lm = np.stack([lms[rel[i]] for i in ids]).astype(np.int32)
            q.put((s, imgs, lm))
        q.put(None)
    threading.Thread(target=producer, daemon=True).start()
    while True:
        item = q.get()
        if item is None:
            return
        yield item


def calibrate(feats, rel_all, crops, lms, n=1536, seed=0):
    rng = np.random.RandomState(seed)
    pick = sorted(rng.choice(len(rel_all), min(n, len(rel_all)), replace=False))
    sub = [rel_all[i] for i in pick]
    mins, maxs = [], []
    for _, imgs, lm in frame_stream(sub, crops, lms):
        f = feats(imgs, lm).numpy()
        mins.append(f.min((0, 1))); maxs.append(f.max((0, 1)))
    lo, hi = np.min(mins, 0), np.max(maxs, 0)
    m = 0.05 * (hi - lo)                       # margin for values beyond the calibration sample
    lo, hi = lo - m, hi + m
    sc = np.maximum((hi - lo) / 255.0, 1e-12)
    return lo.astype(np.float32), sc.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--crops', required=True)
    ap.add_argument('--lm-dir', required=True)
    ap.add_argument('--h5', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--lists', nargs='+', required=True, help='name=list.txt ...')
    ap.add_argument('--check', default=None, help='folder with original .pt files (rel paths) to compare')
    ap.add_argument('--limit', type=int, default=0, help='debug: only the first N frames of each list')
    ap.add_argument('--check-only', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    print('loading landmarks', flush=True)
    lms = load_landmarks(a.lm_dir)
    feats = build_tf(a.h5)

    if a.check:
        import torch
        pts = sorted(glob.glob(os.path.join(a.check, '**', '*.jpg.pt'), recursive=True))
        rel = [os.path.relpath(p, a.check).replace('\\', '/')[:-3] for p in pts]
        worst = 1.0
        if not pts:
            sys.exit(f'CHECK FAILED: no *.jpg.pt reference files under {a.check}')
        for (s, imgs, lm) in frame_stream(rel, a.crops, lms):
            f = feats(imgs, lm).numpy()
            for j in range(len(imgs)):
                g = torch.load(pts[s + j], weights_only=False)
                ref = g.x.numpy()
                rel_err = np.linalg.norm(f[j] - ref) / np.linalg.norm(ref)
                cos = (f[j] * ref).sum(1) / (np.linalg.norm(f[j], axis=1) * np.linalg.norm(ref, axis=1) + 1e-12)
                ok_y = int(g.y) == label_of(rel[s + j].split('/')[-2])
                worst = min(worst, cos.min())
                print(f'  CHECK {rel[s + j]}: rel.err {rel_err:.2e}  min cos {cos.min():.6f}  label ok {ok_y}')
        print(f'CHECK worst node cosine = {worst:.6f}  ({"OK" if worst > 0.999 else "MISMATCH"})', flush=True)
        if a.check_only:
            return

    lists = dict(x.split('=', 1) for x in a.lists)
    rels = {n: read_list(p)[:a.limit] if a.limit else read_list(p) for n, p in lists.items()}
    qp = os.path.join(a.out, 'qparams.npz')
    if os.path.exists(qp):
        d = np.load(qp); lo, sc = d['lo'], d['sc']
    else:
        lo, sc = calibrate(feats, [r for v in rels.values() for r in v], a.crops, lms)
        np.savez(qp, lo=lo, sc=sc)
    print(f'quantisation ready ({time.time() - t0:.0f}s)', flush=True)

    for name, rel in rels.items():
        path = os.path.join(a.out, f'{name}.u8')
        done_flag = path + '.done'
        if os.path.exists(done_flag):
            print(f'{name}: already done'); continue
        y = np.array([label_of(r.split('/')[-2]) for r in rel], np.int8)
        dom = np.array([domain_of(r) for r in rel])
        vid = np.array([r.split('/')[-2] for r in rel])
        np.savez(os.path.join(a.out, f'{name}_meta.npz'), rel=np.array(rel), y=y, dom=dom, vid=vid)
        mm = np.lib.format.open_memmap(path, mode='w+', dtype=np.uint8, shape=(len(rel), N_LM, 640))
        clipped, t1 = 0, time.time()
        for s, imgs, lm in frame_stream(rel, a.crops, lms):
            f = feats(imgs, lm).numpy()
            qf = np.round((f - lo) / sc)
            clipped += int(((qf < 0) | (qf > 255)).sum())
            mm[s:s + len(f)] = np.clip(qf, 0, 255).astype(np.uint8)
            if (s // FRAMES_PER_CALL) % 200 == 0:
                done = s + len(f); el = time.time() - t1
                print(f'  {name}: {done}/{len(rel)} frames  {done / el:.0f} fr/s  '
                      f'ETA {(len(rel) - done) / max(done / el, 1e-9) / 60:.1f} min', flush=True)
        mm.flush(); del mm
        open(done_flag, 'w').write('ok')
        print(f'{name}: {len(rel)} frames in {(time.time() - t1) / 60:.1f} min, '
              f'clipped values {clipped / (len(rel) * N_LM * 640):.2e}', flush=True)
    print(f'ALL DONE in {(time.time() - t0) / 60:.1f} min')


if __name__ == '__main__':
    main()
