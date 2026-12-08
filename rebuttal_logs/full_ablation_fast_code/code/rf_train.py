"""Train several RAGFAS runs in one process on in-memory uint8 features (see rf_fast.py).

  python rf_train.py --feats /content/feats --out /content/drive/MyDrive/RAGFAS_raw/colab_runs \
      --lm-dir /content/pkg --epochs 50 \
      --run full_s42:42:mesh: --run global_s42:42:mesh:model.discriminator.pooling=global_mlp

A run is  name:seed:graph:override,override  (graph = mesh | knn | none).  Finished runs are
skipped and interrupted runs resume from their last epoch (state saved after every epoch).
"""
import argparse, csv, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rf_fast as R  # noqa: E402

COLS = ['epoch', 'train_total', 'train_cls', 'train_adv', 'train_self', 'lr', 'test_frame_acc',
        'test_frame_hter', 'test_frame_auc', 'test_person_acc', 'test_person_hter', 'test_person_auc',
        'sf_frame_hter', 'sf_frame_auc', 'sf_person_hter', 'sf_person_auc']


def parse_run(s):
    name, seed, graph, ovs = s.split(':', 3)
    assert graph in ('mesh', 'knn', 'none'), graph
    return name, int(seed), graph, [o for o in ovs.split(',') if o]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--feats', required=True)
    ap.add_argument('--train', default='train_O_M')
    ap.add_argument('--test', default='test_C')
    ap.add_argument('--out', required=True)
    ap.add_argument('--lm-dir', default=None, help='landmark npz.xz folder (needed for knn)')
    ap.add_argument('--edge-index', default=os.path.join(R.HERE, 'edge_index.npy'))
    ap.add_argument('--run', action='append', required=True)
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--lr-schedule', default='cosine')
    ap.add_argument('--lr-min-ratio', type=float, default=0.01)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--legacy-init', action='store_true',
                    help='original fixed init (torch.manual_seed(12345) in every module)')
    ap.add_argument('--data-on', default='auto', choices=['auto', 'gpu', 'cpu'])
    ap.add_argument('--log-every', type=int, default=500)
    ap.add_argument('--max-epochs-now', type=int, default=0, help='stop after this many epochs')
    ap.add_argument('--bench-steps', type=int, default=0, help='time this many training steps and exit')
    a = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device('cuda')
    specs = [parse_run(s) for s in a.run]
    os.makedirs(a.out, exist_ok=True)

    # ---- data placement: everything on the GPU when it fits (with room for the models)
    tr_bytes = sum(os.path.getsize(q) for q in R.feature_paths(a.feats, a.train))
    te_bytes = sum(os.path.getsize(q) for q in R.feature_paths(a.feats, a.test))
    free = torch.cuda.mem_get_info()[0]
    need = tr_bytes + te_bytes + (3 + 2.0 * len(specs)) * 2**30
    on_gpu = a.data_on == 'gpu' or (a.data_on == 'auto' and need < free)
    print(f'GPU {torch.cuda.get_device_name()} free {free / 2**30:.0f} GiB; data '
          f'{(tr_bytes + te_bytes) / 2**30:.0f} GiB -> {"GPU" if on_gpu else "RAM"}', flush=True)
    train = R.FeatureSet(a.feats, a.train, dev, on_gpu)
    test = R.FeatureSet(a.feats, a.test, dev, on_gpu or te_bytes + 2**31 < free - (tr_bytes if on_gpu else 0))

    # ---- graphs
    ei = torch.tensor(np.load(a.edge_index), dtype=torch.long)
    graphs = {'mesh': R.propagation_matrices(ei)}
    if any(s[2] == 'knn' for s in specs):
        xy = R.mean_layout(a.lm_dir, train.rel)
        kei, k, e = R.knn_edge_index(xy, ei.shape[1])
        print(f'knn graph: k={k}, {e} directed edges (mesh {ei.shape[1]})', flush=True)
        np.save(os.path.join(a.out, 'knn_edge_index.npy'), kei.numpy())
        graphs['knn'] = R.propagation_matrices(kei)
    if any(s[2] == 'none' for s in specs):
        graphs['none'] = R.propagation_matrices(torch.zeros(2, 0, dtype=torch.long))

    region = R.region_targets(dev)
    runs = [R.Run(s, a, train, test, graphs, dev) for s in specs]
    seed_all = sum(r.seed for r in runs) + 7
    torch.manual_seed(seed_all); np.random.seed(seed_all)
    for r in runs:
        r.model.to(dev)
    print(f'{len(runs)} runs: ' + ', '.join(f'{r.name}(ep {r.epoch})' for r in runs), flush=True)

    n_now = 0
    while True:
        active = [r for r in runs if not r.done]
        if not active or (a.max_epochs_now and n_now >= a.max_epochs_now):
            break
        stats, t_train = R.train_epoch(active, train, region, a.bs, a.log_every, a.bench_steps)
        t1 = time.time()
        for r in active:
            f, vs, m = R.evaluate(r, test, a.bs)
            lr = r.opt.param_groups[0]['lr']
            r.epoch += 1
            row = [r.epoch, *stats[r.name], lr, m['frame_acc'], m['frame_hter'], m['frame_auc'],
                   m['person_acc'], m['person_hter'], m['person_auc'],
                   m['sf_frame_hter'], m['sf_frame_auc'], m['sf_person_hter'], m['sf_person_auc']]
            new = not os.path.exists(r.csv)
            with open(r.csv, 'a', newline='') as fh:
                w = csv.writer(fh)
                if new:
                    w.writerow(COLS)
                w.writerow(row)
            r.scores[f'frame_e{r.epoch}'] = f.astype(np.float16)
            r.scores[f'video_e{r.epoch}'] = vs.astype(np.float32)
            r.sched.step()
            r.save()
            print(f'[{r.name}] ep {r.epoch}/{r.cfg.train.epochs} lr {lr:.2e} | loss {stats[r.name][0]:.4f} '
                  f'cls {stats[r.name][1]:.4f} adv {stats[r.name][2]:.4f} self {stats[r.name][3]:.4f} | '
                  f'video HTER {100 * m["person_hter"]:.2f} AUC {100 * m["person_auc"]:.2f} | '
                  f'frame HTER {100 * m["frame_hter"]:.2f} AUC {100 * m["frame_auc"]:.2f} | '
                  f'single-frame video HTER {100 * m["sf_person_hter"]:.2f} AUC {100 * m["sf_person_auc"]:.2f}', flush=True)
        n_now += 1
        print(f'== epoch done: train {t_train / 60:.1f} min, eval+save {(time.time() - t1) / 60:.1f} min '
              f'for {len(active)} runs', flush=True)
    print('ALL RUNS DONE' if all(r.done for r in runs) else 'stopped', flush=True)


if __name__ == '__main__':
    main()
