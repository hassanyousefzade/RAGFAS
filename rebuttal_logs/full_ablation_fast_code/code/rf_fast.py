"""Fast RAGFAS training for Colab: same model code (ragfas package), same losses/metrics,
but (1) node features live in memory as uint8 (no per-frame .pt loading), (2) the fixed
468-node topology is applied as a dense 468x468 propagation matrix instead of PyG scatter
(ChebConv/SAGEConv maths unchanged, weights/state_dict unchanged), (3) several runs share one
process and one copy of the data.  Graph variants: mesh (paper), knn (fixed spatial k-NN with
the same number of edges), none (no edges: every node processed on its own).
"""
from __future__ import annotations

import contextlib, csv, io, lzma, math, os, sys, threading, queue, time, types
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_LM = 468
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get('RAGFAS_REPO', os.path.join(HERE, 'ragfas_repo'))
sys.path.insert(0, REPO)

from torch_geometric.nn import ChebConv, SAGEConv               # noqa: E402
from torch_geometric.nn.conv import MessagePassing              # noqa: E402
import ragfas.models.generator as gen_mod                       # noqa: E402
import ragfas.models.discriminator as disc_mod                  # noqa: E402
from ragfas.config import load_config                           # noqa: E402
from ragfas.models import RAGFAS                                # noqa: E402
from ragfas.losses import FocalLoss                             # noqa: E402


# ----------------------------------------------------------------------------- graph
def propagation_matrices(edge_index: torch.Tensor):
    """Dense 468x468 matrices that reproduce PyG ChebConv(K=2) Tx_1 and SAGEConv mean
    aggregation for this edge set (obtained by probing the PyG layers with the identity)."""
    I = torch.eye(N_LM, dtype=torch.float64)
    if edge_index.numel() == 0:
        z = torch.zeros(N_LM, N_LM)
        return z, z.clone()
    with torch.no_grad():
        cheb = ChebConv(N_LM, N_LM, K=2, bias=False).double()
        cheb.lins[0].weight.zero_(); cheb.lins[1].weight.copy_(I)
        Mc = cheb(I, edge_index)
        sage = SAGEConv(N_LM, N_LM, root_weight=False, bias=False).double()
        sage.lin_l.weight.copy_(I)
        Ms = sage(I, edge_index)
    return Mc, Ms                     # float64; cast in move_matrices


def knn_edge_index(mean_xy: np.ndarray, target_edges: int):
    """Symmetric spatial k-NN graph on the mean landmark layout; k chosen so that the number
    of directed edges is closest to the mesh (target_edges)."""
    d = ((mean_xy[:, None, :] - mean_xy[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    order = np.argsort(d, axis=1)
    best = None
    for k in range(2, 20):
        A = np.zeros((N_LM, N_LM), bool)
        A[np.repeat(np.arange(N_LM), k), order[:, :k].reshape(-1)] = True
        A |= A.T
        e = int(A.sum())
        if best is None or abs(e - target_edges) < abs(best[1] - target_edges):
            best = (k, e, A.copy())
    k, e, A = best
    src, dst = np.nonzero(A)
    return torch.tensor(np.stack([src, dst]), dtype=torch.long), k, e


def _cheb_forward(self, x, edge_index=None, *args, **kwargs):
    C = x.shape[-1]
    tx1 = torch.matmul(self._M, x.view(-1, N_LM, C)).view(-1, C)
    out = self.lins[0](x) + self.lins[1](tx1)
    if self.bias is not None:
        out = out + self.bias
    return out


def _sage_forward(self, x, edge_index=None, *args, **kwargs):
    C = x.shape[-1]
    agg = torch.matmul(self._M, x.view(-1, N_LM, C)).view(-1, C)
    out = self.lin_l(agg)
    if self.root_weight:
        out = out + self.lin_r(x)
    return out


def _dense_mean_pool(x, batch=None, size=None):
    return x.view(-1, N_LM, x.shape[-1]).mean(1)


def make_dense(model: nn.Module, Mc: torch.Tensor, Ms: torch.Tensor):
    """Swap PyG message passing for the dense propagation (same parameters)."""
    for m in model.modules():
        if isinstance(m, ChebConv):
            assert len(m.lins) == 2 and m.normalization == 'sym'
            m._M = Mc
            m.forward = types.MethodType(_cheb_forward, m)
        elif isinstance(m, SAGEConv):
            assert str(m.aggr) == 'mean' and not m.normalize and not m.project
            m._M = Ms
            m.forward = types.MethodType(_sage_forward, m)
        elif isinstance(m, MessagePassing):
            raise NotImplementedError(f'no dense version of {type(m).__name__}')
    gen_mod.global_mean_pool = _dense_mean_pool
    disc_mod.global_mean_pool = _dense_mean_pool
    return model


def move_matrices(model, device, dtype=torch.float32):
    for m in model.modules():
        if hasattr(m, '_M'):
            m._M = m._M.to(device=device, dtype=dtype)


# ----------------------------------------------------------------------------- model
def build_model(cfg, num_domains: int, seed=None) -> RAGFAS:
    """As train.py.  The original modules call torch.manual_seed(12345) in __init__, so the
    initial weights never depend on the run seed; with seed given, that call uses `seed`
    instead (a real seed study).  seed=None keeps the original behaviour."""
    m = cfg.model
    real = torch.manual_seed
    ctx = contextlib.nullcontext()
    if seed is not None:
        def fake(s):
            return real(int(seed) * 1000003 + int(s))
        torch.manual_seed = fake
    try:
        model = RAGFAS(
            in_channels=640, num_domains=num_domains, hidden_channels=m.hidden_channels,
            cheb_order=m.cheb_order, dropnode=m.dropnode,
            classifier_cfg={"tokens": m.classifier.tokens, "levels": m.classifier.levels,
                            "embed_dim": m.classifier.embed_dim, "num_layers": m.classifier.num_layers,
                            "num_heads": m.classifier.num_heads},
            region_cfg=m.region_head, discriminator_cfg=m.discriminator,
            grl_alpha=m.grl.alpha, grl_max_iter=m.grl.max_iter, grl_max_coeff=m.grl.max_coeff)
    finally:
        torch.manual_seed = real
    return model


def forward(model, x, drop_enabled, idx, need_adv=True, need_self=True, single=False):
    """RAGFAS.forward with the unused heads skipped (their loss weight is 0).
    The original classifier feeds [B,128,8] to a batch_first=False transformer, i.e. the
    attention runs over the B frames of the batch.  single=True gives every frame its own
    length-1 sequence (strict single-frame decision, same weights)."""
    taps = model.generator(x, None, None, drop_enabled)
    stacked = torch.stack([taps["h_final"], taps["h1"], taps["h5"], taps["h3"]], dim=2)
    stacked = F.dropout(stacked, p=model.classifier_dropout, training=model.training)
    if single:
        c = model.classifier
        z = c.project(stacked)                                    # [B,128,8]
        B = z.shape[0]
        z = c.encoder(z.reshape(1, -1, z.shape[-1]))              # seq=1, batch=B*128
        logit = c.head(z.reshape(B, -1))
    else:
        logit = model.classifier(stacked)
    dp = model.discriminator(taps["z1"], None, None, drop_enabled) if need_adv else None
    rl = model.region_head(taps["z1"], None, idx) if need_self else None
    return logit, dp, rl


def sample_node_indices(num_nodes: int, device):
    """ragfas.data.dataset.sample_node_indices (original rule)."""
    if num_nodes < 29952:
        out = torch.randint(0, int(num_nodes), (int(num_nodes) if num_nodes < 64 else 64,))
    else:
        out = torch.randint(0, 29952, (64,))
    return out.to(device)


# ----------------------------------------------------------------------------- metrics
def performances(scores: np.ndarray, labels: np.ndarray):
    """ragfas.metrics.performances_val on arrays: ACC, FPR, FRR, HTER, AUC."""
    from sklearn import metrics
    from sklearn.metrics import roc_curve, auc
    labels = labels.astype(int)
    fpr_arr, tpr_arr, thr = roc_curve(labels, scores, pos_label=1)
    auc_test = auc(fpr_arr, tpr_arr)
    fnr_arr = 1.0 - tpr_arr
    hter_arr = (fpr_arr + fnr_arr) / 2.0
    b = np.nanargmin(hter_arr)
    preds = (scores >= thr[b]).astype(int)
    return metrics.accuracy_score(labels, preds), fpr_arr[b], fnr_arr[b], hter_arr[b], auc_test


# ----------------------------------------------------------------------------- data
def feature_paths(feat_dir, name):
    one = os.path.join(feat_dir, f'{name}.u8')
    if os.path.exists(one):
        return [one]
    parts, k = [], 0
    while os.path.exists(os.path.join(feat_dir, f'{name}.part{k}.u8')):
        q = os.path.join(feat_dir, f'{name}.part{k}.u8')
        parts.append(os.path.realpath(q)); k += 1
    if not parts:
        raise FileNotFoundError(one)
    return parts


class FeatureSet:
    def __init__(self, feat_dir, name, device, on_gpu):
        meta = np.load(os.path.join(feat_dir, f'{name}_meta.npz'))
        self.rel, self.vid, self.dom_letter = meta['rel'], meta['vid'], meta['dom']
        self.y = torch.tensor(meta['y'].astype(np.int64))
        qp = np.load(os.path.join(feat_dir, 'qparams.npz'))
        self.lo = torch.tensor(qp['lo']).to(device)
        self.sc = torch.tensor(qp['sc']).to(device)
        # one file <name>.u8, or consecutive row blocks <name>.part0.u8, <name>.part1.u8, ...
        # (e.g. one block on disk and one in /dev/shm when no single disk has room)
        paths = feature_paths(feat_dir, name)
        mms = [np.load(q, mmap_mode='r') for q in paths]
        self.n = sum(m.shape[0] for m in mms)
        self.on_gpu = on_gpu
        self.parts = None
        self.gpu_rows, self.G = 0, None
        t = time.time()
        if on_gpu:
            self.X = torch.empty((self.n,) + mms[0].shape[1:], dtype=torch.uint8, device=device)
            step, o = 4096, 0
            for mm in mms:
                for s in range(0, mm.shape[0], step):
                    blk = np.ascontiguousarray(mm[s:s + step])
                    self.X[o + s:o + s + len(blk)].copy_(torch.from_numpy(blk))
                o += mm.shape[0]
        else:
            # memory-mapped: the OS page cache holds one copy shared by all processes
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                ts = [torch.from_numpy(m) for m in mms]
            if len(ts) == 1:
                self.X = ts[0]
                # RF_GPU_ROWS=R (train set only): rows [0,R) also live on the GPU, so only the rest
                # needs the page cache (for hosts whose RAM limit is smaller than the data)
                R = min(int(os.environ.get('RF_GPU_ROWS', '0')), self.n) if name.startswith('train') else 0
                if R > 0:
                    self.G = torch.empty((R,) + mms[0].shape[1:], dtype=torch.uint8, device=device)
                    for s in range(0, R, 4096):
                        e = min(s + 4096, R)
                        self.G[s:e].copy_(torch.from_numpy(np.ascontiguousarray(mms[0][s:e])))
                    self.gpu_rows = R
                    self.row_shape = mms[0].shape[1:]
                    print(f'  {name}: rows [0,{R}) on GPU ({R * 468 * 640 / 1e9:.1f} GB)', flush=True)
            else:
                self.X = None
                starts = np.cumsum([0] + [m.shape[0] for m in mms])
                self.parts = [(int(starts[i]), int(starts[i + 1]), ts[i]) for i in range(len(ts))]
                self.row_shape = mms[0].shape[1:]
        print(f'  {name}: {self.n} frames in {len(paths)} file(s) -> {"GPU" if on_gpu else "page cache (shared)"} '
              f'({self.n * 468 * 640 / 1e9:.1f} GB, {time.time() - t:.0f}s)', flush=True)
        self.device = device

    def select(self, b):
        """uint8 rows at indices b (CPU LongTensor); with gpu_rows, rows < gpu_rows are left
        unfilled here and taken from self.G on the GPU by fill_gpu_rows"""
        if self.gpu_rows:
            out = torch.empty((len(b),) + tuple(self.row_shape), dtype=torch.uint8)
            m = b >= self.gpu_rows
            if bool(m.any()):
                out[m] = torch.index_select(self.X, 0, b[m])
            return out
        if self.parts is None:
            return torch.index_select(self.X, 0, b)
        out = torch.empty((len(b),) + tuple(self.row_shape), dtype=torch.uint8)
        for lo, hi, P in self.parts:
            m = (b >= lo) & (b < hi)
            if bool(m.any()):
                out[m] = torch.index_select(P, 0, b[m] - lo)
        return out

    def rows(self, s, e):
        if self.parts is None:
            return self.X[s:e]
        return self.select(torch.arange(s, e))

    def dequant(self, xq):
        return (xq.to(torch.float32) * self.sc + self.lo).view(-1, 640)


class Prefetcher:
    """Background gather of the uint8 rows of each batch (only used when data is in RAM)."""
    def __init__(self, fs: FeatureSet, batches, depth=6):
        self.q = queue.Queue(depth)
        self.fs, self.batches = fs, batches
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        for b in self.batches:
            xq = self.fs.select(b).pin_memory()
            self.q.put(xq)
        self.q.put(None)

    def get(self):
        return self.q.get()


# ----------------------------------------------------------------------------- runs
class Run:
    def __init__(self, spec, args, train: FeatureSet, test: FeatureSet, graphs, device):
        name, seed, graph, ovs = spec
        self.name, self.seed, self.graph = name, int(seed), graph
        # 'single=1': train the classifier strictly single-frame (no attention across the batch)
        self.single = 'single=1' in ovs
        ovs = [o for o in ovs if o != 'single=1']
        cfg = load_config(os.path.join(REPO, 'configs', 'default.yaml'),
                          [f'train.epochs={args.epochs}', 'train.lr_schedule=' + args.lr_schedule,
                           f'train.lr_min_ratio={args.lr_min_ratio}'] + ovs)
        self.cfg, self.device = cfg, device
        self.out = os.path.join(args.out, name)
        os.makedirs(self.out, exist_ok=True)
        self.dom_names = sorted(set(train.dom_letter.tolist()))
        dmap = {d: i for i, d in enumerate(self.dom_names)}
        self.train_dom = torch.tensor([dmap[d] for d in train.dom_letter], device=device)
        self.model = build_model(cfg, len(self.dom_names),
                                 seed=None if args.legacy_init else self.seed)
        make_dense(self.model, *graphs[graph])
        self.model.to(device); move_matrices(self.model, device)
        t = cfg.train
        self.w_cls, self.w_adv, self.w_self = t.w_cls, t.w_adv, t.w_self
        self.enable_prob = cfg.model.dropnode.enable_prob
        self.opt = torch.optim.Adam(self.model.parameters(), lr=t.lr)
        if t.lr_schedule == 'cosine':
            self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.opt, T_max=t.epochs, eta_min=t.lr * t.lr_min_ratio)
        else:
            self.sched = torch.optim.lr_scheduler.StepLR(self.opt, step_size=t.lr_step, gamma=t.lr_gamma)
        self.focal = FocalLoss(gamma=t.focal_gamma)
        self.gen = torch.Generator().manual_seed(self.seed)            # data order
        self.nprng = np.random.RandomState(self.seed)                  # DropNode gate
        self.epoch = 0
        self.csv = os.path.join(self.out, 'metrics.csv')
        self.ckpt = os.path.join(self.out, 'ckpt.pt')
        self.scores = {}
        if os.path.exists(self.ckpt):
            s = torch.load(self.ckpt, map_location=device, weights_only=False)
            self.model.load_state_dict(s['model']); self.opt.load_state_dict(s['opt'])
            self.sched.load_state_dict(s['sched']); self.gen.set_state(s['gen'].cpu())
            self.nprng.set_state(s['np']); self.epoch = s['epoch']
            self.model.discriminator.grl.iter_num = s['grl_iter']
            sp = os.path.join(self.out, 'scores.npz')
            if os.path.exists(sp):
                self.scores = dict(np.load(sp))
            print(f'  {name}: resumed after epoch {self.epoch}', flush=True)
        with open(os.path.join(self.out, 'config.txt'), 'w') as f:
            f.write(f'{spec}\n{cfg}\n')

    @property
    def done(self):
        return self.epoch >= self.cfg.train.epochs

    def save(self):
        tmp = self.ckpt + '.tmp'
        torch.save({'model': self.model.state_dict(), 'opt': self.opt.state_dict(),
                    'sched': self.sched.state_dict(), 'gen': self.gen.get_state(),
                    'np': self.nprng.get_state(), 'epoch': self.epoch,
                    'grl_iter': self.model.discriminator.grl.iter_num}, tmp)
        os.replace(tmp, self.ckpt)
        buf = os.path.join(self.out, 'scores.tmp.npz')
        np.savez(buf, **self.scores)
        os.replace(buf, os.path.join(self.out, 'scores.npz'))


def train_epoch(runs, train: FeatureSet, region_onehot, bs, log_every=0, max_steps=0):
    """One epoch for every run; runs take their own batches and step in lock-step."""
    n = train.n
    steps = math.ceil(n / bs)
    perms, fetch = [], []
    for r in runs:
        p = torch.randperm(n, generator=r.gen)
        batches = [p[i * bs:(i + 1) * bs] for i in range(steps)]
        perms.append(batches)
        fetch.append(None if train.on_gpu else Prefetcher(train, batches))
        r.model.train()
        r.sums = torch.zeros(4, device=r.device)
    y_all = train.y.to(runs[0].device)
    t0 = time.time()
    for it in range(steps):
        if max_steps and it == max_steps:
            torch.cuda.synchronize()
            el = time.time() - t0
            print(f'BENCH {len(runs)} runs: {el / it * 1000:.1f} ms/iter -> one epoch of all runs '
                  f'{el / it * steps / 60:.2f} min', flush=True)
            sys.exit(0)
        for k, r in enumerate(runs):
            b = perms[k][it]
            bg = b.to(r.device, non_blocking=True)
            xq = train.X[bg] if train.on_gpu else fetch[k].get().to(r.device, non_blocking=True)
            if train.gpu_rows:
                m = bg < train.gpu_rows
                xq[m] = train.G[bg[m]]
            x = train.dequant(xq)
            B = b.numel()
            y = y_all[bg]
            drop = bool(r.nprng.binomial(1, r.enable_prob))
            idx = sample_node_indices(B * N_LM, r.device)
            need_adv, need_self = r.w_adv != 0, r.w_self != 0
            logit, dp, rl = forward(r.model, x, drop, idx, need_adv, need_self, single=r.single)
            loss_cls = F.binary_cross_entropy_with_logits(logit.squeeze(), y.float().squeeze())
            total = r.w_cls * loss_cls
            loss_adv = loss_self = torch.zeros((), device=r.device)
            if need_adv:
                dom = r.train_dom[bg]
                tgt = dom if dp.size(0) == B else dom.repeat_interleave(N_LM)
                loss_adv = r.focal(dp, tgt)
                total = total + r.w_adv * loss_adv
            if need_self:
                loss_self = F.cross_entropy(rl.squeeze(), region_onehot[idx % N_LM])
                total = total + r.w_self * loss_self
            r.opt.zero_grad(set_to_none=True)
            total.backward()
            r.opt.step()
            r.sums += torch.stack([total.detach(), loss_cls.detach(), loss_adv.detach(),
                                   loss_self.detach()]) * B
        if log_every and (it + 1) % log_every == 0:
            el = time.time() - t0
            print(f'    iter {it + 1}/{steps}  {el / (it + 1) * 1000:.0f} ms/iter (all runs)  '
                  f'epoch ETA {(steps - it - 1) * el / (it + 1) / 60:.1f} min', flush=True)
    return {r.name: (r.sums / n).tolist() for r in runs}, time.time() - t0


@torch.no_grad()
def evaluate(run: Run, test: FeatureSet, bs):
    """Evaluator.evaluate: list order, batches of bs (the classifier attends across the batch),
    sigmoid scores, video score = mean of its frames, HTER at the best threshold."""
    m = run.model
    m.eval()
    out = torch.empty(test.n, device=run.device)
    out1 = torch.empty(test.n, device=run.device)
    nb = 0
    for s in range(0, test.n, bs):
        e = min(s + bs, test.n)
        xq = test.X[s:e] if test.on_gpu else test.rows(s, e).to(run.device, non_blocking=True)
        x = test.dequant(xq)
        logit, _, _ = forward(m, x, False, None, False, False)
        out[s:e] = torch.sigmoid(logit.reshape(-1))
        logit1, _, _ = forward(m, x, False, None, False, False, single=True)
        out1[s:e] = torch.sigmoid(logit1.reshape(-1))
        nb += 1
    if run.w_adv != 0:     # the original evaluation also ran the discriminator (GRL counter)
        m.discriminator.grl.iter_num += nb
    y = test.y.numpy()
    vids, inv = np.unique(test.vid, return_inverse=True)
    vy = np.bincount(inv, weights=y) / np.bincount(inv)
    res, keep = {}, None
    for tag, o in (('', out), ('sf_', out1)):
        f = o.cpu().numpy()
        fm = performances(f, y)
        vs = np.bincount(inv, weights=f) / np.bincount(inv)
        pm = performances(vs, vy)
        res.update({f'{tag}frame_acc': fm[0], f'{tag}frame_hter': fm[3], f'{tag}frame_auc': fm[4],
                    f'{tag}person_acc': pm[0], f'{tag}person_hter': pm[3], f'{tag}person_auc': pm[4]})
        if keep is None:
            keep = (f, vs)
    return keep[0], keep[1], res


def region_targets(device):
    colors = np.load(os.path.join(REPO, 'assets', 'landmark_colors.npy')).reshape(-1)
    classes = np.unique(colors)
    idx = np.searchsorted(classes, colors)
    return F.one_hot(torch.as_tensor(idx), len(classes)).float().to(device)


def mean_layout(lm_dir, rel_list):
    want = set(str(r)[:-4] + '.npy' for r in rel_list)
    acc, n = np.zeros((N_LM, 2)), 0
    for f in sorted(os.listdir(lm_dir)):
        if not f.endswith('_landmarks.npz.xz'):
            continue
        d = np.load(io.BytesIO(lzma.decompress(open(os.path.join(lm_dir, f), 'rb').read())))
        for nm, l in zip(d['names'], d['lm']):
            if str(nm) in want:
                acc += l; n += 1
    return acc / max(n, 1)
