"""Reimplementation of Adil et al. (2025), 'A Novel Transfer Learning-Based OFDM Receiver Design for Enhanced
Underwater Acoustic Communication' (J. Mar. Sci. Eng. 13, 1284), plus the proposed improvement:
pilot-supervised (label-free) adaptation.

Source domain : five Watermark channels (BCH1, NOF1, NCS1, KAU1, KAU2), as in the paper.
Target domain : 'red' channel of the open Underwater Acoustic Channel Library (Singapore, 3 hydrophones),
                standing in for the unpublished Qingdao Lake data.
"""
import argparse, json, os, time
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, matthews_corrcoef,
                             roc_auc_score, confusion_matrix)

from ofdm_tl.ofdm import OFDMConfig, add_awgn, features, labels, ls_receiver, LMMSE, OMP
from ofdm_tl.data import build_source, build_target
from ofdm_tl.experiment import make_xy, split
from ofdm_tl.models import PaperCNN, FCNN, train, predict_proba, DEVICE

p = argparse.ArgumentParser()
p.add_argument('--wm_root', default='data/Watermark')
p.add_argument('--target', default='data/red_1.mat')
p.add_argument('--out', default='results')
p.add_argument('--stride1', type=int, default=10)        # paper: conv1 stride 10
p.add_argument('--pre_epochs', type=int, default=20)     # paper: 20
p.add_argument('--ft_epochs', type=int, default=150)     # paper: 150
p.add_argument('--sym_per_channel', type=int, default=120)
p.add_argument('--stages', default='pretrain,classical,main,efficiency,noise')
p.add_argument('--seeds', type=int, default=3)
p.add_argument('--ft_max', type=int, default=0)      # cap on fine-tuning samples (memory; 0 = no cap)
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
torch.set_num_threads(os.cpu_count())
cfg = OFDMConfig()
PRE_SNR = [-5, 5, 15]                  # paper: pre-training SNRs
TEST_SNR = [-10, -5, 0, 5, 10, 15]     # paper: SNR -10:5:15 dB
tag = f's{args.stride1}'
R = {}                                  # results
res_path = os.path.join(args.out, f'results_{tag}.json')
if os.path.exists(res_path):
    R = json.load(open(res_path))


def save():
    json.dump(R, open(res_path, 'w'), indent=1)


def metrics(y, p_hat, prob=None):
    d = dict(ber=float(np.mean(p_hat != y)), accuracy=accuracy_score(y, p_hat),
             precision=precision_score(y, p_hat, zero_division=0), recall=recall_score(y, p_hat, zero_division=0),
             f1=f1_score(y, p_hat, zero_division=0), mcc=matthews_corrcoef(y, p_hat),
             confusion=confusion_matrix(y, p_hat).tolist())
    if prob is not None:
        d['auc'] = roc_auc_score(y, prob)
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in d.items()}


# ------------------------------------------------------------------ data
src = build_source(cfg, args.wm_root, args.sym_per_channel, cache=os.path.join('cache', 'source.npz'))
tgt = build_target(cfg, args.target, cache=os.path.join('cache', 'target_red.npz'))
Ya, Xa, Ha = tgt['adapt']
Yt, Xt, Ht = tgt['test']
n_hyd = 3
sym_per_hyd = len(Ya) // n_hyd

# ------------------------------------------------------------------ 1. pre-training on Watermark
model_path = os.path.join(args.out, f'pretrained_{tag}.pt')
if 'pretrain' in args.stages or not os.path.exists(model_path):
    rng = np.random.default_rng(0)
    Xs, ys = [], []
    for c, (Y, X, H) in src.items():
        for which in ('data', 'pilot'):                  # pilot-position examples cost nothing at the source
            F, l, _ = make_xy(cfg, Y, X, PRE_SNR, rng, which)
            Xs.append(F); ys.append(l)
    Xs, ys = np.concatenate(Xs), np.concatenate(ys)
    tr, va = split(len(Xs), 0.2, rng)                    # paper: 80 % train / 20 % validation
    print('pre-training samples', len(tr), flush=True)
    net = PaperCNN(stride1=args.stride1)
    t0 = time.time()
    hist = train(net, Xs[tr], ys[tr], Xs[va], ys[va], epochs=args.pre_epochs, lr=0.01, step=5, gamma=0.5, bs=4096)
    R['pretrain'] = dict(history=hist, seconds=time.time() - t0, n_train=int(len(tr)),
                         params=int(sum(q.numel() for q in net.parameters())))
    # per-source-channel validation accuracy (all SNRs)
    torch.save(net.state_dict(), model_path)
    del Xs, ys
    save()


def load_pre():
    net = PaperCNN(stride1=args.stride1)
    net.load_state_dict(torch.load(model_path, map_location='cpu'))
    return net


@torch.no_grad()
def conv_feats(net, X):
    net.eval().to(DEVICE)
    return torch.cat([net.features(torch.from_numpy(X[a:a + 65536]).to(DEVICE).unsqueeze(1)).cpu()
                      for a in range(0, len(X), 65536)]).numpy()


class Head(torch.nn.Module):
    def __init__(self, net):
        super().__init__(); self.head = net.head
    def forward(self, z):
        return self.head(z)


def finetune_head(net, X, y, seed, epochs=None):
    """Paper's TL step: convolutional layers frozen, fully connected layers trained (lr 0.01, piecewise decay).
    The frozen conv outputs are computed once (identical result, much faster)."""
    rng = np.random.default_rng(seed)
    if args.ft_max and len(X) > args.ft_max:             # memory cap (used only for the stride-1 ablation)
        keep = rng.choice(len(X), args.ft_max, replace=False)
        X, y = X[keep], y[keep]
    tr, va = split(len(X), 0.2, rng)                     # paper: fine-tuning data split 80/20
    Z = conv_feats(net, X)
    h = Head(net)
    hist = train(h, Z[tr], y[tr], Z[va], y[va], epochs=epochs or args.ft_epochs, lr=0.01, step=30, gamma=0.5,
                 patience=20, seed=seed, verbose=False, bs=2048)
    return hist


def train_scratch(make, X, y, seed, epochs=40):
    rng = np.random.default_rng(seed)
    tr, va = split(len(X), 0.2, rng)
    net = make()
    train(net, X[tr], y[tr], X[va], y[va], epochs=epochs, lr=0.01, step=10, gamma=0.5, patience=8, seed=seed,
          verbose=False, bs=4096)
    return net


def select_symbols(arrs, n_per_hyd):
    """First n_per_hyd adaptation symbols of every hydrophone (time order)."""
    idx = np.concatenate([np.arange(h * sym_per_hyd, h * sym_per_hyd + n_per_hyd) for h in range(n_hyd)])
    return tuple(a[idx] for a in arrs)


def test_all(predict, noise_fn=None, seed=123):
    """BER per test SNR + full metrics at every SNR. predict(Yn, snr) -> (hard bits, prob or None)."""
    rng = np.random.default_rng(seed)
    y = labels(cfg, Xt)
    out = {}
    for snr in TEST_SNR:
        Yn = noise_fn(Yt, snr, rng) if noise_fn else add_awgn(Yt, snr, rng)
        hard, prob = predict(Yn, snr)
        out[str(snr)] = metrics(y, hard, prob)
    return out


def nn_predict(net):
    def f(Yn, snr):
        pr = predict_proba(net, features(cfg, Yn, 'data'))
        return (pr > 0.5).astype(np.int64), pr
    return f


# ------------------------------------------------------------------ 2. main comparison (paper Fig. 24-28)
if 'classical' in args.stages:
    M = R.setdefault('main', {})
    lm = LMMSE(cfg, Ha)                                   # channel statistics from the target adaptation half
    om = OMP(cfg, max_delay_taps=180, n_paths=24)
    print('classical receivers', flush=True)
    M['LS'] = test_all(lambda Yn, s: (ls_receiver(cfg, Yn), None))
    M['MMSE'] = test_all(lambda Yn, s: (lm(Yn, s), None))
    M['OMP'] = test_all(lambda Yn, s: (om(Yn), None))
    save()

if 'main' in args.stages:
    M = R.setdefault('main', {})
    rng = np.random.default_rng(7)
    Xd, yd, _ = make_xy(cfg, Ya, Xa, PRE_SNR, rng, 'data')     # labelled target data (what the paper uses)
    Xp, yp, _ = make_xy(cfg, Ya, Xa, PRE_SNR, rng, 'pilot')    # pilots only (known to any receiver)
    for seed in range(args.seeds):
        print('seed', seed, flush=True)
        net = load_pre()
        M.setdefault('No TL (pre-trained only)', {})[str(seed)] = test_all(nn_predict(net))
        net = load_pre(); t0 = time.time(); finetune_head(net, Xd, yd, seed)
        M.setdefault('TL, labelled data (paper)', {})[str(seed)] = test_all(nn_predict(net))
        M.setdefault('_time', {})['TL'] = time.time() - t0
        net = load_pre(); t0 = time.time(); finetune_head(net, Xp, yp, seed)
        M.setdefault('TL, pilots only (proposed)', {})[str(seed)] = test_all(nn_predict(net))
        M['_time']['TL-pilot'] = time.time() - t0
        net = train_scratch(lambda: PaperCNN(stride1=args.stride1), Xd, yd, seed)
        M.setdefault('CNN, target data only', {})[str(seed)] = test_all(nn_predict(net))
        net = train_scratch(FCNN, Xd, yd, seed)
        M.setdefault('FC-NN, target data only', {})[str(seed)] = test_all(nn_predict(net))
        save()

# ------------------------------------------------------------------ 2b. TL variants only (cheap ablation)
if 'tlonly' in args.stages:
    M = R.setdefault('main', {})
    rng = np.random.default_rng(7)
    Xd, yd, _ = make_xy(cfg, Ya, Xa, PRE_SNR, rng, 'data')
    Xp, yp, _ = make_xy(cfg, Ya, Xa, PRE_SNR, rng, 'pilot')
    seed = 0
    if 'No TL (pre-trained only)' not in M:
        M['No TL (pre-trained only)'] = {'0': test_all(nn_predict(load_pre()))}; save(); print('noTL', flush=True)
    if 'TL, labelled data (paper)' not in M:
        net = load_pre(); finetune_head(net, Xd, yd, seed)
        M['TL, labelled data (paper)'] = {'0': test_all(nn_predict(net))}; save(); print('TL', flush=True)
    if 'TL, pilots only (proposed)' not in M:
        net = load_pre(); finetune_head(net, Xp, yp, seed)
        M['TL, pilots only (proposed)'] = {'0': test_all(nn_predict(net))}; save(); print('TL-pilot', flush=True)

# ------------------------------------------------------------------ 3. data efficiency (how much target data?)
if 'efficiency' in args.stages:
    E = R.setdefault('efficiency', {})
    for n in [1, 2, 5, 10, 25, sym_per_hyd]:
        Ya_n, Xa_n = select_symbols((Ya, Xa), n)
        for seed in range(args.seeds):
            rng = np.random.default_rng(100 + seed)
            Xd, yd, _ = make_xy(cfg, Ya_n, Xa_n, PRE_SNR, rng, 'data')
            Xp, yp, _ = make_xy(cfg, Ya_n, Xa_n, PRE_SNR, rng, 'pilot')
            for name, (X_, y_) in {'TL, labelled data (paper)': (Xd, yd), 'TL, pilots only (proposed)': (Xp, yp)}.items():
                net = load_pre(); finetune_head(net, X_, y_, seed)
                r = test_all(nn_predict(net))
                E.setdefault(name, {}).setdefault(str(n), []).append({s: r[s]['ber'] for s in r})
            net = train_scratch(lambda: PaperCNN(stride1=args.stride1), Xd, yd, seed)
            r = test_all(nn_predict(net))
            E.setdefault('CNN, target data only', {}).setdefault(str(n), []).append({s: r[s]['ber'] for s in r})
            print('efficiency n', n, 'seed', seed, flush=True)
            save()

# ------------------------------------------------------------------ 4. realistic ocean noise (pink / impulsive)
if 'noise' in args.stages:
    from ofdm_tl.noise import make_noise_fn
    Nz = R.setdefault('noise', {})
    rng = np.random.default_rng(9)
    Xd, yd, _ = make_xy(cfg, Ya, Xa, PRE_SNR, rng, 'data')
    Xp, yp, _ = make_xy(cfg, Ya, Xa, PRE_SNR, rng, 'pilot')
    for kind in ['pink', 'impulsive']:
        nf = make_noise_fn(cfg, kind)
        Nz.setdefault(kind, {})['LS'] = test_all(lambda Yn, s: (ls_receiver(cfg, Yn), None), noise_fn=nf)
        net = load_pre(); finetune_head(net, Xd, yd, 0)
        Nz[kind]['TL, labelled data (paper)'] = test_all(nn_predict(net), noise_fn=nf)
        net = load_pre(); finetune_head(net, Xp, yp, 0)
        Nz[kind]['TL, pilots only (proposed)'] = test_all(nn_predict(net), noise_fn=nf)
        # proposed, adapted with the same kind of noise on the pilots (receiver sees the real noise)
        Xpn, ypn, _ = make_xy(cfg, Ya, Xa, PRE_SNR, rng, 'pilot', noise_fn=nf)
        net = load_pre(); finetune_head(net, Xpn, ypn, 0)
        Nz[kind]['TL, pilots only, in-situ noise (proposed)'] = test_all(nn_predict(net), noise_fn=nf)
        print('noise', kind, flush=True)
        save()
print('done')
