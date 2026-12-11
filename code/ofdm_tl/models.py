"""Receivers that classify each BPSK bit from its 46-value feature vector."""
import numpy as np
import torch
import torch.nn as nn

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class PaperCNN(nn.Module):
    """CNN of Table 1 (Adil et al., 2025): conv1 1x5/8 (stride s1), conv2 1x5/16, conv3 1x3/16, conv4 1x3/32,
    conv5 1x3/32, each + ReLU ('same' padding as in MATLAB); fc1 64 + BN + ReLU + dropout 0.2,
    fc2 32 + BN + ReLU + dropout, fc3 32 + ReLU + dropout, fc4 2 (softmax in the loss)."""
    def __init__(self, n_in=46, stride1=10, p_drop=0.2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 8, 5, stride=stride1, padding=2), nn.ReLU(),
            nn.Conv1d(8, 16, 5, padding=2), nn.ReLU(),
            nn.Conv1d(16, 16, 3, padding=1), nn.ReLU(),
            nn.Conv1d(16, 32, 3, padding=1), nn.ReLU(),
            nn.Conv1d(32, 32, 3, padding=1), nn.ReLU(),
            nn.Flatten())
        with torch.no_grad():
            n_flat = self.features(torch.zeros(1, 1, n_in)).shape[1]
        self.head = nn.Sequential(
            nn.Linear(n_flat, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(p_drop),
            nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Dropout(p_drop),
            nn.Linear(32, 32), nn.ReLU(), nn.Dropout(p_drop),
            nn.Linear(32, 2))

    def forward(self, x):
        return self.head(self.features(x.unsqueeze(1)))


class FCNN(nn.Module):
    """Five fully connected layers (FC-NN baseline, after Ye et al. / Zhang et al.)."""
    def __init__(self, n_in=46):
        super().__init__()
        self.features = nn.Identity()
        self.head = nn.Sequential(nn.Linear(n_in, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(),
                                  nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, x):
        return self.head(x)


def _batches(n, bs, rng):
    idx = rng.permutation(n)
    for a in range(0, n, bs):
        yield torch.from_numpy(idx[a:a + bs]).to(DEVICE)


def train(model, X, y, Xval=None, yval=None, epochs=20, lr=0.01, bs=1024, step=5, gamma=0.5,
          weight_decay=1e-4, params=None, seed=0, patience=None, verbose=True, sample_w=None):
    """Adam + piecewise learning-rate drop (x gamma every `step` epochs), cross-entropy loss,
    L2 regularisation as weight decay on the fully connected layers. Keeps the best validation model."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    params = list(params if params is not None else model.parameters())
    opt = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.StepLR(opt, step, gamma)
    model.to(DEVICE)
    Xt, yt = torch.from_numpy(X).to(DEVICE), torch.from_numpy(y).to(DEVICE)
    lossf = nn.CrossEntropyLoss()
    best, best_state, bad, hist = np.inf, None, 0, []
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for b in _batches(len(X), bs, rng):
            opt.zero_grad()
            loss = lossf(model(Xt[b]), yt[b])
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        sched.step()
        rec = {'epoch': ep + 1, 'train_loss': tot / len(X)}
        if Xval is not None:
            vl, va = evaluate(model, Xval, yval)
            rec.update(val_loss=vl, val_acc=va)
            if vl < best - 1e-5:
                best, bad = vl, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
        hist.append(rec)
        if verbose:
            print({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}, flush=True)
        if patience is not None and bad >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return hist


@torch.no_grad()
def predict_proba(model, X, bs=65536):
    model.eval().to(DEVICE)
    out = [torch.softmax(model(torch.from_numpy(X[a:a + bs]).to(DEVICE)), 1)[:, 1].cpu().numpy()
           for a in range(0, len(X), bs)]
    return np.concatenate(out)


@torch.no_grad()
def evaluate(model, X, y):
    p = predict_proba(model, X)
    eps = 1e-7
    loss = float(-np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)))
    acc = float(np.mean((p > 0.5) == y))
    return loss, acc
