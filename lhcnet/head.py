import copy, numpy as np, torch, torch.nn as nn


def make_head(dim, hidden=(512, 256), dropout=(0.4, 0.3), classes=3):
    layers, d = [], dim
    for h, p in zip(hidden, dropout):
        layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(p)]
        d = h
    return nn.Sequential(*layers, nn.Linear(d, classes))


class LHCHead:
    """Two-layer head trained on frozen features; predictions average the four orientations."""
    def __init__(self, cfg, device=None):
        self.cfg = cfg
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def _t(self, a):
        return (torch.tensor(np.asarray(a, dtype="float32"), device=self.dev) - self.mu) / self.sd

    def fit(self, Ftr, ytr, Fva, yva, seed):
        c = self.cfg
        torch.manual_seed(seed)
        X = torch.tensor(np.asarray(Ftr, dtype="float32"), device=self.dev)
        self.mu, self.sd = X.mean((0, 1)), X.std((0, 1)) + 1e-6
        X = (X - self.mu) / self.sd
        Y = torch.tensor(ytr, device=self.dev)
        V, yv = self._t(Fva), torch.tensor(yva, device=self.dev)
        self.net = make_head(X.shape[-1], c["hidden"], c["dropout"]).to(self.dev)
        opt = torch.optim.AdamW(self.net.parameters(), c["lr"], weight_decay=c["weight_decay"])
        loss_fn = nn.CrossEntropyLoss(label_smoothing=c["label_smoothing"])
        best, wait, n = np.inf, 0, len(X)
        for epoch in range(c["max_epochs"]):
            self.net.train()
            perm = torch.randperm(n, device=self.dev)
            view = torch.randint(0, X.shape[1], (n,), device=self.dev)   # one random orientation per tile
            for b in range(0, n, c["batch_size"]):
                i = perm[b:b + c["batch_size"]]
                opt.zero_grad()
                loss_fn(self.net(X[i, view[i]]), Y[i]).backward()
                opt.step()
            p = self._prob(V)
            vl = float(-torch.log(p[torch.arange(len(yv)), yv].clamp_min(1e-7)).mean())
            if vl < best - 1e-4:
                best, wait, state = vl, 0, copy.deepcopy(self.net.state_dict())
            else:
                wait += 1
                if wait >= c["patience"]:
                    break
        self.net.load_state_dict(state)
        self.val_loss, self.epochs = best, epoch + 1
        return self

    @torch.no_grad()
    def _prob(self, X):
        self.net.eval()
        return torch.softmax(self.net(X), -1).mean(1)

    def predict_proba(self, F, batch=4096):
        return np.concatenate([self._prob(self._t(F[i:i + batch])).cpu().numpy() for i in range(0, len(F), batch)])

    def save(self, path):
        torch.save({"cfg": self.cfg, "state": self.net.state_dict(), "mu": self.mu.cpu(), "sd": self.sd.cpu()}, path)
