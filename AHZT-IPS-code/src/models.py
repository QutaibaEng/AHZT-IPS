"""THE  Level-1 (XGBoost), Level-2 (context-graph attention: dot-product or Bhattacharyya-fidelity) and baseline techniques......"""




import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn, xgboost as xgb, time
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

import os
NT = int(os.environ.get('NT', '1'))
torch.set_num_threads(NT)



XGB_PARAMS = dict(objective='multi:softprob', tree_method='hist', max_depth=8, eta=0.1, subsample=0.8,
                  colsample_bytree=0.8, min_child_weight=1, nthread=NT, eval_metric='mlogloss', max_bin=256)




def train_xgb(X, y, w, Xva, yva, C, seed, rounds=300, xgb_model=None):
    p = dict(XGB_PARAMS, num_class=C, seed=seed)
    dtr = xgb.DMatrix(X, label=y, weight=w)
    dva = xgb.DMatrix(Xva, label=yva)
    bst = xgb.train(p, dtr, rounds, evals=[(dva, 'va')], early_stopping_rounds=20, verbose_eval=False, xgb_model=xgb_model)
    return bst


def xgb_proba(bst, X):
    return bst.predict(xgb.DMatrix(X), iteration_range=(0, bst.best_iteration + 1))


def oof_xgb(X, y, w, Xva, yva, C, seed, folds=3):
    oof = np.zeros((len(X), C), np.float32)
    for k, (a, b) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y)):
        bst = train_xgb(X[a], y[a], w[a], Xva, yva, C, seed + k, rounds=200)
        oof[b] = xgb_proba(bst, X[b])
    return oof


# ------__++#########--------------------------------- Level 2
class CtxAttention(nn.Module):
    """Target flow attends over itself and its K context flows (an ego graph).
    mode='dot': scaled dot-product scores.  mode='fid': Bhattacharyya fidelity between per-head softmax
    distributions of query and key, F=(sum_i sqrt(p_i q_i))^2 in [0,1], divided by a learnable temperature."""

    def __init__(self, d_in, C, mode='fid', d=64, h=4, use_p1=True):
        super().__init__()
        self.mode, self.h, self.dk, self.use_p1, self.C = mode, h, d // h, use_p1, C
        self.enc = nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.Linear(d, d))
        self.self_tok = nn.Parameter(torch.zeros(d))
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.log_tau = nn.Parameter(torch.tensor(np.log(0.1), dtype=torch.float32))
        self.head = nn.Sequential(nn.Linear(d + (C if use_p1 else 0), d), nn.GELU(), nn.Linear(d, C))




    def forward(self, x, ctx, mask, p1=None, return_attn=False):
        # x: B,d_in  ctx: B,K,d_in  mask: B,K (True = valid)
        B, K, _ = ctx.shape
        z0 = self.enc(x) + self.self_tok
        tok = torch.cat([z0[:, None], self.enc(ctx)], 1)                      # B,K+1,d
        m = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=x.device), mask], 1)
        q = self.q(z0).view(B, self.h, 1, self.dk)
        k = self.k(tok).view(B, K + 1, self.h, self.dk).transpose(1, 2)        # B,h,K+1,dk
        v = self.v(tok).view(B, K + 1, self.h, self.dk).transpose(1, 2)
        if self.mode == 'dot':
            s = (q * k).sum(-1) / np.sqrt(self.dk)                              # B,h,K+1
        else:
            pq, pk = Fn.softmax(q, -1), Fn.softmax(k, -1)
            bc = torch.sqrt(pq * pk + 1e-12).sum(-1)
            s = bc ** 2 / torch.exp(self.log_tau)
        s = s.masked_fill(~m[:, None, :], -1e9)
        a = Fn.softmax(s, -1)
        out = (a[..., None] * v).sum(2).reshape(B, -1)
        hdn = self.ln1(z0 + self.o(out))
        hdn = self.ln2(hdn + self.ffn(hdn))
        if self.use_p1:
            hdn = torch.cat([hdn, p1], 1)
        logits = self.head(hdn)
        return (logits, a) if return_attn else logits


class MLP(nn.Module):
    def __init__(self, d_in, C, d=64):
        super().__init__()
        self.C = C
        self.net = nn.Sequential(nn.Linear(d_in, 128), nn.GELU(), nn.Linear(128, d), nn.GELU(), nn.Linear(d, C))

    def forward(self, x, *a, **k):
        return self.net(x)






def _gather(X, C, idx, bank=None):
    bank = X if bank is None else bank
    c = C[idx]
    mask = c >= 0
    ctx = bank[np.where(mask, c, 0)] * mask[..., None]
    return X[idx], ctx, mask






def _batches(n, bs, shuffle, rs):
    order = rs.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, bs):
        yield order[i:i + bs]


def predict_torch(model, X, Cx, P1=None, bs=4096, bank=None):
    model.eval()
    out = np.zeros((len(X), model.C if hasattr(model, 'C') else model.net[-1].out_features), np.float32)
    with torch.no_grad():
        for b in _batches(len(X), bs, False, None):
            x, c, m = _gather(X, Cx, b, bank)
            p1 = torch.from_numpy(P1[b]) if P1 is not None else None
            out[b] = Fn.softmax(model(torch.from_numpy(x), torch.from_numpy(c), torch.from_numpy(m), p1), -1).numpy()
    return out


def bank_of(D, part):
    return D['Xtr'] if D.get('ctx_mode') == 'knn_train_bank' else None










def train_torch(model, D, seed, P1tr=None, P1va=None, epochs=6, bs=1024, lr=2e-3, max_n=200000, log=None):
    rs = np.random.RandomState(seed)
    torch.manual_seed(seed)
    X, y, w, Cx = D['Xtr'], D['ytr'], D['wtr'], D['Ctr']
    idx = np.arange(len(X))
    if len(idx) > max_n:  # stratified subsample at a common rate r; classes with < 5000 flows are kept whole; re-weight by 1/r
        cnt = np.bincount(y)
        small = cnt[y] < 5000
        r = (max_n - small.sum()) / (~small).sum()
        keep = small | (rs.rand(len(y)) < r)
        w = w.copy(); w[~small] = w[~small] / r
        idx = idx[keep]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state = -1, None
    for ep in range(epochs):
        model.train()
        for b in _batches(len(idx), bs, True, rs):
            bi = idx[b]
            x, c, m = _gather(X, Cx, bi)
            p1 = torch.from_numpy(P1tr[bi]) if P1tr is not None else None
            logits = model(torch.from_numpy(x), torch.from_numpy(c), torch.from_numpy(m), p1)
            loss = (Fn.cross_entropy(logits, torch.from_numpy(y[bi]), reduction='none') * torch.from_numpy(w[bi])).sum() / torch.from_numpy(w[bi]).sum()
            opt.zero_grad(); loss.backward(); opt.step()
        pv = predict_torch(model, D['Xva'], D['Cva'], P1va, bank=bank_of(D, 'va'))
        f = f1_score(D['yva'], pv.argmax(1), average='macro')
        if log: log(f'    ep{ep} val macroF1={f:.4f}')
        if f > best:
            best, best_state = f, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model
