"""Level 3: the label-free drift monitoring on real (non-synthetic) shift + drift-triggered adaptation.

Part A     the detector quality on time-ordered windows (shifted split T only)
  reference = the training partition (weighted histogram), calibration = val windows (in-distribution).
  For every window: drift statistic of each detector, and L1's true window error (needs labels; used only
  for evaluation). The  'harmful' window := binary error > max val-window binary error.

Part B  prequential adaptation: the windows of the test stream have been classified by the current model; when the
  policy fires (with a cooldown), the b most-uncertain flows of the window are labeled (analyst budget)
  and L1 has been  updated by boosting continuation on the labeled buffer + replay from training data.
"""


from config import RESULTS
import sys, json, time, os, numpy as np, torch, xgboost as xgb
from scipy.stats import wasserstein_distance, spearmanr
from sklearn.metrics import roc_auc_score, f1_score
import data, models as M


name, seed = sys.argv[1], int(sys.argv[2])
split = 'T'
OUT = RESULTS
tag = f'{name}_{split}_{seed}'
D = data.load(name, split, seed); C = len(D['classes'])
W = 5000 if name == 'unsw' else 500
COOLDOWN = 10 if name == 'unsw' else 3
BUDGET = 0.02
nn_ = D['n_num']
bst0 = xgb.Booster(); bst0.load_model(f'{OUT}{tag}_xgb.json')
best_it = int(bst0.attributes().get('best_iteration', bst0.num_boosted_rounds() - 1))




def proba(b, X, it=None):
    return b.predict(xgb.DMatrix(X), iteration_range=(0, (it if it is not None else b.num_boosted_rounds())))




rs = np.random.RandomState(seed)
# ------__++---- reference histograms (training data, importance-weighted for the normal subsampling)
Xref, wref = D['Xtr'][:, :nn_], D['wtr']
edges = []
for j in range(nn_):
    e = np.unique(np.quantile(Xref[:, j], np.linspace(0, 1, 11)))
    edges.append(e[1:-1])  # interior edges; bins = len+1



def hist(X, w=None):
    H = []
    for j in range(nn_):
        b = np.searchsorted(edges[j], X[:, j], side='right')
        h = np.bincount(b, weights=w, minlength=len(edges[j]) + 1)
        H.append(h / h.sum())
    return H



Href = hist(Xref, wref)
ref_sub = Xref[rs.choice(len(Xref), min(20000, len(Xref)), replace=False, p=wref / wref.sum())]
conf_ref = None


def stats(Xw, P1w):
    Hw = hist(Xw[:, :nn_])
    bc, jsd, kl, kl_undef, tv = [], [], [], 0, []
    for p, q in zip(Hw, Href):
        b = np.sqrt(p * q).sum(); bc.append(b)
        m = 0.5 * (p + q)
        jsd.append(0.5 * np.sum(p[p > 0] * np.log2(p[p > 0] / m[p > 0])) + 0.5 * np.sum(q[q > 0] * np.log2(q[q > 0] / m[q > 0])))
        if np.any((q > 0) & (p == 0)): kl_undef += 1          # KL(ref || window) undefined
        pe, qe = p + 1e-6, q + 1e-6
        kl.append(np.sum(qe * np.log(qe / pe)))
        tv.append(0.5 * np.abs(p - q).sum())
    bc = np.array(bc)
    w1 = np.mean([wasserstein_distance(Xw[:, j], ref_sub[:, j]) for j in range(nn_)])
    return dict(fid=1 - np.mean(bc ** 2), hell=np.mean(np.sqrt(np.clip(1 - bc, 0, None))), jsd=np.mean(jsd), kl=np.mean(kl),
                tv=np.mean(tv), w1=w1, conf=float(np.mean(1 - P1w.max(1)))), kl_undef / nn_




def windows(n):
    ws = [np.arange(i, min(i + W, n)) for i in range(0, n - W // 2, W)]
    if ws[-1][-1] != n - 1:          # a short tail (< W/2 flows) is merged into the last window, so every flow is classified
        ws[-1] = np.arange(ws[-1][0], n)
    return ws


DET = ['fid', 'hell', 'jsd', 'kl', 'tv', 'w1', 'conf']
P1va = proba(bst0, D['Xva'], best_it + 1); P1te = proba(bst0, D['Xte'], best_it + 1)




def werr(P, y):
    return float(((P.argmax(1) != 0) != (y != 0)).mean())



val_rows, te_rows = [], []
for idx in windows(len(D['Xva'])):
    s, u = stats(D['Xva'][idx], P1va[idx]); val_rows.append(dict(s, kl_undef=u, err=werr(P1va[idx], D['yva'][idx])))
for idx in windows(len(D['Xte'])):
    s, u = stats(D['Xte'][idx], P1te[idx]); te_rows.append(dict(s, kl_undef=u, err=werr(P1te[idx], D['yte'][idx])))
A = {}
verr = np.array([r['err'] for r in val_rows]); terr = np.array([r['err'] for r in te_rows])
harm = terr > verr.max()
A['n_val_windows'], A['n_test_windows'], A['harmful_frac'] = len(val_rows), len(te_rows), float(harm.mean())
A['val_err_mean'], A['test_err_mean'] = float(verr.mean()), float(terr.mean())
A['kl_undefined_frac_val'] = float(np.mean([r['kl_undef'] > 0 for r in val_rows]))
A['kl_undefined_frac_test'] = float(np.mean([r['kl_undef'] > 0 for r in te_rows]))
half = len(val_rows) // 2
thr = {}
for d in DET:
    v = np.array([r[d] for r in val_rows]); t = np.array([r[d] for r in te_rows])
    # 2-fold temporal calibration of a 95th-percentile threshold on in-distribution windows -> held-out FAR
    far = np.mean([np.mean(v[half:] > np.quantile(v[:half], 0.95)), np.mean(v[:half] > np.quantile(v[half:], 0.95))])
    th = np.quantile(v, 0.95); thr[d] = float(th)
    alarms = t > th
    first = int(np.argmax(alarms)) if alarms.any() else -1
    A[d] = dict(far_val=float(far), alarm_rate_test=float(alarms.mean()), delay_windows=first,
                auroc_harm=float(roc_auc_score(harm, t)) if 0 < harm.sum() < len(harm) else None,
                spearman_err=float(spearmanr(t, terr).correlation),
                precision_harm=float(harm[alarms].mean()) if alarms.any() else None,
                recall_harm=float(alarms[harm].mean()) if harm.any() else None)
json.dump(dict(A=A, val_rows=val_rows, te_rows=te_rows, thr=thr), open(f'{OUT}{tag}_driftA.json', 'w'), indent=1)
print('Part A done', {d: (round(A[d]['far_val'], 3), A[d]['auroc_harm'] and round(A[d]['auroc_harm'], 3), round(A[d]['alarm_rate_test'], 3)) for d in DET})

# -----__++++++----------- Part B: the prequential adaptation,..........
l2 = M.CtxAttention(D['Xtr'].shape[1], C, mode='fid', use_p1=True)
l2.load_state_dict(torch.load(f'{OUT}{tag}_l2fid_s.pt')); l2.eval()
tau_esc = np.quantile(P1va.max(1), 0.05)
bank = M.bank_of(D, 'te')
te_stats = {d: np.array([r[d] for r in te_rows]) for d in DET}
wins = windows(len(D['Xte']))




def _run(policy, fire_mask=None):
    b = bst0.copy() if hasattr(bst0, 'copy') else xgb.Booster(model_file=f'{OUT}{tag}_xgb.json')
    it = best_it + 1
    bufX, bufy = [], []
    pred1, predc, last, n_up, labels = np.zeros(len(D['yte']), int), np.zeros(len(D['yte']), int), -10 ** 9, 0, 0
    l2_time = 0.0
    rsp = np.random.RandomState(seed + 1234)   # identical replay samples for every policy
    for wi, idx in enumerate(wins):
        P = proba(b, D['Xte'][idx], it)
        pred1[idx] = P.argmax(1)
        esc = P.max(1) < tau_esc
        pc = P.argmax(1)
        if esc.any():
            t0 = time.time()
            ei = idx[esc]
            x, c, m = M._gather(D['Xte'], D['Cte'], ei, bank)
            with torch.no_grad():
                pl = torch.softmax(l2(torch.from_numpy(x), torch.from_numpy(c), torch.from_numpy(m), torch.from_numpy(P[esc].astype(np.float32))), -1).numpy()
            pc[esc] = pl.argmax(1); l2_time += time.time() - t0
        predc[idx] = pc
        if policy == 'none':
            continue
        fire = fire_mask[wi] if fire_mask is not None else (te_stats[policy][wi] > thr[policy])
        if fire and wi - last >= COOLDOWN:
            last = wi
            k = max(1, int(BUDGET * len(idx)))
            sel = idx[np.argsort(P.max(1))[:k]]          # most uncertain flows (1 - max p)
            bufX.append(D['Xte'][sel]); bufy.append(D['yte'][sel]); labels += k
            rp = rsp.choice(len(D['Xtr']), 20000, replace=False, p=D['wtr'] / D['wtr'].sum())
            Xn = np.concatenate([D['Xtr'][rp]] + bufX); yn = np.concatenate([D['ytr'][rp]] + bufy)
            wn = np.concatenate([np.ones(len(rp))] + [np.full(len(a), 5.0) for a in bufy])
            p = dict(M.XGB_PARAMS, num_class=C, seed=seed); p.pop('eval_metric')
            b = xgb.train(p, xgb.DMatrix(Xn, label=yn, weight=wn), 20, xgb_model=b if it == b.num_boosted_rounds() else b[:it])
            it = b.num_boosted_rounds(); n_up += 1
    y = D['yte']
    PREDS[policy] = (pred1.astype(np.int8), predc.astype(np.int8))
    return dict(macro_f1=float(f1_score(y, pred1, average='macro')), bin_f1=float(f1_score(y != 0, pred1 != 0)),
                macro_f1_casc=float(f1_score(y, predc, average='macro')), bin_f1_casc=float(f1_score(y != 0, predc != 0)),
                updates=n_up, labels=labels, fpr=float(((pred1 != 0) & (y == 0)).sum() / (y == 0).sum()),
                fpr_casc=float(((predc != 0) & (y == 0)).sum() / (y == 0).sum()))




B = {}
PREDS = {}
CACHE = {}


def schedule(fire_mask):
    last, out = -10 ** 9, []
    for wi in range(len(wins)):
        if fire_mask[wi] and wi - last >= COOLDOWN:
            last = wi; out.append(wi)
    return tuple(out)






def run_policy(policy, fire_mask=None):
    # policies with an identical update schedule give identical results; run each schedule once
    fm = fire_mask if fire_mask is not None else (np.zeros(len(wins), bool) if policy == 'none' else te_stats[policy] > thr[policy])
    key = schedule(fm)
    if key in CACHE:
        PREDS[policy] = PREDS[CACHE[key][0]]
        return dict(CACHE[key][1])
    r = _run(policy, fm if policy != 'none' else None)
    CACHE[key] = (policy, r)
    return r
for pol in ['none', 'periodic', 'fid', 'jsd', 'tv', 'w1', 'conf', 'random']:
    t0 = time.time()
    if pol == 'periodic':
        r = run_policy(pol, np.ones(len(wins), bool))
    elif pol == 'random':
        nf = B['fid']['updates']
        fm = np.zeros(len(wins), bool)
        # random firing schedule producing the same number of updates as the fidelity detector
        cand = np.arange(0, len(wins), COOLDOWN); fm[rs.choice(cand, min(nf, len(cand)), replace=False)] = True
        r = run_policy(pol, fm)
    else:
        r = run_policy(pol)
    B[pol] = r
    print(pol, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, f'{time.time() - t0:.0f}s', flush=True)
np.savez_compressed(f'{OUT}{tag}_driftpreds.npz', **{k + '_l1': v[0] for k, v in PREDS.items()}, **{k + '_casc': v[1] for k, v in PREDS.items()})
json.dump(dict(A=A, B=B, W=W, cooldown=COOLDOWN, budget=BUDGET, thr=thr), open(f'{OUT}{tag}_drift.json', 'w'), indent=1)
