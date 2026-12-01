"""THE  Full recommended AHZT-IPS configuration, replayed prequentially on the shifted test stream:
Level 1 (adapted by Level 3) + Level 2 under the online escalation budget + Level 3 triggered by model uncertainty (or fidelity, for comparison).
Same windows, cooldown, budget, replay and continuation as drift.py; the thresholds and statistics are taken from its Part A output."""



from config import RESULTS
import sys, json, numpy as np, torch, xgboost as xgb
from sklearn.metrics import f1_score
import data, models as M

name, seed = sys.argv[1], int(sys.argv[2])
OUT = RESULTS; tag = f'{name}_T_{seed}'
D = data.load(name, 'T', seed); C = len(D['classes']); y = D['yte']
W = 5000 if name == 'unsw' else 500
COOLDOWN = 10 if name == 'unsw' else 3
BUDGET, E = 0.02, 0.05
A = json.load(open(f'{OUT}{tag}_driftA.json'))
thr = A['thr']; te_stats = {k: np.array([r[k] for r in A['te_rows']]) for k in ['conf', 'fid']}
bst0 = xgb.Booster(); bst0.load_model(f'{OUT}{tag}_xgb.json'); best_it = int(bst0.attributes()['best_iteration'])
proba = lambda b, X, it: b.predict(xgb.DMatrix(X), iteration_range=(0, it))
l2 = M.CtxAttention(D['Xtr'].shape[1], C, mode='fid', use_p1=True); l2.load_state_dict(torch.load(f'{OUT}{tag}_l2fid_s.pt')); l2.eval()
bank = M.bank_of(D, 'te')
tau0 = np.quantile(proba(bst0, D['Xva'], best_it + 1).max(1), E)
wins = [np.arange(i, min(i + W, len(y))) for i in range(0, len(y) - W // 2, W)]
assert len(wins) == len(te_stats['conf'])
# now   the last partial window (if any) is appended to the previous one....
if wins[-1][-1] != len(y) - 1:
    wins[-1] = np.arange(wins[-1][0], len(y))




def l2_on(idx, P):
    x, c, m = M._gather(D['Xte'], D['Cte'], idx, bank)
    with torch.no_grad():
        return torch.softmax(l2(torch.from_numpy(x), torch.from_numpy(c), torch.from_numpy(m), torch.from_numpy(P.astype(np.float32))), -1).numpy()





def run(trigger):
    b, it = bst0.copy(), best_it + 1
    bufX, bufy, last, n_up, labels = [], [], -10 ** 9, 0, 0
    rsp = np.random.RandomState(seed + 1234)
    pred_s, pred_o, score_o = np.zeros(len(y), int), np.zeros(len(y), int), np.zeros(len(y), np.float32)
    pred_1, score_1 = np.zeros(len(y), int), np.zeros(len(y), np.float32)
    esc_o = np.zeros(len(y), bool); tau = tau0
    for wi, idx in enumerate(wins):
        P = proba(b, D['Xte'][idx], it)
        mp = P.max(1)
        pred_1[idx] = P.argmax(1); score_1[idx] = 1 - P[:, 0]
        for mode, t_ in (('s', tau0), ('o', tau)):
            esc = mp < t_
            Pf = P.copy()
            if esc.any(): Pf[esc] = l2_on(idx[esc], P[esc])
            if mode == 's': pred_s[idx] = Pf.argmax(1)
            else: pred_o[idx] = Pf.argmax(1); score_o[idx] = 1 - Pf[:, 0]; esc_o[idx] = esc
        tau = np.quantile(mp, E)                                   # online escalation budget for the next window
        if trigger != 'none' and te_stats[trigger][wi] > thr[trigger] and wi - last >= COOLDOWN:
            last = wi
            k = max(1, int(BUDGET * len(idx)))
            sel = idx[np.argsort(mp)[:k]]
            bufX.append(D['Xte'][sel]); bufy.append(y[sel]); labels += k
            rp = rsp.choice(len(D['Xtr']), 20000, replace=False, p=D['wtr'] / D['wtr'].sum())
            Xn = np.concatenate([D['Xtr'][rp]] + bufX); yn = np.concatenate([D['ytr'][rp]] + bufy)
            wn = np.concatenate([np.ones(len(rp))] + [np.full(len(a), 5.0) for a in bufy])
            p = dict(M.XGB_PARAMS, num_class=C, seed=seed); p.pop('eval_metric')
            b = xgb.train(p, xgb.DMatrix(Xn, label=yn, weight=wn), 20, xgb_model=b if it == b.num_boosted_rounds() else b[:it])
            it = b.num_boosted_rounds(); n_up += 1
    met = lambda pr: dict(macro_f1=float(f1_score(y, pr, average='macro')), bin_f1=float(f1_score(y != 0, pr != 0)),
                          fpr=float(((pr != 0) & (y == 0)).sum() / (y == 0).sum()))
    return dict(l1=met(pred_1), static=met(pred_s), online=met(pred_o), esc_online=float(esc_o.mean()), updates=n_up, labels=labels), score_1


R, S = {}, {}
for trig in ['conf', 'fid']:
    R[trig], S[trig] = run(trig)
    print(trig, R[trig], flush=True)
if name == 'unsw':
    from prevention import replay
    meta = D['meta_te']
    R['prevention_conf_l1'] = replay(meta, y, S['conf'])
    R['prevention_conf_l1_prefix'] = replay(meta, y, S['conf'], prefix=True)
    print({k: round(v, 4) for k, v in R['prevention_conf_l1_prefix'].items() if 'rate' in k})
json.dump(R, open(f'{OUT}{tag}_full.json', 'w'), indent=1)
