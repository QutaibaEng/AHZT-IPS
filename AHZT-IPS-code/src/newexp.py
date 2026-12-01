"""THE  New experiments for the revision: ......
 A  the online (drift-aware) escalation budget: tau_w = e-quantile of max-prob in the previous window (causal)
 B  the hierarchical (host + /24 prefix) trust under simulated source-address rotation (UNSW-NB15)
 C the  calibration analysis: window multi-class error vs the mean uncertainty (Proposition 1)...
"""



from config import RESULTS
import sys, json, zlib, numpy as np, xgboost as xgb, pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import f1_score
import data
from prevention import replay
OUT = RESULTS


name, seed = sys.argv[1], int(sys.argv[2])
D = data.load(name, 'T', seed); y = D['yte']
bst = xgb.Booster(); bst.load_model(f'{OUT}{name}_T_{seed}_xgb.json'); bi = int(bst.attributes()['best_iteration'])
pr = lambda X: bst.predict(xgb.DMatrix(X), iteration_range=(0, bi + 1))
P1, P1va = pr(D['Xte']), pr(D['Xva'])
P2 = np.load(f'{OUT}{name}_T_{seed}_probs.npz')['l2fid_s'].astype(np.float32)
W = 5000 if name == 'unsw' else 500
L = json.load(open(OUT + 'latency.json'))[name]
c1, c2 = L['L1_single']['p50_ms'], L['L2_single_incl_ctx_gather']['p50_ms']
rs = np.random.RandomState(seed)
R = {}



def summarise(esc, lab):
    P = P1.copy(); P[esc] = P2[esc]; pred = P.argmax(1)
    rtt = rs.uniform(12, 18, len(y)); lat = c1 + esc * (rtt + c2)
    wins = [esc[i:i + W].mean() for i in range(0, len(y), W)]
    return dict(esc_rate=float(esc.mean()), esc_max_window=float(np.max(wins)), esc_p95_window=float(np.quantile(wins, .95)),
                macro_f1=float(f1_score(y, pred, average='macro')), bin_f1=float(f1_score(y != 0, pred != 0)),
                fpr=float(((pred != 0) & (y == 0)).sum() / (y == 0).sum()),
                lat_mean=float(lat.mean()), lat_p95=float(np.quantile(lat, .95)), lat_p99=float(np.quantile(lat, .99)))



# ----######------ A: the escalation budgets,...............
mp, mpv = P1.max(1), P1va.max(1)
for e in [0.01, 0.05]:
    tau0 = np.quantile(mpv, e)
    R[f'static@{e}'] = summarise(mp < tau0, 'static')
    esc = np.zeros(len(y), bool); tau = tau0
    for i in range(0, len(y), W):
        sl = slice(i, i + W)
        esc[sl] = mp[sl] < tau
        tau = np.quantile(mp[sl], e)              # budget for the next window from the window just seen
    R[f'online@{e}'] = summarise(esc, 'online')
R['L1_only'] = summarise(np.zeros(len(y), bool), 'none')





# ---------#######- C: calibration / Proposition 1..................
def win_stats(P, yy):
    rows = []
    for i in range(0, len(yy) - W // 2, W):
        p, t = P[i:i + W], yy[i:i + W]
        rows.append((float(np.mean(1 - p.max(1))), float(np.mean(p.argmax(1) != t))))
    return np.array(rows)
wv, wt = win_stats(P1va, D['yva']), win_stats(P1, y)
R['calib'] = dict(val_mean_u=float(wv[:, 0].mean()), val_err=float(wv[:, 1].mean()), test_mean_u=float(wt[:, 0].mean()), test_err=float(wt[:, 1].mean()),
                  spearman_test=float(spearmanr(wt[:, 0], wt[:, 1]).correlation), pearson_test=float(pearsonr(wt[:, 0], wt[:, 1])[0]),
                  # per-flow reliability: expected error 1-max p vs observed error in 10 confidence bins (test)
                  ece_test=float(sum(abs((1 - mp[b]).mean() - (P1[b].argmax(1) != y[b]).mean()) * b.mean() for b in
                                     [(mp >= lo) & (mp < hi) for lo, hi in zip(np.r_[0, np.quantile(mp, np.linspace(.1, .9, 9))], np.r_[np.quantile(mp, np.linspace(.1, .9, 9)), 1.01])] if b.any())),
                  ece_val=float(sum(abs((1 - mpv[b]).mean() - (P1va[b].argmax(1) != D['yva'][b]).mean()) * b.mean() for b in
                                    [(mpv >= lo) & (mpv < hi) for lo, hi in zip(np.r_[0, np.quantile(mpv, np.linspace(.1, .9, 9))], np.r_[np.quantile(mpv, np.linspace(.1, .9, 9)), 1.01])] if b.any())))




# ----#######----- B: the hierarchical trust under source rotation (UNSW only).....
if name == 'unsw':
    meta = D['meta_te'].reset_index(drop=True)
    s = 1 - P1[:, 0]
    attackers = set(meta.loc[y != 0, 'srcip'])
    R['rotation'] = {}
    for r_ in [None, 100, 10, 1]:
        for scope in (['/24', '/16'] if r_ else ['none']):
            m = meta.copy()
            if r_:
                idx = np.where(m['srcip'].isin(attackers).values)[0]
                # every r flows an attacking host moves to a fresh random address (within its /24, or anywhere in its /16)
                grp = m.loc[idx, 'srcip'].values
                new = []
                cnt = {}
                for g in grp:
                    k = cnt.get(g, 0); cnt[g] = k + 1
                    blk = k // r_
                    a, b, c, d = g.split('.')
                    h = zlib.crc32(f'{g}|{blk}|{seed}|{scope}'.encode())
                    new.append(f'{a}.{b}.{c}.{1 + h % 254}' if scope == '/24' else f'{a}.{b}.{h % 256}.{1 + (h >> 8) % 254}')
                m.loc[idx, 'srcip'] = new
            for pol in ['host', 'host+prefix']:
                key = f'rot={r_ or "none"},{scope},{pol}'
                R['rotation'][key] = replay(m, y, s, entity='src', prefix=(pol == 'host+prefix'))
                print(key, {k: round(v, 4) for k, v in R['rotation'][key].items() if k in ('flow_prevention_rate', 'packet_prevention_rate', 'collateral_rate', 'session_cut_rate')}, flush=True)
json.dump(R, open(f'{OUT}{name}_T_{seed}_newexp.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in R.items() if k != 'rotation'}, indent=1))
