
from config import RESULTS
import sys, json, time, numpy as np, os, torch
import data, models as M
from metrics import metrics
from sklearn.ensemble import RandomForestClassifier



name, split, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
OUT = RESULTS; os.makedirs(OUT, exist_ok=True)
tag = f'{name}_{split}_{seed}'
logf = open(f'{OUT}{tag}.log', 'w')
def log(s):
    print(s); logf.write(s + '\n'); logf.flush()
D = data.load(name, split, seed); C = len(D['classes'])
R = dict(tag=tag, classes=D['classes'], n_train=len(D['Xtr']), n_test=len(D['Xte']), d=D['Xtr'].shape[1], timing={})
t = time.time(); bst = M.train_xgb(D['Xtr'], D['ytr'], D['wtr'], D['Xva'], D['yva'], C, seed)
R['timing']['xgb_train_s'] = time.time() - t; log(f'xgb trained {time.time()-t:.1f}s iters={bst.best_iteration}')
bst.save_model(f'{OUT}{tag}_xgb.json')
P1va, P1te = M.xgb_proba(bst, D['Xva']), M.xgb_proba(bst, D['Xte'])
t = time.time(); P1tr = M.oof_xgb(D['Xtr'], D['ytr'], D['wtr'], D['Xva'], D['yva'], C, seed); log(f'oof {time.time()-t:.1f}s')
R['xgb'] = metrics(D['yte'], P1te.argmax(1), 1 - P1te[:, 0]); log(f"xgb test {R['xgb']['macro_f1']:.4f} acc {R['xgb']['acc']:.4f}")
probs = {'xgb': P1te}
for mode in ['dot', 'fid']:
    for stack in [True, False]:
        key = f'l2{mode}' + ('_s' if stack else '')
        torch.manual_seed(seed)
        m = M.CtxAttention(D['Xtr'].shape[1], C, mode=mode, use_p1=stack)
        t = time.time()
        M.train_torch(m, D, seed, P1tr if stack else None, P1va if stack else None, log=log)
        R['timing'][key + '_train_s'] = time.time() - t
        P = M.predict_torch(m, D['Xte'], D['Cte'], P1te if stack else None, bank=M.bank_of(D, 'te'))
        R[key] = metrics(D['yte'], P.argmax(1), 1 - P[:, 0]); probs[key] = P
        if mode == 'fid': R[key]['tau'] = float(torch.exp(m.log_tau).detach())
        torch.save(m.state_dict(), f'{OUT}{tag}_{key}.pt')
        log(f"{key} test {R[key]['macro_f1']:.4f} acc {R[key]['acc']:.4f} ({time.time()-t:.0f}s)")


# the baseline techniques.....
t = time.time(); rf = RandomForestClassifier(100, n_jobs=M.NT, random_state=seed, min_samples_leaf=1)
rf.fit(D['Xtr'], D['ytr'], sample_weight=D['wtr']); Prf = rf.predict_proba(D['Xte'])
R['rf'] = metrics(D['yte'], Prf.argmax(1), 1 - Prf[:, 0]); R['timing']['rf_train_s'] = time.time() - t; log(f"rf {R['rf']['macro_f1']:.4f}")
del rf
torch.manual_seed(seed); mlp = M.MLP(D['Xtr'].shape[1], C)
Dn = dict(D); Dn['Ctr'] = -np.ones((len(D['Xtr']), 1), np.int64); Dn['Cva'] = -np.ones((len(D['Xva']), 1), np.int64)
M.train_torch(mlp, Dn, seed, log=log); Pm = M.predict_torch(mlp, D['Xte'], -np.ones((len(D['Xte']), 1), np.int64))
R['mlp'] = metrics(D['yte'], Pm.argmax(1), 1 - Pm[:, 0]); log(f"mlp {R['mlp']['macro_f1']:.4f}")
torch.save(mlp.state_dict(), f'{OUT}{tag}_mlp.pt')


# the cascades: escalate the  flows whose L1 max-probability is below tau (tau = val quantile giving target escalation rate)
R['cascade'] = {}
for key in ['l2fid_s', 'l2dot_s', 'l2fid', 'l2dot']:
    for e in [0.01, 0.02, 0.05, 0.10, 0.20]:
        tau = np.quantile(P1va.max(1), e)
        esc = P1te.max(1) < tau
        P = P1te.copy(); P[esc] = probs[key][esc]
        r = metrics(D['yte'], P.argmax(1), 1 - P[:, 0]); r['esc_rate_test'] = float(esc.mean()); r['tau'] = float(tau)
        # accuracy of L1 vs L2 restricted to the escalated subset
        if esc.sum():
            r['l1_acc_on_esc'] = float((P1te[esc].argmax(1) == D['yte'][esc]).mean())
            r['l2_acc_on_esc'] = float((probs[key][esc].argmax(1) == D['yte'][esc]).mean())
        R['cascade'][f'{key}@{e}'] = r
    log(f"cascade {key}@0.05 {R['cascade'][key+'@0.05']['macro_f1']:.4f} esc={R['cascade'][key+'@0.05']['esc_rate_test']:.3f}")
np.savez_compressed(f'{OUT}{tag}_probs.npz', **{k: v.astype(np.float16) for k, v in probs.items()}, yte=D['yte'], P1va=P1va.astype(np.float16), mlp=Pm.astype(np.float16), rf=Prf.astype(np.float16))
json.dump(R, open(f'{OUT}{tag}.json', 'w'), indent=1)
log('done')
