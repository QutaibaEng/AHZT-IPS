"""NOTE THAT  THE  Re-create <tag>_probs.npz (test-set class probabilities) from the saved trained models, without retraining.

Usage: python3 regen_probs.py <nsl|unsw> <T|R> <seed>
Needs the cached data partition (data.load) and the saved models <tag>_xgb.json, <tag>_l2*.pt, <tag>_mlp.pt.
The random forest has not been saved (it is cheap to retrain); its column is omitted unless --rf is given."""

from config import RESULTS
import sys, numpy as np, torch, xgboost as xgb
import data, models as M


name, split, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
OUT = RESULTS; tag = f'{name}_{split}_{seed}'
D = data.load(name, split, seed); C = len(D['classes'])
bst = xgb.Booster(); bst.load_model(f'{OUT}{tag}_xgb.json'); bi = int(bst.attributes()['best_iteration'])
pr = lambda X: bst.predict(xgb.DMatrix(X), iteration_range=(0, bi + 1))
P1te, P1va = pr(D['Xte']), pr(D['Xva'])
probs = {'xgb': P1te}
bank = M.bank_of(D, 'te')
for mode in ['dot', 'fid']:
    for stack in [True, False]:
        key = f'l2{mode}' + ('_s' if stack else '')
        m = M.CtxAttention(D['Xtr'].shape[1], C, mode=mode, use_p1=stack); m.load_state_dict(torch.load(f'{OUT}{tag}_{key}.pt')); m.eval()
        probs[key] = M.predict_torch(m, D['Xte'], D['Cte'], P1te if stack else None, bank=bank)
mlp = M.MLP(D['Xtr'].shape[1], C); mlp.load_state_dict(torch.load(f'{OUT}{tag}_mlp.pt')); mlp.eval()
Pm = M.predict_torch(mlp, D['Xte'], -np.ones((len(D['Xte']), 1), np.int64))
extra = {}
if '--rf' in sys.argv:
    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(100, n_jobs=M.NT, random_state=seed).fit(D['Xtr'], D['ytr'], sample_weight=D['wtr'])
    extra['rf'] = rf.predict_proba(D['Xte']).astype(np.float16)
out = sys.argv[4] if len(sys.argv) > 4 and not sys.argv[4].startswith('--') else f'{OUT}{tag}_probs.npz'
np.savez_compressed(out, **{k: v.astype(np.float16) for k, v in probs.items()}, yte=D['yte'], P1va=P1va.astype(np.float16), mlp=Pm.astype(np.float16), **extra)

print('wrote', out)
