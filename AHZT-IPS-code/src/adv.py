"""The  Adversarial robustness.  The Used XGBoost is not differentiable, so the FGSM/PGD are run as TRANSFER attacks: perturbations
are computed by the gradient on a differentiable surrogate (the MLP baseline technique trained on the same data), targeted at the
'Normal' class, L_inf-bounded by eps in the [0,1]-scaled feature space, restricted to the numeric (mutable)
features, and clipped to [0,1]; the categorical one-hot features are never modified.  The perturbed flows are then fed
to the target pipeline.  The evasion rate = fraction of attack flows flagged as attack before perturbation that are
classified Normal after it.  The gaussian-noise robustness: N(0, sigma^2) added to numeric features, clipped."""
from config import RESULTS


import sys, json, numpy as np, torch, torch.nn.functional as Fn, xgboost as xgb
import data, models as M
from metrics import metrics



name, split, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
OUT = RESULTS; tag = f'{name}_{split}_{seed}'
D = data.load(name, split, seed); C = len(D['classes']); nn_ = D['n_num']
rs = np.random.RandomState(seed)
bst = xgb.Booster(); bst.load_model(f'{OUT}{tag}_xgb.json')
bi = int(bst.attributes().get('best_iteration'))
p1 = lambda X: bst.predict(xgb.DMatrix(X), iteration_range=(0, bi + 1))
mlp = M.MLP(D['Xtr'].shape[1], C); mlp.load_state_dict(torch.load(f'{OUT}{tag}_mlp.pt')); mlp.eval()
l2 = M.CtxAttention(D['Xtr'].shape[1], C, 'fid', use_p1=True); l2.load_state_dict(torch.load(f'{OUT}{tag}_l2fid_s.pt')); l2.eval()
tau = np.quantile(p1(D['Xva']).max(1), 0.05)   # full precision (float16 rounding near 1.0 would shift the threshold)
bank = M.bank_of(D, 'te')




def casc(X, idx):
    P = p1(X); esc = P.max(1) < tau
    if esc.any():
        _, c, m = M._gather(D['Xte'], D['Cte'], idx[esc], bank)
        with torch.no_grad():
            P[esc] = torch.softmax(l2(torch.from_numpy(X[esc]), torch.from_numpy(c), torch.from_numpy(m),
                                      torch.from_numpy(P[esc].astype(np.float32))), -1).numpy()
    return P, esc




def sur(X):
    with torch.no_grad():
        return torch.softmax(mlp(torch.from_numpy(X)), -1).numpy()




att = np.where(D['yte'] != 0)[0]
att = np.sort(att[rs.choice(len(att), min(20000, len(att)), replace=False)])
X0 = D['Xte'][att]
mask = np.zeros(X0.shape[1], np.float32); mask[:nn_] = 1; mask = torch.from_numpy(mask)



def attack(X, eps, steps, alpha):
    x0 = torch.from_numpy(X); x = x0.clone()
    tgt = torch.zeros(len(X), dtype=torch.long)
    for _ in range(steps):
        x.requires_grad_(True)
        loss = Fn.cross_entropy(mlp(x), tgt)
        g, = torch.autograd.grad(loss, x)
        x = x.detach() - alpha * g.sign() * mask           # step towards 'Normal'
        x = torch.min(torch.max(x, x0 - eps), x0 + eps).clamp(0, 1)
    return x.detach().numpy().astype(np.float32)




R = {}
base = {'surrogate': sur(X0).argmax(1) != 0, 'L1': p1(X0).argmax(1) != 0, 'L1+L2': casc(X0, att)[0].argmax(1) != 0}
R['n_attack_flows'] = int(len(att))
for eps in [0.05, 0.1]:
    for nm, steps, alpha in [('FGSM', 1, eps), ('PGD', 10, eps / 4)]:
        Xa = attack(X0, eps, steps, alpha)
        after = {'surrogate': sur(Xa).argmax(1) != 0, 'L1': p1(Xa).argmax(1) != 0, 'L1+L2': casc(Xa, att)[0].argmax(1) != 0}
        R[f'{nm}@{eps}'] = {k: float((base[k] & ~after[k]).sum() / base[k].sum()) for k in base}
        print(nm, eps, R[f'{nm}@{eps}'], flush=True)
sub = np.sort(rs.choice(len(D['Xte']), min(200000, len(D['Xte'])), replace=False))
for sg in [0.0, 0.05, 0.1, 0.2]:
    Xn = D['Xte'][sub].copy(); Xn[:, :nn_] = np.clip(Xn[:, :nn_] + rs.normal(0, sg, (len(sub), nn_)), 0, 1).astype(np.float32)
    y = D['yte'][sub]
    R[f'noise@{sg}'] = {'L1': metrics(y, p1(Xn).argmax(1)), 'L1+L2': metrics(y, casc(Xn, sub)[0].argmax(1)), 'MLP': metrics(y, sur(Xn).argmax(1))}
    print('noise', sg, {k: round(v['macro_f1'], 4) for k, v in R[f'noise@{sg}'].items()}, flush=True)
json.dump(R, open(f'{OUT}{tag}_adv.json', 'w'), indent=1)
