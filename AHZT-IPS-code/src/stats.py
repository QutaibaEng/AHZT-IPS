"""Aggregate all of the   results, run Friedman / Nemenyi / Wilcoxon (Holm) tests, write summary.json + summary.md.  ... """




from config import RESULTS
import json, glob, os, numpy as np
from scipy.stats import friedmanchisquare, wilcoxon, norm, studentized_range
import scikit_posthocs as sp


R = RESULTS
OUT = {}
md = []
ld = lambda f: json.load(open(f))
DS = [d for d in ['nsl', 'unsw'] if glob.glob(f'{R}{d}_T_[0-9].json')]




def ms(a, k=4):
    a = np.asarray(a, float)
    return f'{a.mean():.{k}f} ± {a.std(ddof=1) if len(a) > 1 else 0:.{k}f}'



# -##########------------------------ main table......
METHODS = [('L1 XGBoost', lambda r: r['xgb']), ('Random forest', lambda r: r['rf']), ('MLP', lambda r: r['mlp']),
           ('L2 dot (standalone)', lambda r: r['l2dot']), ('L2 fidelity (standalone)', lambda r: r['l2fid']),
           ('L1+L2 dot (cascade)', lambda r: r['cascade']['l2dot_s@0.05']), ('L1+L2 fidelity (cascade)', lambda r: r['cascade']['l2fid_s@0.05'])]
main = {}
blocks = {m: [] for m, _ in METHODS}
for d in DS:
    for s in ['R', 'T']:
        fs = sorted(glob.glob(f'{R}{d}_{s}_[0-9].json'))
        if not fs: continue
        rs = [ld(f) for f in fs]
        main[f'{d}_{s}'] = {}
        for m, g in METHODS:
            vals = {k: [g(r)[k] for r in rs] for k in ['acc', 'macro_f1', 'weighted_f1', 'bin_f1', 'bin_recall', 'fpr']}
            if 'auroc' in g(rs[0]): vals['auroc'] = [g(r).get('auroc', np.nan) for r in rs]
            main[f'{d}_{s}'][m] = {k: [float(np.mean(v)), float(np.std(v, ddof=1))] for k, v in vals.items()}
            blocks[m] += vals['macro_f1']
        main[f'{d}_{s}']['n_seeds'] = len(rs)
        main[f'{d}_{s}']['esc_rate_test'] = float(np.mean([r['cascade']['l2fid_s@0.05']['esc_rate_test'] for r in rs]))
        main[f'{d}_{s}']['l1_acc_on_esc'] = float(np.mean([r['cascade']['l2fid_s@0.05']['l1_acc_on_esc'] for r in rs]))
        main[f'{d}_{s}']['l2_acc_on_esc'] = float(np.mean([r['cascade']['l2fid_s@0.05']['l2_acc_on_esc'] for r in rs]))
        main[f'{d}_{s}']['tau_fid'] = [float(np.mean([r['l2fid'].get('tau', np.nan) for r in rs])), float(np.mean([r['l2fid_s'].get('tau', np.nan) for r in rs]))]
        main[f'{d}_{s}']['esc_sweep'] = {e: {k: float(np.mean([r['cascade'][f'{k}@{e}']['macro_f1'] for r in rs])) for k in ['l2fid_s', 'l2dot_s']}
                                         | {'esc_test': float(np.mean([r['cascade'][f'l2fid_s@{e}']['esc_rate_test'] for r in rs]))}
                                         for e in ['0.01', '0.02', '0.05', '0.1', '0.2']}
        main[f'{d}_{s}']['l1_macro_f1_per_seed'] = [r['xgb']['macro_f1'] for r in rs]
        main[f'{d}_{s}']['per_class_f1_l1'] = np.mean([r['xgb']['per_class_f1'][:len(r['classes'])] for r in rs], 0).tolist()
        main[f'{d}_{s}']['per_class_f1_casc'] = np.mean([r['cascade']['l2fid_s@0.05']['per_class_f1'][:len(r['classes'])] if len(r['cascade']['l2fid_s@0.05']['per_class_f1']) >= len(r['classes']) else r['cascade']['l2fid_s@0.05']['per_class_f1'] + [0] * (len(r['classes']) - len(r['cascade']['l2fid_s@0.05']['per_class_f1'])) for r in rs], 0).tolist()
        main[f'{d}_{s}']['classes'] = rs[0]['classes']
        main[f'{d}_{s}']['n_train'] = rs[0]['n_train']; main[f'{d}_{s}']['n_test'] = rs[0]['n_test']; main[f'{d}_{s}']['d'] = rs[0]['d']
        main[f'{d}_{s}']['timing'] = {k: float(np.mean([r['timing'][k] for r in rs])) for k in rs[0]['timing']}
OUT['main'] = main







# -------############-- the  Friedman + Nemenyi over blocks (dataset x split x seed)
names = [m for m, _ in METHODS]
X = np.array([blocks[m] for m in names]).T  # N x k
N, k = X.shape
OUT['friedman'] = {}
if N >= 3:
    chi2, p = friedmanchisquare(*[X[:, j] for j in range(k)])
    ranks = np.array([(-row).argsort().argsort() + 1 for row in X])  # rank 1 = best (ties ignored; exact ties are rare)
    from scipy.stats import rankdata
    ranks = np.array([rankdata(-row) for row in X])
    avg = ranks.mean(0)
    ff = (N - 1) * chi2 / (N * (k - 1) - chi2)
    q = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6 * N))
    nem = sp.posthoc_nemenyi_friedman(X)
    nem.columns = names; nem.index = names
    OUT['friedman'] = dict(N=N, k=k, chi2=float(chi2), df=k - 1, p=float(p), iman_davenport_F=float(ff), F_df=[k - 1, (k - 1) * (N - 1)],
                           avg_rank=dict(zip(names, avg.tolist())), nemenyi_CD=float(cd), nemenyi_p=nem.round(4).to_dict())



def wil(a, b):
    a, b = np.asarray(a), np.asarray(b)
    d = a - b
    if np.allclose(d, 0): return dict(n=len(d), W=0.0, p=1.0, r=0.0, median_diff=0.0)
    res = wilcoxon(a, b, zero_method='wilcox', alternative='two-sided', method='auto')
    z = norm.isf(res.pvalue / 2) * np.sign(np.median(d))
    return dict(n=int((d != 0).sum()), W=float(res.statistic), p=float(res.pvalue), r=float(z / np.sqrt(len(d))), median_diff=float(np.median(d)))




def holm(tests):
    keys = sorted(tests, key=lambda t: tests[t]['p'])
    m = len(keys); prev = 0
    for i, t in enumerate(keys):
        adj = min(1.0, max(prev, (m - i) * tests[t]['p'])); tests[t]['p_holm'] = adj; prev = adj
    return tests




pairs = {'L1+L2 fidelity (cascade) vs L1 XGBoost': ('L1+L2 fidelity (cascade)', 'L1 XGBoost'),
         'L1+L2 dot (cascade) vs L1 XGBoost': ('L1+L2 dot (cascade)', 'L1 XGBoost'),
         'L2 fidelity vs L2 dot (standalone)': ('L2 fidelity (standalone)', 'L2 dot (standalone)'),
         'L1+L2 fidelity vs L1+L2 dot (cascade)': ('L1+L2 fidelity (cascade)', 'L1+L2 dot (cascade)'),
         'L1 XGBoost vs Random forest': ('L1 XGBoost', 'Random forest'),
         'L1 XGBoost vs MLP': ('L1 XGBoost', 'MLP')}
OUT['wilcoxon_main'] = holm({t: wil(blocks[a], blocks[b]) for t, (a, b) in pairs.items()}) if N >= 6 else {}



# ---__________________--------- drift detection + adaptation.........
dr = {}
POL = ['none', 'periodic', 'fid', 'jsd', 'tv', 'w1', 'conf', 'random']
DET = ['fid', 'hell', 'jsd', 'kl', 'tv', 'w1', 'conf']
adapt_blocks = {p: [] for p in POL}; adapt_blocks_casc = {p: [] for p in POL}
for d in DS:
    fs = sorted(glob.glob(f'{R}{d}_T_[0-9]_drift.json'))
    if not fs: continue
    rs = [ld(f) for f in fs]
    A = {det: {k: [r['A'][det][k] for r in rs] for k in ['far_val', 'alarm_rate_test', 'delay_windows', 'auroc_harm', 'spearman_err', 'precision_harm', 'recall_harm']} for det in DET}
    A = {det: {k: (float(np.mean([x for x in v if x is not None])) if any(x is not None for x in v) else None) for k, v in kv.items()} for det, kv in A.items()}
    meta = {k: float(np.mean([r['A'][k] for r in rs])) for k in ['harmful_frac', 'val_err_mean', 'test_err_mean', 'kl_undefined_frac_val', 'kl_undefined_frac_test', 'n_val_windows', 'n_test_windows']}
    Bm = {p: {k: [float(np.mean([r['B'][p][k] for r in rs])), float(np.std([r['B'][p][k] for r in rs], ddof=1)) if len(rs) > 1 else 0.0]
              for k in rs[0]['B'][p]} for p in POL if p in rs[0]['B']}
    for p in POL:
        if p in rs[0]['B']:
            adapt_blocks[p] += [r['B'][p]['macro_f1'] for r in rs]; adapt_blocks_casc[p] += [r['B'][p]['macro_f1_casc'] for r in rs]
    dr[d] = dict(n_seeds=len(rs), detection=A, meta=meta, adaptation=Bm, W=rs[0]['W'], cooldown=rs[0]['cooldown'], budget=rs[0]['budget'])
OUT['drift'] = dr
if adapt_blocks['none']:
    t = {f'{p} vs none': wil(adapt_blocks[p], adapt_blocks['none']) for p in POL if p != 'none' and adapt_blocks[p]}
    t |= {f'fid vs {p}': wil(adapt_blocks['fid'], adapt_blocks[p]) for p in ['jsd', 'tv', 'w1', 'conf', 'random', 'periodic'] if adapt_blocks[p]}
    t |= {'L1+L2+L3(fid) vs L1+L3(fid)': wil(adapt_blocks_casc['fid'], adapt_blocks['fid'])}
    OUT['wilcoxon_adapt'] = holm(t)
    Xa = np.array([adapt_blocks[p] for p in POL if adapt_blocks[p]]).T
    if Xa.shape[0] >= 3:
        chi2, p = friedmanchisquare(*[Xa[:, j] for j in range(Xa.shape[1])])
        OUT['friedman_adapt'] = dict(N=int(Xa.shape[0]), k=int(Xa.shape[1]), chi2=float(chi2), df=int(Xa.shape[1] - 1), p=float(p))



# --##@_--------- the stage ablation study (1 / 2 / 3 levels) on shifted split.....
stage = {}
for d in DS:
    fs = sorted(glob.glob(f'{R}{d}_T_[0-9]_drift.json'))
    if not fs: continue
    rs = [ld(f) for f in fs]
    stage[d] = {'L1': [r['B']['none']['macro_f1'] for r in rs], 'L1+L2': [r['B']['none']['macro_f1_casc'] for r in rs],
                'L1+L3': [r['B']['fid']['macro_f1'] for r in rs], 'L1+L2+L3': [r['B']['fid']['macro_f1_casc'] for r in rs],
                'L1 binF1': [r['B']['none']['bin_f1'] for r in rs], 'L1+L2 binF1': [r['B']['none']['bin_f1_casc'] for r in rs],
                'L1+L3 binF1': [r['B']['fid']['bin_f1'] for r in rs], 'L1+L2+L3 binF1': [r['B']['fid']['bin_f1_casc'] for r in rs],
                'L1 fpr': [r['B']['none']['fpr'] for r in rs], 'L1+L2 fpr': [r['B']['none']['fpr_casc'] for r in rs],
                'L1+L3 fpr': [r['B']['fid']['fpr'] for r in rs], 'L1+L2+L3 fpr': [r['B']['fid']['fpr_casc'] for r in rs],
                'labels': [r['B']['fid']['labels'] for r in rs]}
OUT['stage'] = {d: {k: [float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0] for k, v in s.items()} for d, s in stage.items()}



# --###&&----- the adversarial, prevention, and latency....
adv = {}
for d in DS:
    fs = sorted(glob.glob(f'{R}{d}_T_[0-9]_adv.json'))
    if not fs: continue
    rs = [ld(f) for f in fs]
    adv[d] = {'n_seeds': len(rs)}
    for key in rs[0]:
        if key.startswith(('FGSM', 'PGD')):
            adv[d][key] = {m: [float(np.mean([r[key][m] for r in rs])), float(np.std([r[key][m] for r in rs], ddof=1)) if len(rs) > 1 else 0] for m in rs[0][key]}
        elif key.startswith('noise'):
            adv[d][key] = {m: [float(np.mean([r[key][m]['macro_f1'] for r in rs])), float(np.std([r[key][m]['macro_f1'] for r in rs], ddof=1)) if len(rs) > 1 else 0] for m in rs[0][key]}
OUT['adv'] = adv
fs = sorted(glob.glob(f'{R}unsw_T_[0-9]_prevention.json'))
if fs:
    rs = [ld(f) for f in fs]
    prev = {'n_seeds': len(rs)}
    for cfg in [c for c in rs[0] if c != 'sens']:
        prev[cfg] = {k: [float(np.mean([r[cfg][k] for r in rs if cfg in r])), float(np.std([r[cfg][k] for r in rs if cfg in r], ddof=1)) if len(rs) > 1 else 0]
                     for k in rs[0][cfg]}
    if 'sens' in rs[0]: prev['sens'] = rs[0]['sens']
    OUT['prevention'] = prev
if os.path.exists(R + 'latency.json'): OUT['latency'] = ld(R + 'latency.json')
json.dump(OUT, open(R + 'summary.json', 'w'), indent=1)
print(json.dumps({k: (v if k in ('friedman', 'wilcoxon_main', 'wilcoxon_adapt', 'friedman_adapt') else '...') for k, v in OUT.items()}, indent=1)[:6000])




# --------##@@-- HTE  new experiments (bounded escalation, calibration, rotation, full system)...
def agg(rs, path):
    vals = []
    for r in rs:
        v = r
        for p in path: v = v[p]
        vals.append(v)
    return [float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0]


NE = {}
for d in DS:
    fs = sorted(glob.glob(f'{R}{d}_T_[0-9]_newexp.json'))
    if not fs: continue
    rs = [ld(f) for f in fs]
    NE[d] = {'n_seeds': len(rs)}
    for cfg in ['static@0.01', 'online@0.01', 'static@0.05', 'online@0.05', 'L1_only']:
        NE[d][cfg] = {k: agg(rs, [cfg, k]) for k in rs[0][cfg]}
    NE[d]['calib'] = {k: agg(rs, ['calib', k]) for k in rs[0]['calib']}
    if 'rotation' in rs[0]:
        NE[d]['rotation'] = {cfg: {k: agg(rs, ['rotation', cfg, k]) for k in ['flow_prevention_rate', 'packet_prevention_rate', 'byte_prevention_rate',
                                                                                  'session_cut_rate', 'collateral_rate']} for cfg in rs[0]['rotation']}
    # paired tests: online vs static cascade at 5% (macro-F1), online cascade vs L1 only
    NE[d]['wil_online_vs_static'] = wil([r['online@0.05']['macro_f1'] for r in rs], [r['static@0.05']['macro_f1'] for r in rs])
OUT['newexp'] = NE
FU = {}
for d in DS:
    fs = sorted(glob.glob(f'{R}{d}_T_[0-9]_full.json'))
    if not fs: continue
    rs = [ld(f) for f in fs]
    FU[d] = {'n_seeds': len(rs)}
    for trig in ['conf', 'fid']:
        FU[d][trig] = {m: {k: agg(rs, [trig, m, k]) for k in ['macro_f1', 'bin_f1', 'fpr']} for m in ['l1', 'static', 'online']}
        FU[d][trig]['labels'] = agg(rs, [trig, 'labels']); FU[d][trig]['esc_online'] = agg(rs, [trig, 'esc_online'])
    for k in ['prevention_conf_l1', 'prevention_conf_l1_prefix']:
        if k in rs[0]:
            FU[d][k] = {m: agg(rs, [k, m]) for m in ['flow_prevention_rate', 'packet_prevention_rate', 'byte_prevention_rate', 'session_cut_rate',
                                                      'collateral_rate', 'detected_flow_recall', 'detection_fpr', 'benign_dropped']}
OUT['full'] = FU
json.dump(OUT, open(R + 'summary.json', 'w'), indent=1)
