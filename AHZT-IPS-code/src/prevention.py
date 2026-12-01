"""NOW THE  Prevention replay on the time-ordered UNSW-NB15 test capture (Feb 18 2015)....
the flow-level features are only available when a flow ends, so the verdict cannot stop the flow it is computed on.
Prevention therefore happens through the zero-trust micro-segmentation: each verdict updates the trust score of the
flow's source entity (EWMA), and a source whose trust falls below theta is quarantined for Q seconds; flows that
START while their source is quarantined are dropped at admission.  We count prevented malicious flows, packets,
bytes and sessions, and benign collateral............ """


from config import RESULTS
import sys, json, heapq, numpy as np, pandas as pd
import data
OUT = RESULTS



def _replay_prefix(df, beta, theta, Q, beta_p, theta_p):
    """Hierarchical trust: a host trust T_h (fast EWMA) and a /24-prefix trust T_p (slow EWMA over all hosts of the prefix);
    a flow is dropped if its host OR its prefix is quarantined."""
    dropped = np.zeros(len(df), bool); first_block = {}
    df = df.assign(pfx=df['srcip'].astype(str).str.rsplit('.', n=1).str[0])
    for pfx, g in df.groupby('pfx', sort=False):
        g = g.sort_values(['stime', 'i'])
        Th, qh, Tp, qp, pend = {}, {}, 1.0, -1.0, []
        st, lt, ss, ii, hs = g['stime'].values, g['ltime'].values, g['s'].values, g['i'].values, g['srcip'].values
        for a in range(len(g)):
            t = st[a]
            while pend and pend[0][0] <= t:
                tv, sv, h = heapq.heappop(pend)
                Th[h] = beta * Th.get(h, 1.0) + (1 - beta) * (1 - sv)
                Tp = beta_p * Tp + (1 - beta_p) * (1 - sv)
                if Th[h] < theta:
                    qh[h] = max(qh.get(h, -1.0), tv + Q); first_block.setdefault(h, tv)
                if Tp < theta_p:
                    qp = max(qp, tv + Q); first_block.setdefault('prefix:' + pfx, tv)
            if t < qh.get(hs[a], -1.0) or t < qp:
                dropped[ii[a]] = True
            else:
                heapq.heappush(pend, (lt[a], ss[a], hs[a]))
    return dropped, first_block






def replay(meta, y, score, beta=0.5, theta=0.6, Q=300.0, gap=60.0, entity='src', prefix=False, beta_p=0.99, theta_p=0.6):
    df = meta.reset_index(drop=True).copy()
    df['ent'] = df['srcip'] if entity == 'src' else df['srcip'].astype(str) + '>' + df['dstip'].astype(str)
    df['mal'] = (y != 0); df['s'] = score; df['i'] = np.arange(len(df))
    dropped = np.zeros(len(df), bool)
    first_block = {}
    if prefix:
        dropped, first_block = _replay_prefix(df, beta, theta, Q, beta_p, theta_p)
    for src, g in ([] if prefix else df.groupby('ent', sort=False)):
        g = g.sort_values(['stime', 'i'])
        T, q_until, pend = 1.0, -1.0, []
        st, lt, ss, ii = g['stime'].values, g['ltime'].values, g['s'].values, g['i'].values
        for a in range(len(g)):
            t = st[a]
            while pend and pend[0][0] <= t:            # apply verdicts that are available before this admission
                tv, sv = heapq.heappop(pend)
                T = beta * T + (1 - beta) * (1 - sv)
                if T < theta and tv >= q_until:
                    q_until = tv + Q; first_block.setdefault(src, tv)
                elif T < theta:
                    q_until = max(q_until, tv + Q)
            if t < q_until:
                dropped[ii[a]] = True                    # dropped at admission: no verdict produced
            else:
                heapq.heappush(pend, (lt[a], ss[a]))
    mal = df['mal'].values; pk = (df['spkts'] + df['dpkts']).values; by = (df['sbytes'] + df['dbytes']).values
    # sessions: same (src,dst), consecutive start times <= gap seconds apart
    df = df.sort_values(['srcip', 'dstip', 'stime'])
    new = (df['srcip'] != df['srcip'].shift()) | (df['dstip'] != df['dstip'].shift()) | (df['stime'].diff() > gap)
    df['sess'] = new.cumsum()
    df['drop'] = dropped[df['i'].values]
    df['md'] = df['drop'] & df['mal']; df['mnd'] = (~df['drop']) & df['mal']
    sm = df.groupby('sess').agg(mal=('mal', 'any'), anydrop=('md', 'any'), notall=('mnd', 'any'))
    sm['alldrop'] = ~sm['notall']
    ms = sm[sm['mal']]
    det = score > 0.5
    return dict(flows=int(len(y)), mal_flows=int(mal.sum()),
                detected_flow_recall=float(det[mal].mean()), detection_fpr=float(det[~mal].mean()),
                prevented_mal_flows=int((dropped & mal).sum()), flow_prevention_rate=float((dropped & mal).sum() / mal.sum()),
                packet_prevention_rate=float(pk[dropped & mal].sum() / pk[mal].sum()), prevented_packets=int(pk[dropped & mal].sum()),
                byte_prevention_rate=float(by[dropped & mal].sum() / by[mal].sum()),
                mal_sessions=int(len(ms)), sessions_cut=int(ms['anydrop'].sum()), session_cut_rate=float(ms['anydrop'].mean()),
                sessions_fully_blocked=float(ms['alldrop'].mean()),
                benign_dropped=int((dropped & ~mal).sum()), collateral_rate=float((dropped & ~mal).sum() / (~mal).sum()),
                benign_dropped_from_attacking_sources=int((dropped & ~mal & df.sort_values('i')['srcip'].isin(set(df.loc[df['mal'], 'srcip'])).values).sum()),
                sources_quarantined=len(first_block),
                mal_sources=int(df.loc[df['mal'], 'srcip'].nunique()),
                benign_only_sources_quarantined=int(len(set(first_block) - set(df.loc[df['mal'], 'srcip']))))

if __name__ == '__main__':
    seed = int(sys.argv[1])
    D = data.load('unsw', 'T', seed); meta, y = D['meta_te'], D['yte']
    import xgboost as xgb
    pr = np.load(f'{OUT}unsw_T_{seed}_probs.npz')
    bst = xgb.Booster(); bst.load_model(f'{OUT}unsw_T_{seed}_xgb.json'); bi = int(bst.attributes()['best_iteration'])
    P1 = bst.predict(xgb.DMatrix(D['Xte']), iteration_range=(0, bi + 1)); P2 = pr['l2fid_s'].astype(np.float32)
    tau = np.quantile(bst.predict(xgb.DMatrix(D['Xva']), iteration_range=(0, bi + 1)).max(1), 0.05)
    esc = P1.max(1) < tau; Pc = P1.copy(); Pc[esc] = P2[esc]
    R = {}
    for nm, P in [('L1', P1), ('L1+L2', Pc)]:
        R[nm] = replay(meta, y, 1 - P[:, 0]); print(nm, R[nm], flush=True)
    dp = f'{OUT}unsw_T_{seed}_driftpreds.npz'
    import os
    if os.path.exists(dp):
        z = np.load(dp)
        for pol in ['fid', 'tv']:
            if pol + '_casc' in z:
                R[f'L1+L2+L3({pol})'] = replay(meta, y, (z[pol + '_casc'] != 0).astype(float)); print(pol, R[f'L1+L2+L3({pol})'], flush=True)
    if seed == 0:   # sensitivity of the quarantine policy (cascade verdicts)
        R['sens'] = {f'theta={th},Q={Q}': replay(meta, y, 1 - Pc[:, 0], theta=th, Q=Q) for th in [0.4, 0.6, 0.8] for Q in [60.0, 300.0, 1800.0]}
        R['entity_pair_L1'] = replay(meta, y, 1 - P1[:, 0], entity='pair')
        R['entity_pair_L1+L2'] = replay(meta, y, 1 - Pc[:, 0], entity='pair')
    json.dump(R, open(f'{OUT}unsw_T_{seed}_prevention.json', 'w'), indent=1)
