"""THE  Latency decomposition.  The compute costs are measured on this machine; the edge-to-cloud RTT is NOT measured here and is
a parameter (default U(12,18) ms).  Now the explanations (TreeSHAP) are generated asynchronously, off the decision path, so
they are reported separately and are not part of the per-flow decision latency....."""


from config import RESULTS
import json, time, numpy as np, torch, xgboost as xgb, shap, platform, os
import data, models as M
OUT = RESULTS
rs = np.random.RandomState(0)
torch.set_num_threads(1)





def timeit(f, n):
    ts = []
    for i in range(n):
        t = time.perf_counter(); f(i); ts.append((time.perf_counter() - t) * 1e3)
    ts = np.array(ts[5:])
    return dict(mean_ms=float(ts.mean()), p50_ms=float(np.median(ts)), p95_ms=float(np.quantile(ts, .95)), p99_ms=float(np.quantile(ts, .99)))


R = dict(cpu=platform.processor() or open('/proc/cpuinfo').read().split('model name')[1].split('\n')[0].strip(': '),
         n_threads=1, note='single thread, batch size 1 unless stated')
for name in ['nsl', 'unsw']:
    D = data.load(name, 'T', 0); C = len(D['classes']); tag = f'{name}_T_0'
    bst = xgb.Booster(); bst.load_model(f'{OUT}{tag}_xgb.json'); bi = int(bst.attributes()['best_iteration'])
    bst.set_param({'nthread': 1})
    l2 = M.CtxAttention(D['Xtr'].shape[1], C, 'fid', use_p1=True); l2.load_state_dict(torch.load(f'{OUT}{tag}_l2fid_s.pt')); l2.eval()
    bank = M.bank_of(D, 'te')
    idx = rs.choice(len(D['Xte']), 2000, replace=False)
    X = D['Xte']
    r = {}
    r['L1_single'] = timeit(lambda i: bst.inplace_predict(X[idx[i]:idx[i] + 1], iteration_range=(0, bi + 1)), 1000)
    t = time.perf_counter(); bst.inplace_predict(X[:200000], iteration_range=(0, bi + 1)); dt = time.perf_counter() - t
    r['L1_batched_flows_per_s_1thread'] = float(200000 / dt)




    def l2one(i):
        j = idx[i:i + 1]
        x, c, m = M._gather(X, D['Cte'], j, bank)
        p = bst.inplace_predict(x, iteration_range=(0, bi + 1)).astype(np.float32)
        with torch.no_grad():
            l2(torch.from_numpy(x), torch.from_numpy(c), torch.from_numpy(m), torch.from_numpy(p))
    r['L2_single_incl_ctx_gather'] = timeit(l2one, 1000)
    r['TreeSHAP_single'] = timeit(lambda i: bst.predict(xgb.DMatrix(X[idx[i]:idx[i] + 1]), pred_contribs=True, iteration_range=(0, bi + 1)), 300)
    bg = D['Xtr'][rs.choice(len(D['Xtr']), 50, replace=False)]
    ke = shap.KernelExplainer(lambda Z: bst.inplace_predict(Z.astype(np.float32), iteration_range=(0, bi + 1))[:, 0], bg)
    r['KernelSHAP_single_nsamples500'] = timeit(lambda i: ke.shap_values(X[idx[i]:idx[i] + 1], nsamples=500, silent=True), 25)
    # end-to-end decision latency with the escalation mask observed on the shifted test set (seed 0)
    P1 = bst.predict(xgb.DMatrix(X), iteration_range=(0, bi + 1))
    tau = np.quantile(bst.predict(xgb.DMatrix(D['Xva']), iteration_range=(0, bi + 1)).max(1), 0.05)
    esc = P1.max(1) < tau
    r['escalation_rate_test'] = float(esc.mean())
    n = len(esc)
    l1 = rs.choice(np.array([r['L1_single']['p50_ms']]), n)  # use per-flow median L1 cost
    for lo, hi in [(12, 18)]:
        rtt = rs.uniform(lo, hi, n)
        lat = l1 + esc * (rtt + r['L2_single_incl_ctx_gather']['p50_ms'])
        r[f'e2e_rtt{lo}-{hi}'] = dict(mean_ms=float(lat.mean()), p50_ms=float(np.median(lat)), p95_ms=float(np.quantile(lat, .95)),
                                      p99_ms=float(np.quantile(lat, .99)), max_ms=float(lat.max()))
        # what-if: escalation fixed at 5%
        e5 = rs.rand(n) < 0.05
        lat5 = l1 + e5 * (rtt + r['L2_single_incl_ctx_gather']['p50_ms'])
        r[f'e2e_rtt{lo}-{hi}_esc5'] = dict(mean_ms=float(lat5.mean()), p95_ms=float(np.quantile(lat5, .95)), p99_ms=float(np.quantile(lat5, .99)))
    R[name] = r
    print(name, json.dumps(r, indent=1), flush=True)
json.dump(R, open(f'{OUT}latency.json', 'w'), indent=1)
