"""Write THE  RESULTS_SUMMARY.md: all of the reported numbers as Markdown tables, generated from results/summary.json."""



from config import RESULTS
import json, sys


S = json.load(open(sys.argv[1] if len(sys.argv) > 1 else RESULTS + 'summary.json'))
out = sys.argv[2] if len(sys.argv) > 2 else RESULTS + 'RESULTS_SUMMARY.md'
L = []
w = L.append
pm = lambda v, n=3: f'{v[0]:.{n}f} ± {v[1]:.{n}f}'
pc = lambda x, n=2: f'{100 * x:.{n}f}%'
w('# AHZT-IPS: complete results summary (generated from results/summary.json)\n')
w('All values are means over five seeds (± sample standard deviation where shown). R = stratified random split; T = shifted split '
  '(UNSW-NB15: January 2015 capture → February 2015 capture; NSL-KDD: KDDTrain+ → KDDTest+).\n')
w('## 1. Main comparison (macro-F1)\n')
w('| Method | NSL R | NSL T | UNSW R | UNSW T |\n|---|---|---|---|---|')
M = S['main']
for m in ['L1 XGBoost', 'Random forest', 'MLP', 'L2 dot (standalone)', 'L2 fidelity (standalone)', 'L1+L2 dot (cascade)', 'L1+L2 fidelity (cascade)']:
    w(f'| {m} | ' + ' | '.join(pm(M[s][m]['macro_f1']) for s in ['nsl_R', 'nsl_T', 'unsw_R', 'unsw_T']) + ' |')
w('\n### Shifted split: accuracy / binary F1 / FPR\n')
w('| Method | NSL acc | NSL binF1 | NSL FPR | UNSW acc | UNSW binF1 | UNSW FPR |\n|---|---|---|---|---|---|---|')
for m in ['L1 XGBoost', 'Random forest', 'MLP', 'L2 dot (standalone)', 'L2 fidelity (standalone)', 'L1+L2 dot (cascade)', 'L1+L2 fidelity (cascade)']:
    r = [M['nsl_T'][m], M['unsw_T'][m]]
    w(f'| {m} | {r[0]["acc"][0]:.4f} | {r[0]["bin_f1"][0]:.4f} | {pc(r[0]["fpr"][0])} | {r[1]["acc"][0]:.4f} | {r[1]["bin_f1"][0]:.4f} | {pc(r[1]["fpr"][0])} |')
for s in ['nsl_T', 'unsw_T']:
    w(f'\n{s}: escalation on test at e=5% = {pc(M[s]["esc_rate_test"])}; L1 accuracy on escalated = {pc(M[s]["l1_acc_on_esc"])}; '
      f'L2 accuracy on escalated = {pc(M[s]["l2_acc_on_esc"])}; learned fidelity temperature t = {M[s]["tau_fid"]}; '
      f'per-class F1 (L1) = {[round(x, 3) for x in M[s]["per_class_f1_l1"]]} for classes {M[s]["classes"]}; '
      f'escalation sweep = { {e: (round(v["l2fid_s"], 4), round(v["esc_test"], 4)) for e, v in M[s]["esc_sweep"].items()} }')
fr = S['friedman']
w(f'\n## 2. Statistics\n\nFriedman: N={fr["N"]}, k={fr["k"]}, chi2={fr["chi2"]:.3f}, df={fr["df"]}, p={fr["p"]:.3e}; Iman-Davenport F={fr["iman_davenport_F"]:.3f} '
  f'df={fr["F_df"]}; Nemenyi CD={fr["nemenyi_CD"]:.3f}.\n\nAverage ranks: ' + ', '.join(f'{k}: {v:.2f}' for k, v in sorted(fr['avg_rank'].items(), key=lambda t: t[1])) + '\n')
w('| Wilcoxon (macro-F1, 20 blocks) | median diff | W | n | p | p (Holm) | r |\n|---|---|---|---|---|---|---|')
for k, v in S['wilcoxon_main'].items():
    w(f'| {k} | {v["median_diff"]:.4f} | {v["W"]:.0f} | {v["n"]} | {v["p"]:.4g} | {v["p_holm"]:.4g} | {v["r"]:.2f} |')
w('\n| Wilcoxon (adaptation, 10 runs) | median diff | W | n | p | p (Holm) |\n|---|---|---|---|---|---|')
for k, v in S['wilcoxon_adapt'].items():
    w(f'| {k} | {v["median_diff"]:.4f} | {v["W"]:.0f} | {v["n"]} | {v["p"]:.4g} | {v["p_holm"]:.4g} |')
w(f'\nFriedman over adaptation policies: {S.get("friedman_adapt")}\n')
w('## 3. Level ablation (shifted splits; Level 3 = fidelity-triggered)\n')
w('| Config | NSL macro-F1 | NSL binF1 | NSL FPR | UNSW macro-F1 | UNSW binF1 | UNSW FPR |\n|---|---|---|---|---|---|---|')
st = S['stage']
for k in ['L1', 'L1+L2', 'L1+L3', 'L1+L2+L3']:
    w(f'| {k} | {pm(st["nsl"][k])} | {st["nsl"][k + " binF1"][0]:.4f} | {pc(st["nsl"][k + " fpr"][0])} | {pm(st["unsw"][k])} | {st["unsw"][k + " binF1"][0]:.4f} | {pc(st["unsw"][k + " fpr"][0])} |')
w(f'\nLabels per run: NSL {st["nsl"]["labels"]}, UNSW {st["unsw"]["labels"]}\n')
w('## 4. Drift detection (window statistics)\n')
for d in ['unsw', 'nsl']:
    dr = S['drift'][d]
    w(f'**{d}** (W={dr["W"]}, cooldown={dr["cooldown"]}, budget={dr["budget"]}); meta: {json.dumps({k: round(v, 4) for k, v in dr["meta"].items()})}\n')
    w('| Statistic | FAR (val) | alarm rate (test) | AUROC harmful | Spearman (binary err) | delay (windows) |\n|---|---|---|---|---|---|')
    for k, v in dr['detection'].items():
        w(f'| {k} | {v["far_val"]:.3f} | {v["alarm_rate_test"]:.3f} | {v["auroc_harm"] if v["auroc_harm"] is None else round(v["auroc_harm"], 3)} | {v["spearman_err"]:.3f} | {v["delay_windows"]} |')
    w('\n| Adaptation policy | macro-F1 | binF1 | FPR | updates | labels | macro-F1 with L2 (static) |\n|---|---|---|---|---|---|---|')
    for k, v in dr['adaptation'].items():
        w(f'| {k} | {pm(v["macro_f1"])} | {v["bin_f1"][0]:.4f} | {pc(v["fpr"][0])} | {v["updates"][0]:.1f} | {v["labels"][0]:.0f} | {v["macro_f1_casc"][0]:.4f} |')
    w('')
NE = S['newexp']
w('## 5. Bounded escalation budget (Level 1+2 cascade)\n')
w('| Dataset | Config | escalated | worst window | macro-F1 | FPR | mean lat (ms) | p95 | p99 |\n|---|---|---|---|---|---|---|---|---|')
for d in ['nsl', 'unsw']:
    for c in ['L1_only', 'static@0.05', 'online@0.05', 'static@0.01', 'online@0.01']:
        x = NE[d][c]
        w(f'| {d} | {c} | {pc(x["esc_rate"][0])} | {pc(x["esc_max_window"][0], 1)} | {pm(x["macro_f1"])} | {pc(x["fpr"][0])} | {x["lat_mean"][0]:.2f} | {x["lat_p95"][0]:.2f} | {x["lat_p99"][0]:.2f} |')
w('\nWilcoxon online vs static (5%): ' + json.dumps({d: NE[d]['wil_online_vs_static'] for d in ['nsl', 'unsw']}) + '\n')
w('## 6. Calibration / Proposition 1 (window mean uncertainty vs multi-class window error)\n')
w('| Dataset | val D_U | val err | val ECE | test D_U | test err | test ECE | Pearson | Spearman |\n|---|---|---|---|---|---|---|---|---|')
for d in ['nsl', 'unsw']:
    c = NE[d]['calib']
    w(f'| {d} | ' + ' | '.join(f'{c[k][0]:.4f}' for k in ['val_mean_u', 'val_err', 'ece_val', 'test_mean_u', 'test_err', 'ece_test', 'pearson_test', 'spearman_test']) + ' |')
w('\n## 7. Prevention (UNSW-NB15 time-ordered replay, 1,452,844 flows, 299,068 malicious)\n')
P = S['prevention']
w('| Verdicts | det. recall | det. FPR | flows prev. | packets prev. | bytes prev. | sessions cut | fully blocked | benign dropped | collateral | benign from attacking hosts | benign-only sources quarantined |\n|---|---|---|---|---|---|---|---|---|---|---|---|')
for k, v in P.items():
    if k in ('sens', 'n_seeds'): continue
    g = lambda m: v[m][0] if m in v else float('nan')
    w(f'| {k} | {pc(g("detected_flow_recall"))} | {pc(g("detection_fpr"))} | {pc(g("flow_prevention_rate"))} | {pc(g("packet_prevention_rate"))} | {pc(g("byte_prevention_rate"))} | '
      f'{pc(g("session_cut_rate"))} | {pc(g("sessions_fully_blocked"))} | {g("benign_dropped"):,.0f} | {pc(g("collateral_rate"))} | {g("benign_dropped_from_attacking_sources"):,.0f} | {g("benign_only_sources_quarantined"):.1f} |')
w('\nSensitivity (seed 0, L1+L2 verdicts): ' + '; '.join(f'{k}: prev {pc(v["flow_prevention_rate"])}, coll {pc(v["collateral_rate"])}' for k, v in P['sens'].items()) + '\n')
w('### Source-address rotation (L1 verdicts; flows prevented / packets prevented / collateral)\n')
w('| Config | flows | packets | bytes | sessions cut | collateral |\n|---|---|---|---|---|---|')
for k, v in NE['unsw']['rotation'].items():
    w(f'| {k} | {pc(v["flow_prevention_rate"][0])} | {pc(v["packet_prevention_rate"][0])} | {pc(v["byte_prevention_rate"][0])} | {pc(v["session_cut_rate"][0])} | {pc(v["collateral_rate"][0])} |')
FU = S['full']
w('\n## 8. Complete configuration (uncertainty- vs fidelity-triggered Level 3)\n')
w('| Dataset | Trigger | L1 adapted macro-F1 | binF1 | FPR | + L2 online macro-F1 | + L2 static macro-F1 | labels | online escalation |\n|---|---|---|---|---|---|---|---|---|')
for d in ['nsl', 'unsw']:
    for t in ['conf', 'fid']:
        x = FU[d][t]
        w(f'| {d} | {t} | {pm(x["l1"]["macro_f1"])} | {x["l1"]["bin_f1"][0]:.4f} | {pc(x["l1"]["fpr"][0])} | {pm(x["online"]["macro_f1"])} | {pm(x["static"]["macro_f1"])} | {x["labels"][0]:.0f} | {pc(x["esc_online"][0])} |')
for k in ['prevention_conf_l1', 'prevention_conf_l1_prefix']:
    w(f'\n{k}: ' + ', '.join(f'{m}={v[0]:.4f}' for m, v in FU['unsw'][k].items()))
w('\n## 9. Adversarial and noise robustness (shifted splits)\n')
for d in ['nsl', 'unsw']:
    w(f'**{d}**: ' + '; '.join(f'{k}: ' + ', '.join(f'{m}={v[0]:.3f}±{v[1]:.3f}' for m, v in vals.items()) for k, vals in S['adv'][d].items() if k != 'n_seeds') + '\n')
w('## 10. Latency (one thread, Intel Xeon 2.8 GHz; RTT modelled U(12,18) ms)\n')
for d in ['nsl', 'unsw']:
    w(f'**{d}**: ' + json.dumps(S['latency'][d]) + '\n')
open(out, 'w').write('\n'.join(L) + '\n')
print('wrote', out)
