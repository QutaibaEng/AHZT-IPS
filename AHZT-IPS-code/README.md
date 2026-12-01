# AHZT-IPS   the code has been implemented and run on the SPINTRONIC Server....

If you have any question or concern, please contact Qutaiba Alasad at qutaibaeng@tu.edu.iq


Code for **AHZT-IPS: Uncertainty-Guided Adaptation, Bounded Escalation and Hierarchical Trust for Zero-Trust Intrusion Prevention Under Real Distribution Shift**.



## Setup...........
```
cd AHZT-IPS-code
pip install -r requirements.txt        # Python 3.13, CPU only
```
Data goes in `data/`:
* **the  NSL-KDD**: `data/nslkdd/KDDTrain+.txt` and `data/nslkdd/KDDTest+.txt`
  (https://raw.githubusercontent.com/defcom17/NSL_KDD/master/).
* **UNSW-NB15 (raw)**: `data/unsw_raw/UNSW-NB15_1.csv` … `UNSW-NB15_4.csv` and `NUSW-NB15_features.csv`
  (https://research.unsw.edu.au/projects/unsw-nb15-dataset).

Data, cache and results folders are resolved from the package folder; set `AHZT_ROOT` to use another location.


## Running   ...##
```
cd AHZT-IPS-code
bash run_all.sh
```
runs everything for seeds 0-4 and writes `results/summary.json` and `results/RESULTS_SUMMARY.md`.
`NT` sets threads per job (default 1). The fFull run: about 10-12 hours on 2 CPU cores with 16GB RAM.



##     Scripts (`src/`) ............###

| Script | Purpose | Output (`results/`) |
|---|---|---|
| `config.py` | paths | |
| `data.py` | loading, splits, features, context graph | cached partitions in `cache/` |
| `models.py`, `metrics.py` | XGBoost, context attention (dot-product / fidelity), MLP; metrics | |
| `prep_unsw.py` | merge the raw UNSW-NB15 files | `data/unsw.parquet` |
| `run_main.py <nsl\|unsw> <T\|R> <seed>` | Level 1, Level 2, random forest and MLP baselines, cascades, escalation sweep | `<tag>.json`, models, `<tag>_probs.npz` |
| `latency.py` | per-flow compute cost, TreeSHAP/KernelSHAP cost, end-to-end latency with modelled RTT | `latency.json` |
| `drift.py <ds> <seed>` | Level 3: window drift statistics, harmful-window AUROC, prequential adaptation policies | `<tag>_driftA.json`, `<tag>_drift.json`, `<tag>_driftpreds.npz` |
| `adv.py <ds> T <seed>` | transfer FGSM/PGD from the MLP surrogate; Gaussian noise | `<tag>_adv.json` |
| `newexp.py <ds> <seed>` | online escalation budget vs static threshold; calibration of window uncertainty; source-address rotation with host vs host+prefix trust | `<tag>_newexp.json` |
| `full_system.py <ds> <seed>` | complete configuration (uncertainty- vs fidelity-triggered Level 3, online-budget Level 2, prevention with host and host+prefix trust) | `<tag>_full.json` |
| `prevention.py <seed>` | time-ordered UNSW-NB15 replay with trust-based quarantine; sensitivity analysis | `unsw_T_<seed>_prevention.json` |
| `stats.py` | aggregation over seeds; Friedman, Iman-Davenport, Nemenyi, Wilcoxon-Holm | `summary.json` |
| `make_results_summary.py` | all results as Markdown tables | `RESULTS_SUMMARY.md` |
| `regen_probs.py <ds> <split> <seed>` | recreate `<tag>_probs.npz` from saved models | `<tag>_probs.npz` |


`<tag>` = `<nsl|unsw>_<T|R>_<seed>`.


## The Protocols.......__,,
* **R**: stratified random 80/10/10.
* **T** (shifted): UNSW-NB15 train/validation on the January 2015 capture (85/15 stratified), test on the February 2015 capture in time order;
  NSL-KDD train/validation on KDDTrain+ (90/10), test on KDDTest+.
