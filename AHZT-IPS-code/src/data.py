"""The Dataset loading,  splitting, feature engineering and  context-graph construction.


Datasets
  unsw : raw UNSW-NB15 (4 CSVs, 2,540,047 flows, two capture periods)
  nsl  : NSL-KDD (KDDTrain+ / KDDTest+)


Splits
  R : stratified random 80/10/10 (the common, optimistic protocol)
  T : shifted protocol. UNSW: train/val = capture 1 (Jan 22-23 2015, stratified 85/15),
      test = capture 2 (Feb 18 2015). NSL: train/val = KDDTrain+ (90/10), test = KDDTest+.
"""


from config import DATA, CACHE
import numpy as np, pandas as pd, os, pickle
from sklearn.model_selection import train_test_split

K_CTX = 8

NSL_COLS = ['duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes', 'land', 'wrong_fragment', 'urgent', 'hot',
            'num_failed_logins', 'logged_in', 'num_compromised', 'root_shell', 'su_attempted', 'num_root', 'num_file_creations',
            'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login', 'is_guest_login', 'count', 'srv_count',
            'serror_rate', 'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate',
            'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count', 'dst_host_same_srv_rate', 'dst_host_diff_srv_rate',
            'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate',
            'dst_host_rerror_rate', 'dst_host_srv_rerror_rate', 'label', 'difficulty']
NSL_MAP = {}
for c, l in {'DoS': 'back land neptune pod smurf teardrop apache2 mailbomb processtable udpstorm',
             'Probe': 'ipsweep nmap portsweep satan mscan saint',
             'R2L': 'ftp_write guess_passwd imap multihop phf spy warezclient warezmaster sendmail named snmpgetattack snmpguess xlock xsnoop worm',
             'U2R': 'buffer_overflow loadmodule perl rootkit httptunnel ps sqlattack xterm'}.items():
    for a in l.split():
        NSL_MAP[a] = c
NSL_MAP['normal'] = 'Normal'



def _onehot(train, others, col, top):
    vals = train[col].value_counts().index[:top].tolist()
    out = []
    for d in [train] + others:
        m = np.stack([(d[col].values == v) for v in vals], 1).astype(np.float32)
        oth = (~d[col].isin(vals).values).astype(np.float32)[:, None]
        out.append(np.concatenate([m, oth], 1))
    names = [f'{col}={v}' for v in vals] + [f'{col}=other']
    return out, names




def _numeric(train, others, cols):
    """log1p for heavy-tailed non-negative columns, then min-max fitted on train, clipped to [0,1]."""
    Xs = [d[cols].astype(np.float64).values for d in [train] + others]
    Xs = [np.nan_to_num(X, nan=0.0) for X in Xs]
    heavy = (Xs[0].min(0) >= 0) & (Xs[0].max(0) > 100)
    Xs = [np.where(heavy, np.log1p(np.maximum(X, 0)), X) for X in Xs]
    lo, hi = Xs[0].min(0), Xs[0].max(0)
    rng = np.where(hi - lo > 0, hi - lo, 1.0)
    return [np.clip((X - lo) / rng, 0, 1).astype(np.float32) for X in Xs]



def _ctx_by_source(meta):
    """Causal ego-temporal context: indices of the K previous flows (by stime) from the same source IP
    within the same partition; -1 = padding."""
    n = len(meta)
    order = np.lexsort((np.arange(n), meta['stime'].values))
    src = meta['srcip'].values[order]
    codes, _ = pd.factorize(src)
    ctx = -np.ones((n, K_CTX), dtype=np.int64)
    # position within group
    df = pd.DataFrame({'g': codes, 'pos': order})
    grp = df.groupby('g', sort=False)['pos']
    for k in range(1, K_CTX + 1):
        prev = grp.shift(k).values
        ok = ~np.isnan(prev)
        ctx[order[ok], k - 1] = prev[ok].astype(np.int64)
    return ctx




def _ctx_knn(Xq, Xbank, exclude_self):
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=K_CTX + int(exclude_self), algorithm='auto', n_jobs=2).fit(Xbank)
    _, idx = nn.kneighbors(Xq)
    return idx[:, 1:] if exclude_self else idx




def load(name, split, seed=0):
    f = f'{CACHE}{name}_{split}_{seed}.pkl'
    if os.path.exists(f):
        return pickle.load(open(f, 'rb'))
    rs = np.random.RandomState(seed)
    if name == 'unsw':
        df = pd.read_parquet(DATA + 'unsw.parquet')
        df['y'] = df['attack_cat']
        cap1 = df['stime'] < pd.Timestamp('2015-02-01').timestamp()
        if split == 'T':
            d1 = df[cap1]
            tr, va = train_test_split(d1, test_size=0.15, stratify=d1['y'], random_state=seed)
            tr, va = tr.sort_values('stime', kind='stable'), va.sort_values('stime', kind='stable')
            te = df[~cap1].sort_values('stime', kind='stable')
        else:
            tr, rest = train_test_split(df, test_size=0.2, stratify=df['y'], random_state=seed)
            va, te = train_test_split(rest, test_size=0.5, stratify=rest['y'], random_state=seed)
            va, te = va.sort_values('stime', kind='stable'), te.sort_values('stime', kind='stable')
            tr = tr.sort_values('stime', kind='stable')
        # subsample normal training flows (rate r) and re-weight by 1/r
        r = 0.2
        keep = (tr['y'] != 'Normal').values | (rs.rand(len(tr)) < r)
        tr = tr[keep]
        w = np.where(tr['y'].values == 'Normal', 1 / r, 1.0).astype(np.float32)
        drop = ['srcip', 'sport', 'dstip', 'dsport', 'stime', 'ltime', 'attack_cat', 'label', 'day', 'y', 'proto', 'state', 'service']
        num = [c for c in df.columns if c not in drop]
        cats = [('proto', 10), ('state', 10), ('service', 13)]
        classes = ['Normal', 'Generic', 'Exploits', 'Fuzzers', 'DoS', 'Reconnaissance', 'Analysis', 'Backdoor', 'Shellcode', 'Worms']
    else:
        trf = pd.read_csv(DATA + 'nslkdd/KDDTrain+.txt', header=None, names=NSL_COLS)
        tef = pd.read_csv(DATA + 'nslkdd/KDDTest+.txt', header=None, names=NSL_COLS)
        for d in (trf, tef):
            d['y'] = d['label'].map(NSL_MAP)
        assert trf['y'].notna().all() and tef['y'].notna().all()
        if split == 'T':
            tr, va = train_test_split(trf, test_size=0.1, stratify=trf['y'], random_state=seed)
            te = tef
        else:
            tr, rest = train_test_split(trf, test_size=0.2, stratify=trf['y'], random_state=seed)
            va, te = train_test_split(rest, test_size=0.5, stratify=rest['y'], random_state=seed)
        w = np.ones(len(tr), np.float32)
        num = [c for c in NSL_COLS if c not in ('protocol_type', 'service', 'flag', 'label', 'difficulty')]
        cats = [('protocol_type', 3), ('service', 20), ('flag', 11)]
        classes = ['Normal', 'DoS', 'Probe', 'R2L', 'U2R']
    tr, va, te = [d.reset_index(drop=True) for d in (tr, va, te)]
    Xn = _numeric(tr, [va, te], num)
    oh_parts, oh_names = [], []
    for c, top in cats:
        o, nm = _onehot(tr, [va, te], c, top)
        oh_parts.append(o); oh_names += nm
    X = [np.concatenate([Xn[i]] + [p[i] for p in oh_parts], 1) for i in range(3)]
    cidx = {c: i for i, c in enumerate(classes)}
    Y = [d['y'].map(cidx).values.astype(np.int64) for d in (tr, va, te)]
    out = dict(name=name, split=split, classes=classes, feat=num + oh_names, n_num=len(num),
               Xtr=X[0], ytr=Y[0], wtr=w, Xva=X[1], yva=Y[1], Xte=X[2], yte=Y[2])
    if name == 'unsw':
        out['Ctr'], out['Cva'], out['Cte'] = [_ctx_by_source(d) for d in (tr, va, te)]
        out['meta_te'] = te[['srcip', 'dstip', 'stime', 'ltime', 'spkts', 'dpkts', 'sbytes', 'dbytes']].copy()
        out['meta_va'] = va[['srcip', 'dstip', 'stime', 'ltime']].copy()
        out['ctx_mode'] = 'source'
    else:
        out['Ctr'] = _ctx_knn(X[0], X[0], True)
        out['Cva'] = _ctx_knn(X[1], X[0], False)
        out['Cte'] = _ctx_knn(X[2], X[0], False)
        out['ctx_mode'] = 'knn_train_bank'
    pickle.dump(out, open(f, 'wb'), protocol=4)
    return out




if __name__ == '__main__':
    import sys
    for name in ['nsl', 'unsw']:
        for split in ['T', 'R']:
            d = load(name, split, 0)
            print(name, split, d['Xtr'].shape, d['Xva'].shape, d['Xte'].shape,
                  np.bincount(d['ytr'], minlength=len(d['classes'])), np.bincount(d['yte'], minlength=len(d['classes'])))
