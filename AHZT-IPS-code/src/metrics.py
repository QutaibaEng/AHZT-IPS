import numpy as np
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score, roc_auc_score



def metrics(y, pred, score=None):
    yb, pb = (y != 0).astype(int), (pred != 0).astype(int)
    out = dict(acc=accuracy_score(y, pred), macro_f1=f1_score(y, pred, average='macro'),
               weighted_f1=f1_score(y, pred, average='weighted'),
               bin_precision=precision_score(yb, pb, zero_division=0), bin_recall=recall_score(yb, pb, zero_division=0),
               bin_f1=f1_score(yb, pb, zero_division=0),
               fpr=float(((pb == 1) & (yb == 0)).sum() / max(1, (yb == 0).sum())))
    if score is not None and len(np.unique(yb)) == 2:
        out['auroc'] = roc_auc_score(yb, score)
    out['per_class_f1'] = f1_score(y, pred, average=None, labels=np.arange(int(max(y.max(), pred.max())) + 1), zero_division=0).tolist()
    return {k: (float(v) if not isinstance(v, list) else v) for k, v in out.items()}
