"""Metric calculations, cost curves and report figures."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score,
    recall_score, f1_score, confusion_matrix, precision_recall_curve)


def calc_metrics(y, probs, threshold=.5):
    y = np.asarray(y, dtype=int)
    probs = np.asarray(probs, dtype=float)
    pred = (probs >= threshold).astype(int)
    cm = confusion_matrix(y, pred, labels=[0,1])
    return {
        'average_precision':float(average_precision_score(y,probs)),
        'roc_auc':float(roc_auc_score(y,probs)),
        'precision':float(precision_score(y,pred,zero_division=0)),
        'recall':float(recall_score(y,pred,zero_division=0)),
        'f1':float(f1_score(y,pred,zero_division=0)),
        'f1_macro':float(f1_score(y,pred,average='macro',zero_division=0)),
        'confusion_matrix':cm.tolist(),
        'support':{'negative':int((y==0).sum()),'positive':int((y==1).sum())},
        'positive_prevalence':float(y.mean()), 'threshold':float(threshold),
    }


def decision_cost(y, prob, threshold, cost_fp=1.0, cost_fn=5.0):
    y=np.asarray(y,dtype=int)
    guess=(np.asarray(prob)>=threshold)
    fp=int(((y==0)&guess).sum())
    fn=int(((y==1)&(~guess)).sum())
    return float(cost_fp*fp+cost_fn*fn)


def choose_threshold(y, prob, *, cost_fp=1.0, cost_fn=5.0):
    # Validation only. Deterministic grid with documented tie-break.
    grid=np.round(np.arange(.05,.951,.01),2)
    observations=[{'threshold':float(t),'total_cost_units':decision_cost(y,prob,t,cost_fp,cost_fn)} for t in grid]
    best=min(observations,key=lambda r:(r['total_cost_units'],abs(r['threshold']-.5)))
    return best,observations


def make_figures(y_val, scores, y_test, test_prob, threshold, outdir: Path, label=""):
    outdir.mkdir(parents=True,exist_ok=True)
    plt.figure(figsize=(7,4.3))
    for name, p in scores.items():
        precision, recall, _ = precision_recall_curve(y_val, p)
        plt.plot(recall,precision,label=f'{name}: AP {average_precision_score(y_val,p):.3f}')
    plt.xlabel('Recall'); plt.ylabel('Precision'); plt.title(f'Validation precision-recall curves ({label})')
    plt.legend(fontsize=8);plt.grid(alpha=.2);plt.tight_layout()
    plt.savefig(outdir/'validation_pr.png',dpi=160);plt.close()
    cm=confusion_matrix(y_test,(np.asarray(test_prob)>=threshold).astype(int),labels=[0,1])
    fig,ax=plt.subplots(figsize=(5.3,4.3));ax.imshow(cm,cmap='Blues')
    for (i,j),v in np.ndenumerate(cm):
        ax.text(j,i,str(v),ha='center',va='center',fontsize=14)
    ax.set_xticks([0,1],['Retain','Churn']); ax.set_yticks([0,1],['Retain','Churn'])
    ax.set_xlabel('Predicted');ax.set_ylabel('Actual');ax.set_title(f'Held-out test confusion matrix ({label})')
    fig.tight_layout();fig.savefig(outdir/'test_confusion.png',dpi=160);plt.close(fig)
