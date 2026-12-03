"""Lesion classification from the saved feature table (no GPU or image data needed).

Reproduces Table 3 of the manuscript from ``results/lesion_features_v2.csv`` (written by
``mp_pipeline_v2.py``) and adds the operating-point analysis for the clinical-significance task:
the decision threshold is chosen inside each outer training fold (nested, patient-grouped inner
cross-validation) so that the inner sensitivity is at least 0.80, and is then applied unchanged to
the outer test fold. No information from the outer test fold is used to set the threshold.

Usage:  python classification_cv.py --features results/lesion_features_v2.csv --out results
"""
import argparse, json, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (roc_auc_score, accuracy_score, balanced_accuracy_score, f1_score,
                             cohen_kappa_score, recall_score, confusion_matrix)
from xgboost import XGBClassifier

warnings.filterwarnings('ignore')
SEED, REPEATS, TARGET_SENS = 42, 5, 0.80
ADC = ['adc_mean_e3', 'adc_p10_e3']


def ensemble():
    return VotingClassifier([
        ('rf', RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=2, class_weight='balanced', random_state=SEED)),
        ('svm', SVC(kernel='rbf', C=1.0, probability=True, class_weight='balanced', random_state=SEED)),
        ('xgb', XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                              random_state=SEED, eval_metric='logloss'))], voting='soft')


def ens_pipe():
    return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), SelectKBest(f_classif, k=15), ensemble())


def adc_pipe():
    return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                         LogisticRegression(class_weight='balanced', max_iter=1000))


def boot_ci(y, s, n=2000):
    rng = np.random.RandomState(SEED); v = []
    for _ in range(n):
        i = rng.randint(0, len(y), len(y))
        if len(np.unique(y[i])) == len(np.unique(y)):
            v.append(roc_auc_score(y[i], s[i]) if s.ndim == 1 else roc_auc_score(y[i], s[i], multi_class='ovr'))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def threshold_for_sensitivity(X, y, groups, make, seed):
    """Highest threshold whose inner (grouped 5-fold) out-of-fold sensitivity is >= TARGET_SENS."""
    p = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups):
        p[te] = make().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    pos = np.sort(p[y == 1])[::-1]
    return float(pos[int(np.ceil(TARGET_SENS * len(pos))) - 1])


def run_task(D, ycol, feats, nested_threshold=False):
    le = LabelEncoder().fit(D[ycol]); y = le.transform(D[ycol]); groups = D.ProxID.values; out = {}
    for name, make, cols in (('ensemble', ens_pipe, feats), ('logistic_ADC_only', adc_pipe, ADC)):
        X = D[cols].values; reps = []; first = None
        for r in range(REPEATS):
            prob = np.zeros((len(y), len(le.classes_))); pred_t = np.zeros(len(y), int)
            for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED + r).split(X, y, groups):
                assert not set(groups[tr]) & set(groups[te])
                prob[te] = make().fit(X[tr], y[tr]).predict_proba(X[te])
                if nested_threshold:
                    t = threshold_for_sensitivity(X[tr], y[tr], groups[tr], make, SEED + 100 + r)
                    pred_t[te] = (prob[te, 1] >= t).astype(int)
            pred = prob.argmax(1); s = prob[:, 1] if prob.shape[1] == 2 else prob
            m = {'auc': roc_auc_score(y, s) if s.ndim == 1 else roc_auc_score(y, s, multi_class='ovr'),
                 'accuracy': accuracy_score(y, pred), 'balanced_accuracy': balanced_accuracy_score(y, pred),
                 'macro_f1': f1_score(y, pred, average='macro'), 'qw_kappa': cohen_kappa_score(y, pred, weights='quadratic')}
            if prob.shape[1] == 2:
                m.update(sensitivity=recall_score(y, pred, pos_label=1), specificity=recall_score(y, pred, pos_label=0))
            if nested_threshold:
                m.update(sens_at_nested_threshold=recall_score(y, pred_t, pos_label=1),
                         spec_at_nested_threshold=recall_score(y, pred_t, pos_label=0),
                         bal_acc_at_nested_threshold=balanced_accuracy_score(y, pred_t))
            reps.append({k: float(v) for k, v in m.items()})
            if r == 0: first = (s, pred, pred_t)
        R = pd.DataFrame(reps); s, pred, pred_t = first
        out[name] = {'mean': R.mean().round(3).to_dict(), 'sd': R.std().round(3).to_dict(),
                     'auc_ci95_repeat1': [round(v, 3) for v in boot_ci(y, s)],
                     'confusion_repeat1': confusion_matrix(y, pred).tolist()}
        if nested_threshold:
            out[name]['confusion_nested_threshold_repeat1'] = confusion_matrix(y, pred_t).tolist()
    out.update(n=int(len(y)), patients=int(D.ProxID.nunique()),
               majority_accuracy=float(pd.Series(y).value_counts(normalize=True).max()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--features', default='results/lesion_features_v2.csv')
    ap.add_argument('--out', default='results')
    a = ap.parse_args()
    F = pd.read_csv(a.features)
    feats = [c for c in F.columns if c not in ('lid', 'ProxID', 'clinsig', 'ggg')]
    G = F[F.ggg.notna()].copy(); G['ggg_bin'] = (G.ggg >= 2).astype(int); G['ggg3'] = G.ggg.clip(upper=3).astype(int)
    res = {'task_A_GGG1_vs_GGG2plus': run_task(G, 'ggg_bin', feats),
           'task_B_GGG_1_2_3plus': run_task(G, 'ggg3', feats),
           'task_C_clinsig': run_task(F, 'clinsig', feats, nested_threshold=True),
           'target_sensitivity_inner': TARGET_SENS}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump(res, open(Path(a.out) / 'classification_cv_results.json', 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
