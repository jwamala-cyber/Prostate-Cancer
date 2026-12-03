# %% [markdown]
# # Multiparametric (T2W + ADC) Attention U-Net lesion segmentation and ensemble Gleason Grade Group classification, version 2
#
# Version 2 of the study for the BMC Artificial Intelligence revision. Compared with the original submission:
#
# * **Inputs:** axial T2W plus the ADC map, resampled onto the T2W grid in physical (scanner) space.
# * **Reference standard:** expert lesion contours from PROSTATEx_masks (Cuocolo et al., Eur J Radiol 2021;138:109647, CC BY 4.0) replace synthetic spheres.
# * **Splits:** patient-level 70/10/20 train/validation/test; the validation set is used only for model selection, the test set only once.
# * **Metrics:** one numpy implementation of Dice, IoU and detection for training, validation and test.
# * **Labels:** Gleason Grade Group comes only from PROSTATEx-2 histopathology (112 lesions). Clinical significance (PROSTATEx) is a secondary task.
# * **Validation:** classification uses 5 x 5-fold cross-validation grouped by patient, with feature selection inside each fold, and reports AUC with 95% CI and quadratic-weighted kappa (the PROSTATEx-2 challenge metric).
#
# Use a GPU runtime and run all cells. You will be asked once to allow Google Drive access.

# %%
from google.colab import drive
drive.mount('/content/drive')

# %%
!pip -q install SimpleITK xgboost scikit-image
!test -d /content/PROSTATEx_masks || git clone -q --depth 1 https://github.com/rcuocolo/PROSTATEx_masks.git /content/PROSTATEx_masks

# %%
import os, re, json, glob, platform, random, importlib, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np, pandas as pd, SimpleITK as sitk, cv2
import matplotlib.pyplot as plt
from scipy import ndimage, stats
from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (classification_report, confusion_matrix, ConfusionMatrixDisplay, roc_auc_score, roc_curve,
                             accuracy_score, balanced_accuracy_score, f1_score, cohen_kappa_score, recall_score)
from xgboost import XGBClassifier
from skimage.feature import graycomatrix, graycoprops
import tensorflow as tf
from tensorflow.keras import layers, Model, backend as K

REPO = Path('/content/PROSTATEx_masks/Files')
BASE = Path('/content/drive/MyDrive/Prostate Cancer')
def find_csv(name):
    for root, dirs, files in os.walk(BASE):
        dirs[:] = [d for d in dirs if d not in ('dcmimages', 'output', '.ipynb_checkpoints') and not d.startswith(('PKG', 'manifest', 'revision'))]
        for f in files:
            if f.lower() == name.lower(): return Path(root) / f
    raise FileNotFoundError(name)
UNIFIED = find_csv('Unified-Findings.csv'); PX2_FIND = find_csv('ProstateX-2-Findings-Train.csv')
OUT = BASE / 'revision_outputs_v2'; OUT.mkdir(exist_ok=True)
SEED = 42; IMG = 256; CROP = (48, 208); EPOCHS = 100; BATCH = 16; THR = 0.5; ADC_MAX = 3000.0
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
RESULTS = {}

vers = {'python': platform.python_version()}
for p in ['numpy', 'pandas', 'scipy', 'sklearn', 'xgboost', 'tensorflow', 'keras', 'SimpleITK', 'cv2', 'skimage', 'matplotlib']:
    try: vers[p] = importlib.import_module(p).__version__
    except Exception: vers[p] = 'n/a'
vers['gpu'] = str(tf.config.list_physical_devices('GPU')); print(json.dumps(vers, indent=1)); RESULTS['versions'] = vers

# %% Labels: PROSTATEx_Classes (299 contoured lesions) linked to PROSTATEx-2 histopathological GGG by scanner position
cls = pd.read_csv(REPO / 'lesions/PROSTATEx_Classes.csv')
cls[['ProxID', 'fid']] = cls.ID.str.extract(r'(ProstateX-\d+)_Finding(\d+)')
cls['fid'] = cls.fid.astype(int); cls['clinsig'] = cls['Clinically Significant'].astype(str).str.lower().eq('true')
uni = pd.read_csv(UNIFIED); px2 = pd.read_csv(PX2_FIND)
pxf = uni[uni.dataset == 'ProstateX'].rename(columns={'proxid': 'ProxID'}).drop_duplicates(['ProxID', 'fid'])[['ProxID', 'fid', 'pos', 'zone']]
cls = cls.merge(pxf, on=['ProxID', 'fid'], how='left')
P = lambda s: np.array([float(v) for v in str(s).split()])
def px2_ggg(r):
    c = px2[px2.ProxID == r.ProxID]
    if c.empty or pd.isna(r.pos): return np.nan
    d = [np.linalg.norm(P(r.pos) - P(q)) for q in c.pos]
    return float(c.ggg.iloc[int(np.argmin(d))]) if min(d) < 3.0 else np.nan
cls['ggg_path'] = cls.apply(px2_ggg, axis=1)   # histopathological GGG (PROSTATEx-2) only
print('Contoured lesions:', len(cls), '| clinically significant:', int(cls.clinsig.sum()),
      '| with histopathological GGG:', int(cls.ggg_path.notna().sum()), cls.ggg_path.value_counts().sort_index().to_dict())
chk = cls[cls.ggg_path.notna()]
print('Agreement of repository GGG column with PROSTATEx-2 GGG:',
      float((pd.to_numeric(chk['Gleason Grade Group'], errors='coerce') == chk.ggg_path).mean()))
RESULTS['labels'] = {'contoured_lesions': int(len(cls)), 'clinsig': int(cls.clinsig.sum()),
                     'ggg_path_n': int(cls.ggg_path.notna().sum()),
                     'ggg_path_dist': {int(k): int(v) for k, v in cls.ggg_path.value_counts().sort_index().items()}}

# %% Load T2W + ADC (ADC resampled onto T2W in physical space) and expert lesion masks
img_list = pd.read_csv(REPO / 'lesions/Image_list.csv')
def read(p): return sitk.ReadImage(str(p))
def to_t2(moving, ref, interp=sitk.sitkLinear):
    return sitk.Resample(moving, ref, sitk.Transform(), interp, 0.0, moving.GetPixelID())
def rs(stack, interp): return np.stack([cv2.resize(s, (IMG, IMG), interpolation=interp) for s in stack], 0)

patients, lesion_rows, skipped = {}, [], []
for r in img_list.itertuples():
    pid = r.T2.split('_')[0]
    try:
        t2 = read(REPO / f'lesions/Images/T2/{r.T2}.nii.gz'); adc = read(REPO / f'lesions/Images/ADC/{r.ADC}.nii.gz')
    except Exception as e:
        skipped.append((pid, str(e)[:80])); continue
    adc_t2 = sitk.GetArrayFromImage(to_t2(sitk.Cast(adc, sitk.sitkFloat32), t2)).astype(np.float32)
    a_t2 = sitk.GetArrayFromImage(t2).astype(np.float32)                               # (slices, rows, cols)
    p1, p99 = np.percentile(a_t2, [1, 99]); a_t2 = np.clip((a_t2 - p1) / (p99 - p1 + 1e-6), 0, 1)
    adc_n = np.clip(adc_t2 / ADC_MAX, 0, 1)
    lab = np.zeros(a_t2.shape, np.int16)
    for mf in sorted(glob.glob(str(REPO / f'lesions/Masks/T2/{pid}-Finding*-*_ROI.nii.gz'))):
        fid = int(re.search(r'Finding(\d+)', mf).group(1))
        m = read(mf)
        if m.GetSize() != t2.GetSize() or not np.allclose(m.GetSpacing(), t2.GetSpacing(), atol=1e-3):
            m = to_t2(m, t2, sitk.sitkNearestNeighbor)
        m = sitk.GetArrayFromImage(m) > 0
        row = cls[(cls.ProxID == pid) & (cls.fid == fid)]
        if row.empty or m.sum() == 0: skipped.append((pid, f'finding {fid} not labelled/empty')); continue
        lid = len(lesion_rows) + 1; lab[m & (lab == 0)] = lid
        sx, sy, sz = t2.GetSpacing()
        lesion_rows.append({'lid': lid, 'ProxID': pid, 'fid': fid, 'clinsig': bool(row.clinsig.iloc[0]),
                            'ggg_path': row.ggg_path.iloc[0], 'zone': row.zone.iloc[0],
                            'vol_mm3': float(m.sum() * sx * sy * sz),
                            'px_area_scale': float(sx * sy * (t2.GetSize()[0] / IMG) * (t2.GetSize()[1] / IMG) * sz)})
    patients[pid] = dict(t2=rs(a_t2, cv2.INTER_LINEAR).astype(np.float16), adc=rs(adc_n, cv2.INTER_LINEAR).astype(np.float16),
                         lab=rs(lab, cv2.INTER_NEAREST))
lesions = pd.DataFrame(lesion_rows)
print(f'Loaded {len(patients)} patients, {len(lesions)} contoured lesions, {sum(v["t2"].shape[0] for v in patients.values())} slices;',
      f'skipped: {len(skipped)}'); print(skipped[:10])
RESULTS['loaded'] = {'patients': len(patients), 'lesions': int(len(lesions)), 'skipped': skipped,
                     'lesion_volume_mm3_median_iqr': [float(np.percentile(lesions.vol_mm3, q)) for q in (50, 25, 75)]}

# %% Patient-level split 70/10/20, stratified by the patient's most significant lesion
pids = np.array(sorted(patients))
def pclass(p):
    l = lesions[lesions.ProxID == p]
    return 0 if l.empty else int(l.clinsig.any()) + int(l.ggg_path.notna().any()) * 2
strat = np.array([pclass(p) for p in pids])
try:
    p_trv, p_te = train_test_split(pids, test_size=0.20, random_state=SEED, stratify=strat)
    p_tr, p_va = train_test_split(p_trv, test_size=0.125, random_state=SEED, stratify=strat[np.isin(pids, p_trv)])
except ValueError:
    p_trv, p_te = train_test_split(pids, test_size=0.20, random_state=SEED)
    p_tr, p_va = train_test_split(p_trv, test_size=0.125, random_state=SEED)
SPLIT = {'train': sorted(p_tr), 'val': sorted(p_va), 'test': sorted(p_te)}
assert not (set(p_tr) & set(p_va) or set(p_tr) & set(p_te) or set(p_va) & set(p_te))
json.dump(SPLIT, open(OUT / 'patient_split.json', 'w'), indent=1)
a, b = CROP
def stack(pl):
    X = np.concatenate([np.stack([patients[p]['t2'], patients[p]['adc']], -1)[:, a:b, a:b] for p in pl]).astype(np.float32)
    L = np.concatenate([patients[p]['lab'][:, a:b, a:b] for p in pl])
    return X, (L > 0).astype(np.uint8)[..., None], L
DATA = {k: stack(v) for k, v in SPLIT.items()}
rows = []
for k, (X, Y, L) in DATA.items():
    les = lesions[lesions.ProxID.isin(SPLIT[k])]; pos = Y.reshape(len(Y), -1).any(1)
    rows.append({'set': k, 'patients': len(SPLIT[k]), 'lesions': len(les), 'lesions_in_crop': len(np.setdiff1d(np.unique(L), [0])),
                 'clinsig_lesions': int(les.clinsig.sum()), 'slices': len(Y), 'lesion_slices': int(pos.sum()),
                 'lesion_free_slices': int((~pos).sum()), 'lesion_pixel_%': round(100 * float(Y.mean()), 3),
                 **{f'GGG{g}': int((les.ggg_path == g).sum()) for g in range(1, 6)}})
split_table = pd.DataFrame(rows); print(split_table.to_string(index=False)); split_table.to_csv(OUT / 'table_split.csv', index=False)
RESULTS['split_table'] = split_table.to_dict('records')

# %% One metric definition for training, validation and test
def seg_metrics(y_true, y_prob, thr=THR):
    yt = y_true.reshape(len(y_true), -1).astype(bool); yp = y_prob.reshape(len(y_prob), -1) > thr
    inter = (yt & yp).sum(1); st = yt.sum(1); sp = yp.sum(1); les = st > 0
    I, T, Pp = inter.sum(), st.sum(), sp.sum()
    return {'dice_lesion_slices': float((2 * inter[les] / (st[les] + sp[les])).mean()) if les.any() else np.nan,
            'iou_lesion_slices': float((inter[les] / (st[les] + sp[les] - inter[les])).mean()) if les.any() else np.nan,
            'dice_pooled': float(2 * I / (T + Pp)) if (T + Pp) else np.nan,
            'iou_pooled': float(I / (T + Pp - I)) if (T + Pp - I) else np.nan,
            'lesion_slice_detection_rate': float((inter[les] > 0).mean()) if les.any() else np.nan,
            'false_positive_rate_lesion_free_slices': float((sp[~les] > 0).mean()) if (~les).any() else np.nan,
            'pixel_accuracy': float((yt == yp).mean()), 'all_background_pixel_accuracy': float(1 - yt.mean()),
            'n_slices': int(len(yt)), 'n_lesion_slices': int(les.sum())}

def lesion_detection(L, y_prob, sig_ids=None, thr=THR):
    pred = y_prob[..., 0] > thr; ids = [i for i in np.unique(L) if i > 0]
    hit = {i: bool((pred & (L == i)).any()) for i in ids}
    comp, n = ndimage.label(pred)
    fp = sum(1 for c in range(1, n + 1) if not ((comp == c) & (L > 0)).any())
    out = {'lesions': len(ids), 'lesions_detected': int(sum(hit.values())),
           'lesion_sensitivity': float(np.mean(list(hit.values()))) if ids else np.nan, 'false_positive_components': int(fp)}
    if sig_ids is not None:
        s = [hit[i] for i in ids if i in sig_ids]
        out.update({'clinsig_lesions': len(s), 'clinsig_detected': int(sum(s)), 'clinsig_sensitivity': float(np.mean(s)) if s else np.nan})
    return out

# %% Attention U-Net (manuscript architecture: 64-128-256-512 filters, three attention gates) with 2 input channels
def attention_block(x, g, inter):
    tx = layers.BatchNormalization()(layers.Conv2D(inter, 1, padding='same')(x))
    pg = layers.BatchNormalization()(layers.Conv2D(inter, 1, padding='same')(g))
    f = layers.Activation('relu')(layers.Add()([tx, pg]))
    a_ = layers.Activation('sigmoid')(layers.BatchNormalization()(layers.Conv2D(1, 1, padding='same')(f)))
    return layers.Multiply()([x, a_])
def build_attention_unet(shape):
    inp = layers.Input(shape); cv = lambda t, n: layers.Conv2D(n, 3, activation='relu', padding='same')(t)
    c1 = cv(cv(inp, 64), 64); p1 = layers.MaxPooling2D()(c1)
    c2 = cv(cv(p1, 128), 128); p2 = layers.MaxPooling2D()(c2)
    c3 = cv(cv(p2, 256), 256); p3 = layers.MaxPooling2D()(c3)
    c4 = cv(cv(p3, 512), 512)
    u1 = layers.UpSampling2D()(c4); c5 = cv(cv(layers.concatenate([u1, attention_block(c3, u1, 256)]), 256), 256)
    u2 = layers.UpSampling2D()(c5); c6 = cv(cv(layers.concatenate([u2, attention_block(c2, u2, 128)]), 128), 128)
    u3 = layers.UpSampling2D()(c6); c7 = cv(cv(layers.concatenate([u3, attention_block(c1, u3, 64)]), 64), 64)
    return Model(inp, layers.Conv2D(1, 1, activation='sigmoid')(c7))
def soft_dice_loss(y, p, eps=1.0):
    y = K.cast(y, 'float32'); i_ = K.sum(y * p); return 1 - (2 * i_ + eps) / (K.sum(y) + K.sum(p) + eps)
def bce_dice(y, p): return tf.keras.losses.binary_crossentropy(y, p) + soft_dice_loss(y, p)

Xtr_all, Ytr_all, _ = DATA['train']
posi = np.where(Ytr_all.reshape(len(Ytr_all), -1).any(1))[0]
negi = np.random.RandomState(SEED).choice(np.setdiff1d(np.arange(len(Ytr_all)), posi), len(posi), replace=False)
tri = np.concatenate([posi, negi])
def augment(x, y):
    flip = tf.random.uniform(()) > 0.5
    x = tf.cond(flip, lambda: tf.image.flip_left_right(x), lambda: x); y = tf.cond(flip, lambda: tf.image.flip_left_right(y), lambda: y)
    x = x * tf.random.uniform((1, 1, 2), 0.9, 1.1)
    return tf.clip_by_value(x, 0, 1), y
ds = (tf.data.Dataset.from_tensor_slices((Xtr_all[tri], Ytr_all[tri].astype(np.float32))).shuffle(len(tri), seed=SEED)
      .map(augment, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH).prefetch(tf.data.AUTOTUNE))
mon = np.random.RandomState(SEED).choice(len(Xtr_all), min(800, len(Xtr_all)), replace=False)
Xva, Yva, Lva = DATA['val']
class SameMetricLogger(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        tr = seg_metrics(Ytr_all[mon], self.model.predict(Xtr_all[mon], batch_size=32, verbose=0))
        va = seg_metrics(Yva, self.model.predict(Xva, batch_size=32, verbose=0))
        for k in ('dice_lesion_slices', 'dice_pooled', 'lesion_slice_detection_rate', 'false_positive_rate_lesion_free_slices'):
            logs[f'train_{k}'] = tr[k]; logs[f'val_{k}'] = va[k]
        print(f" | Dice(lesion slices) train={tr['dice_lesion_slices']:.3f} val={va['dice_lesion_slices']:.3f}")
model = build_attention_unet((b - a, b - a, 2))
model.compile(optimizer=tf.keras.optimizers.Adam(3e-4), loss=bce_dice)
ckpt = OUT / 'best_seg_model_v2.keras'
hist = model.fit(ds, validation_data=(Xva, Yva.astype(np.float32)), epochs=EPOCHS, callbacks=[
    SameMetricLogger(),
    tf.keras.callbacks.ModelCheckpoint(ckpt, monitor='val_dice_lesion_slices', mode='max', save_best_only=True),
    tf.keras.callbacks.EarlyStopping(monitor='val_dice_lesion_slices', mode='max', patience=20, start_from_epoch=15),
    tf.keras.callbacks.CSVLogger(OUT / 'training_history_v2.csv')])

# %% Complete learning curve with the selected epoch
h = pd.read_csv(OUT / 'training_history_v2.csv'); h['epoch'] += 1
best = int(h.loc[h.val_dice_lesion_slices.idxmax(), 'epoch'])
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].plot(h.epoch, h.loss, 'o-', ms=3, label='Training loss'); ax[0].plot(h.epoch, h.val_loss, 's-', ms=3, label='Validation loss')
ax[1].plot(h.epoch, h.train_dice_lesion_slices, 'o-', ms=3, label='Training Dice (lesion slices)')
ax[1].plot(h.epoch, h.val_dice_lesion_slices, 's-', ms=3, label='Validation Dice (lesion slices)')
for x_, yl in zip(ax, ['BCE + Dice loss', 'Dice coefficient']):
    x_.axvline(best, ls='--', c='grey', label=f'Selected epoch ({best})'); x_.set_xlabel('Epoch'); x_.set_ylabel(yl); x_.legend()
plt.tight_layout(); plt.savefig(OUT / 'figure_learning_curve_v2.png', dpi=300); plt.show()
RESULTS['selected_epoch'] = best; RESULTS['epochs_run'] = int(h.epoch.max())
h.to_csv(OUT / 'training_history_v2_1based.csv', index=False)

# %% Validation and test segmentation metrics with the selected model
best_model = tf.keras.models.load_model(ckpt, compile=False)
seg, PROB = {}, {}
for k in ('val', 'test'):
    X, Y, L = DATA[k]; PROB[k] = best_model.predict(X, batch_size=32, verbose=0)
    sig = set(lesions[lesions.ProxID.isin(SPLIT[k]) & lesions.clinsig].lid)
    seg[k] = {**seg_metrics(Y, PROB[k]), **lesion_detection(L, PROB[k], sig)}
seg_df = pd.DataFrame(seg).T; print(seg_df.round(4).to_string()); seg_df.to_csv(OUT / 'table_segmentation_v2.csv')
RESULTS['segmentation'] = seg

# %% Figures: example test predictions and Figure 1
Xte, Yte, Lte = DATA['test']; pos_te = np.where(Yte.reshape(len(Yte), -1).any(1))[0]
order = pos_te[np.argsort(-Yte[pos_te].reshape(len(pos_te), -1).sum(1))][:4]
fig, axs = plt.subplots(len(order), 3, figsize=(10, 3.4 * len(order)), squeeze=False)
for r_, i in enumerate(order):
    axs[r_, 0].imshow(Xte[i, ..., 0], cmap='gray'); axs[r_, 0].set_title('T2W')
    axs[r_, 1].imshow(Xte[i, ..., 1], cmap='gray'); axs[r_, 1].set_title('ADC')
    axs[r_, 2].imshow(Xte[i, ..., 0], cmap='gray'); axs[r_, 2].contour(Yte[i, ..., 0], [0.5], colors='lime')
    axs[r_, 2].contour(PROB['test'][i, ..., 0] > THR, [0.5], colors='red'); axs[r_, 2].set_title('Reference (green) / prediction (red)')
    for x_ in axs[r_]: x_.axis('off')
plt.tight_layout(); plt.savefig(OUT / 'figure_test_predictions_v2.png', dpi=300); plt.show()
fr = lesions[(lesions.ggg_path >= 2) & lesions.ProxID.isin(SPLIT['train'])].sort_values('vol_mm3', ascending=False).iloc[0]
pt = patients[fr.ProxID]; k_ = int(np.argmax((pt['lab'] == fr.lid).reshape(len(pt['lab']), -1).sum(1)))
fig, axs = plt.subplots(1, 2, figsize=(9, 4.6))
for x_, ch, t in zip(axs, ('t2', 'adc'), ('T2-weighted', 'ADC map')):
    x_.imshow(pt[ch][k_, a:b, a:b].astype(np.float32), cmap='gray'); x_.contour(pt['lab'][k_, a:b, a:b] == fr.lid, [0.5], colors='yellow')
    x_.set_title(t); x_.axis('off')
plt.tight_layout(); plt.savefig(OUT / 'figure1_t2_adc_lesion.png', dpi=300, bbox_inches='tight'); plt.show()
RESULTS['figure1_case'] = {'ProxID': fr.ProxID, 'fid': int(fr.fid), 'zone': fr.zone, 'ggg': int(fr.ggg_path)}

# %% Lesion features from T2W and ADC (identical function for reference and predicted regions)
ZONES = ['PZ', 'TZ', 'AS', 'SV']
def fo(v, pre):
    hist = np.histogram(v, bins=32, range=(0, 1))[0] / v.size; hist = hist[hist > 0]
    return {f'{pre}_mean': v.mean(), f'{pre}_std': v.std(), f'{pre}_median': np.median(v), f'{pre}_p10': np.percentile(v, 10),
            f'{pre}_p90': np.percentile(v, 90), f'{pre}_iqr': stats.iqr(v), f'{pre}_skew': stats.skew(v),
            f'{pre}_kurt': stats.kurtosis(v), f'{pre}_entropy': -(hist * np.log2(hist)).sum()}
def glcm(img2d, reg2d, pre):
    rr, cc = np.where(reg2d)
    patch = (img2d[max(rr.min() - 2, 0):rr.max() + 3, max(cc.min() - 2, 0):cc.max() + 3].astype(np.float32) * 31).astype(np.uint8)
    g = graycomatrix(patch, [1], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=32, symmetric=True, normed=True)
    return {f'{pre}_glcm_{p}': float(graycoprops(g, p).mean()) for p in ('contrast', 'homogeneity', 'energy', 'correlation')}
def lesion_features(pt, region, zone, scale):
    if region.sum() < 5: return None
    t2v = pt['t2'][region].astype(np.float32); adv = pt['adc'][region].astype(np.float32) * ADC_MAX / 1000.0
    k = int(np.argmax(region.reshape(len(region), -1).sum(1)))
    f = {**fo(t2v, 't2'), **fo(np.clip(adv / 3.0, 0, 1), 'adc'),
         'adc_mean_e3': float(adv.mean()), 'adc_p10_e3': float(np.percentile(adv, 10)),
         **glcm(pt['t2'][k], region[k], 't2'), **glcm(pt['adc'][k], region[k], 'adc'),
         'volume_mm3': float(region.sum() * scale), 'n_slices': int(region.reshape(len(region), -1).any(1).sum())}
    f.update({f'zone_{z}': int(zone == z) for z in ZONES})
    return f
F = []
for r in lesions.itertuples():
    f = lesion_features(patients[r.ProxID], patients[r.ProxID]['lab'] == r.lid, r.zone, r.px_area_scale)
    if f: F.append({'lid': r.lid, 'ProxID': r.ProxID, 'clinsig': int(r.clinsig), 'ggg': r.ggg_path, **f})
F = pd.DataFrame(F); F.to_csv(OUT / 'lesion_features_v2.csv', index=False)
FEATS = [c for c in F.columns if c not in ('lid', 'ProxID', 'clinsig', 'ggg')]
print('Feature table:', F.shape, '| features:', len(FEATS))

# %% Classification with repeated grouped cross-validation
def ensemble(): return VotingClassifier([
    ('rf', RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=2, class_weight='balanced', random_state=SEED)),
    ('svm', SVC(kernel='rbf', C=1.0, probability=True, class_weight='balanced', random_state=SEED)),
    ('xgb', XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                          random_state=SEED, eval_metric='logloss'))], voting='soft')
def pipe(model, k=15): return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), SelectKBest(f_classif, k=k), model)
def boot_ci(y, s, n=2000):
    rng = np.random.RandomState(SEED); v = []
    for _ in range(n):
        i = rng.randint(0, len(y), len(y))
        if len(np.unique(y[i])) == len(np.unique(y)): v.append(roc_auc_score(y[i], s[i]) if s.ndim == 1 else roc_auc_score(y[i], s[i], multi_class='ovr'))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
def run_task(name, D, ycol, labels, repeats=5, models=None):
    models = models or {'ensemble': lambda: pipe(ensemble()), 'logistic_ADC_only': lambda: make_pipeline(
        SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=1000))}
    le = LabelEncoder().fit(D[ycol]); y = le.transform(D[ycol]); out = {}
    for mname, mk in models.items():
        X = D[['adc_mean_e3', 'adc_p10_e3']].values if mname.startswith('logistic_ADC') else D[FEATS].values
        rep_metrics, oof0 = [], None
        for rpt in range(repeats):
            prob = np.zeros((len(y), len(le.classes_)))
            for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED + rpt).split(X, y, D.ProxID):
                assert not set(D.ProxID.iloc[tr]) & set(D.ProxID.iloc[te])
                prob[te] = mk().fit(X[tr], y[tr]).predict_proba(X[te])
            pred = prob.argmax(1); s = prob[:, 1] if len(le.classes_) == 2 else prob
            m = {'auc': float(roc_auc_score(y, s) if s.ndim == 1 else roc_auc_score(y, s, multi_class='ovr')),
                 'accuracy': float(accuracy_score(y, pred)), 'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
                 'macro_f1': float(f1_score(y, pred, average='macro')), 'qw_kappa': float(cohen_kappa_score(y, pred, weights='quadratic'))}
            if len(le.classes_) == 2:
                m.update({'sensitivity': float(recall_score(y, pred, pos_label=1)), 'specificity': float(recall_score(y, pred, pos_label=0))})
            rep_metrics.append(m)
            if rpt == 0: oof0 = (prob, pred)
        R = pd.DataFrame(rep_metrics); prob, pred = oof0; s = prob[:, 1] if len(le.classes_) == 2 else prob
        out[mname] = {'mean': R.mean().round(4).to_dict(), 'sd': R.std().round(4).to_dict(), 'auc_ci95_repeat1': boot_ci(y, s),
                      'confusion_repeat1': confusion_matrix(y, pred).tolist()}
        if mname == 'ensemble':
            ConfusionMatrixDisplay(confusion_matrix(y, pred), display_labels=labels).plot(cmap='Blues')
            plt.title(f'{name}: grouped 5-fold CV'); plt.savefig(OUT / f'figure_confusion_{name}.png', dpi=300); plt.show()
            if len(le.classes_) == 2:
                fpr, tpr, _ = roc_curve(y, s); plt.figure(figsize=(4.5, 4.5)); plt.plot(fpr, tpr, label=f'AUC = {roc_auc_score(y, s):.2f}')
                plt.plot([0, 1], [0, 1], 'k--'); plt.xlabel('1 - specificity'); plt.ylabel('Sensitivity'); plt.legend(); plt.title(name)
                plt.savefig(OUT / f'figure_roc_{name}.png', dpi=300, bbox_inches='tight'); plt.show()
    out['n'] = int(len(y)); out['patients'] = int(D.ProxID.nunique())
    out['class_counts'] = {str(c): int((D[ycol] == c).sum()) for c in le.classes_}
    out['majority_accuracy'] = float(pd.Series(y).value_counts(normalize=True).max())
    print(name, json.dumps({k: v for k, v in out.items()}, indent=1, default=str)[:1500]); return out
G = F[F.ggg.notna()].copy(); G['ggg_bin'] = (G.ggg >= 2).astype(int); G['ggg3'] = G.ggg.clip(upper=3).astype(int)
RESULTS['task_A_GGG1_vs_GGG2plus'] = run_task('GGG1_vs_GGG2plus', G, 'ggg_bin', ['GGG 1', 'GGG >=2'])
RESULTS['task_B_GGG_1_2_3plus'] = run_task('GGG_1_2_3plus', G, 'ggg3', ['GGG 1', 'GGG 2', 'GGG >=3'])
RESULTS['task_C_clinsig'] = run_task('clinically_significant', F, 'clinsig', ['Not significant', 'Significant'])

# %% Integrated pipeline on held-out test patients: segmentation output -> features -> GGG 1 vs >=2 classifier
trn = G[~G.ProxID.isin(SPLIT['test'])]; tst = G[G.ProxID.isin(SPLIT['test'])]
clf = pipe(ensemble()).fit(trn[FEATS].values, trn.ggg_bin.values)
offs = np.cumsum([0] + [patients[p]['t2'].shape[0] for p in SPLIT['test']]); rows_ = []
for r in tst.itertuples():
    j = SPLIT['test'].index(r.ProxID); pt = patients[r.ProxID]
    pr = np.zeros(pt['lab'].shape, bool); pr[:, a:b, a:b] = PROB['test'][offs[j]:offs[j + 1], ..., 0] > THR
    comp, n = ndimage.label(pr); hit = [c for c in range(1, n + 1) if ((comp == c) & (pt['lab'] == r.lid)).any()]
    row = {'ProxID': r.ProxID, 'lid': r.lid, 'ggg_bin': r.ggg_bin, 'detected': bool(hit),
           'p_reference': float(clf.predict_proba(tst.loc[[r.Index], FEATS].values)[0, 1])}
    if hit:
        lz = lesions.set_index('lid').loc[r.lid]
        f = lesion_features(pt, np.isin(comp, hit), lz.zone, lz.px_area_scale)
        if f: row['p_segmented'] = float(clf.predict_proba(pd.DataFrame([f])[FEATS].values)[0, 1])
    rows_.append(row)
I = pd.DataFrame(rows_); I.to_csv(OUT / 'integrated_test_v2.csv', index=False)
def safe_auc(y, s): return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else np.nan
det = I[I.get('p_segmented', pd.Series(index=I.index, dtype=float)).notna()] if len(I) else I
RESULTS['integrated_test'] = {'lesions': int(len(I)), 'ggg2plus': int(I.ggg_bin.sum()), 'detected': int(I.detected.sum()),
    'auc_reference_regions': safe_auc(I.ggg_bin, I.p_reference),
    'accuracy_reference_regions': float(((I.p_reference > 0.5) == I.ggg_bin).mean()),
    'auc_segmented_regions_detected': safe_auc(det.ggg_bin, det.p_segmented) if len(det) else np.nan,
    'accuracy_segmented_regions_detected': float(((det.p_segmented > 0.5) == det.ggg_bin).mean()) if len(det) else np.nan}

# %% Save
json.dump(RESULTS, open(OUT / 'results_v2.json', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
print(json.dumps({k: RESULTS[k] for k in ('labels', 'loaded', 'selected_epoch', 'epochs_run', 'segmentation', 'integrated_test')}, indent=1, default=str))
print('All outputs written to', OUT)
