# %% [markdown]
# # Revised pipeline: Attention U-Net lesion segmentation + ensemble GGG classification (PROSTATEx)
#
# Prepared for the revision requested by BMC Artificial Intelligence. It corrects these problems in Fulltest.ipynb:
#
# 1. **Ground-truth masks were transposed.** `mask[x, y, z]` put the column coordinate on the row axis.
#    Lesion centres are now computed from the scanner position (`pos`) and the DICOM geometry, then checked against `ijk`.
# 2. **The split was by slice.** Patients are now split into training / validation / test sets (70/10/20), so no patient appears in two sets.
# 3. **The validation set was the test set.** A separate validation set is now used for model selection; the test set is used once.
# 4. **Dice was computed differently in training and testing** (soft vs thresholded, with lesion-free slices scoring 1).
#    One numpy function, `seg_metrics`, now computes the same metrics for training, validation and test.
# 5. **The image volume was duplicated for every finding.** It is now loaded once per patient, with all lesions in one mask.
# 6. **The "GGG 1/2" labels were PROSTATEx ClinSig flags.** Classification now uses only the PROSTATEx-2 lesions,
#    which have histopathological Gleason Grade Groups, and no duplicated rows.
# 7. **Every number and figure needed for the response to the editor** is written to `revision_outputs/`.
#
# Use a GPU runtime (Runtime > Change runtime type > GPU). Run all cells in order.

# %%
from google.colab import drive
drive.mount('/content/drive')

# %%
!pip -q install pydicom==3.0.1 xgboost imbalanced-learn scikit-image

# %%
import os, sys, json, platform, random, importlib
from pathlib import Path
import numpy as np, pandas as pd
import pydicom, cv2
import matplotlib.pyplot as plt
from scipy import ndimage, stats
from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (classification_report, confusion_matrix, ConfusionMatrixDisplay,
                             accuracy_score, balanced_accuracy_score, f1_score)
from xgboost import XGBClassifier
from skimage.feature import graycomatrix, graycoprops
import tensorflow as tf
from tensorflow.keras import layers, Model, backend as K

# ---------------- configuration ----------------
BASE = Path('/content/drive/MyDrive/Prostate Cancer')
DCM_DIR = BASE / 'dcmimages'
PX_FIND = BASE / 'PKG - PROSTATEx/ProstateX-TrainingLesionInformationv2/ProstateX-Findings-Train.csv'
PX_IMG = BASE / 'PKG - PROSTATEx/ProstateX-TrainingLesionInformationv2/ProstateX-Images-Train.csv'
PX2_FIND = BASE / 'PKG - PROSTATEx/PROSTATEx2-DataInfo-Train/ProstateX-2-Findings-Train.csv'
OUT = BASE / 'revision_outputs'; OUT.mkdir(exist_ok=True)
SEED = 42; IMG = 256; LESION_DIAM_MM = 10.0; EPOCHS = 50; BATCH = 16; THR = 0.5
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
RESULTS = {}

# %% Software environment (Comment 4)
vers = {'python': platform.python_version()}
for p in ['numpy', 'pandas', 'scipy', 'sklearn', 'xgboost', 'imblearn', 'tensorflow', 'keras',
          'pydicom', 'cv2', 'skimage', 'matplotlib']:
    try: vers[p] = importlib.import_module(p).__version__
    except Exception: vers[p] = 'n/a'
vers['gpu'] = str(tf.config.list_physical_devices('GPU'))
print(json.dumps(vers, indent=1)); RESULTS['versions'] = vers

# %% Metadata: lesion list for segmentation (all PROSTATEx findings) and GGG cohort (PROSTATEx-2)
px_f = pd.read_csv(PX_FIND); px_i = pd.read_csv(PX_IMG); px2_f = pd.read_csv(PX2_FIND)
t2 = px_i[px_i['DCMSerDescr'].str.contains('t2_tse_tra', case=False, na=False)]
t2 = t2.drop_duplicates(['ProxID', 'fid']).copy()
def P(s): return np.array([float(v) for v in str(s).split()])
for c in ('DCMSerUID', 'DCMSerNum', 'ijk'):
    if c not in t2.columns: t2[c] = np.nan
seg_lesions = px_f.merge(t2[['ProxID', 'fid', 'ijk', 'DCMSerUID', 'DCMSerNum']], on=['ProxID', 'fid'], how='left')
seg_lesions['source'] = 'PROSTATEx'
# PROSTATEx-2 lesions (true GGG). Add any PROSTATEx-2 lesion that is not within 3 mm of a PROSTATEx finding.
extra = []
for _, r in px2_f.iterrows():
    same = seg_lesions[seg_lesions.ProxID == r.ProxID]
    d = [np.linalg.norm(P(r.pos) - P(q)) for q in same.pos] if len(same) else [np.inf]
    if min(d) > 3.0:
        extra.append({'ProxID': r.ProxID, 'fid': r.fid, 'pos': r.pos, 'zone': r.zone, 'source': 'PROSTATEx-2'})
seg_lesions = pd.concat([seg_lesions, pd.DataFrame(extra)], ignore_index=True)
ggg_cohort = px2_f.drop_duplicates(['ProxID', 'pos']).reset_index(drop=True)
print('PROSTATEx findings:', len(px_f), '| PROSTATEx-2 lesions with GGG:', len(ggg_cohort),
      '| extra PROSTATEx-2 lesions added to masks:', len(extra))
print('GGG distribution (PROSTATEx-2):', ggg_cohort.ggg.value_counts().sort_index().to_dict())
RESULTS['cohort'] = {'prostatex_findings': int(len(px_f)), 'prostatex2_lesions': int(len(ggg_cohort)),
                     'ggg_distribution': {int(k): int(v) for k, v in ggg_cohort.ggg.value_counts().sort_index().items()}}

# %% DICOM loading with geometry
DCM_INDEX = {}
for e in os.scandir(DCM_DIR):                       # list the (large) folder once
    n = e.name
    if n.endswith('.dcm') and 't2tsetra' in n.lower().replace('_', '').replace('-', ''):
        DCM_INDEX.setdefault(n.split('_')[0], []).append(Path(e.path))
print('T2 axial DICOM files indexed for', len(DCM_INDEX), 'patients')

def load_t2_series(pid, ser_uid=None, ser_num=None):
    files = DCM_INDEX.get(pid, [])
    groups = {}
    for f in files:
        try:
            h = pydicom.dcmread(f, stop_before_pixels=True)
            groups.setdefault(str(h.SeriesInstanceUID), []).append((f, h))
        except Exception:
            pass
    if not groups:
        return None
    key = None
    if ser_uid is not None and str(ser_uid) in groups: key = str(ser_uid)
    if key is None and ser_num is not None:
        for k, v in groups.items():
            if str(v[0][1].SeriesNumber) == str(int(float(ser_num))): key = k
    if key is None: key = max(groups, key=lambda k: len(groups[k]))
    hs = groups[key]
    iop = np.array(hs[0][1].ImageOrientationPatient, float)
    rdir, cdir = iop[:3], iop[3:]; nrm = np.cross(rdir, cdir)
    hs.sort(key=lambda t: float(np.dot(np.array(t[1].ImagePositionPatient, float), nrm)))
    dcms = [pydicom.dcmread(f) for f, _ in hs]
    vol = np.stack([d.pixel_array.astype(np.float32) for d in dcms], 0)        # (slices, rows, cols)
    ipp = np.array([d.ImagePositionPatient for d in dcms], float)
    ps = np.array(dcms[0].PixelSpacing, float)                                  # (row spacing, col spacing)
    return dict(vol=vol, ipp=ipp, rdir=rdir, cdir=cdir, nrm=nrm, ps=ps, zpos=ipp @ nrm)

def world_to_voxel(g, p):
    k = int(np.argmin(np.abs(g['zpos'] - p @ g['nrm'])))
    d = p - g['ipp'][k]
    return float(d @ g['cdir'] / g['ps'][0]), float(d @ g['rdir'] / g['ps'][1]), k   # row, col, slice

def sphere(g, p, diam=LESION_DIAM_MM):
    S, R, C = g['vol'].shape
    row, col, _ = world_to_voxel(g, p)
    rr = (np.arange(R)[:, None] - row) * g['ps'][0]
    cc = (np.arange(C)[None, :] - col) * g['ps'][1]
    dz = g['zpos'] - p @ g['nrm']
    return ((rr ** 2 + cc ** 2)[None] + (dz ** 2)[:, None, None]) <= (diam / 2) ** 2  # (S, R, C) bool

def normalise(v):
    p1, p99 = np.percentile(v, [1, 99]); return np.clip((v - p1) / (p99 - p1 + 1e-6), 0, 1)

def resize_stack(v, interp):
    return np.stack([cv2.resize(s, (IMG, IMG), interpolation=interp) for s in v], 0)

# %% Build one record per patient (image volume once, all lesions in one mask)
patients, lesion_rows, ijk_check = {}, [], []
for pid, grp in seg_lesions.groupby('ProxID'):
    uid = grp.DCMSerUID.dropna(); num = grp.DCMSerNum.dropna()
    g = load_t2_series(pid, uid.iloc[0] if len(uid) else None, num.iloc[0] if len(num) else None)
    if g is None:
        print('no T2 axial series:', pid); continue
    lab = np.zeros(g['vol'].shape, np.int16)
    lesions_here = list(grp.itertuples())
    for q in ggg_cohort[ggg_cohort.ProxID == pid].itertuples():  # make sure GGG lesions get their own label id
        lesions_here.append(q)
    for q in lesions_here:
        p = P(q.pos)
        if any(np.linalg.norm(p - P(x['pos'])) < 0.5 for x in lesion_rows if x['ProxID'] == pid):
            continue  # same lesion already present
        lid = len(lesion_rows) + 1
        lab[sphere(g, p) & (lab == 0)] = lid
        row, col, k = world_to_voxel(g, p)
        if isinstance(getattr(q, 'ijk', None), str):
            i, j, kk = [float(v) for v in q.ijk.split()]
            ijk_check.append({'ProxID': pid, 'col_from_pos': col, 'col_ijk': i, 'row_from_pos': row, 'row_ijk': j,
                              'slice_from_pos': k, 'slice_ijk': kk})
        gg = ggg_cohort[(ggg_cohort.ProxID == pid)]
        gg = gg[[np.linalg.norm(P(s) - p) < 3.0 for s in gg.pos]]
        lesion_rows.append({'lid': lid, 'ProxID': pid, 'pos': q.pos, 'zone': q.zone,
                            'ggg': int(gg.ggg.iloc[0]) if len(gg) else np.nan, 'slice': k})
    patients[pid] = dict(img=resize_stack(normalise(g['vol']), cv2.INTER_LINEAR).astype(np.float16),
                         lab=resize_stack(lab, cv2.INTER_NEAREST))
lesions = pd.DataFrame(lesion_rows)
chk = pd.DataFrame(ijk_check)
if len(chk):
    chk['d_col'] = chk.col_from_pos - chk.col_ijk; chk['d_row'] = chk.row_from_pos - chk.row_ijk
    chk['d_slice'] = chk.slice_from_pos - chk.slice_ijk
    print('pos-derived vs ijk (median abs diff, pixels):', chk[['d_col', 'd_row', 'd_slice']].abs().median().round(2).to_dict())
    chk.to_csv(OUT / 'coordinate_check.csv', index=False)
print(f'Loaded {len(patients)} patients, {len(lesions)} lesions, '
      f'{sum(v["img"].shape[0] for v in patients.values())} slices; GGG-labelled lesions: {lesions.ggg.notna().sum()}')

# %% Patient-level split: 70 % train / 10 % validation / 20 % test
pids = np.array(sorted(patients))
strat = np.array([int(lesions[(lesions.ProxID == p)].ggg.fillna(0).max() >= 2) * 2 +
                  int(lesions[(lesions.ProxID == p)].ggg.notna().any()) for p in pids])
try:
    p_trv, p_te = train_test_split(pids, test_size=0.20, random_state=SEED, stratify=strat)
    s2 = strat[np.isin(pids, p_trv)]
    p_tr, p_va = train_test_split(p_trv, test_size=0.125, random_state=SEED, stratify=s2)
except ValueError:
    p_trv, p_te = train_test_split(pids, test_size=0.20, random_state=SEED)
    p_tr, p_va = train_test_split(p_trv, test_size=0.125, random_state=SEED)
SPLIT = {'train': list(p_tr), 'val': list(p_va), 'test': list(p_te)}
assert not (set(p_tr) & set(p_va) or set(p_tr) & set(p_te) or set(p_va) & set(p_te))
json.dump(SPLIT, open(OUT / 'patient_split.json', 'w'), indent=1)

def stack(pl):
    X = np.concatenate([patients[p]['img'] for p in pl])[..., None].astype(np.float32)
    L = np.concatenate([patients[p]['lab'] for p in pl])
    return X, (L > 0).astype(np.uint8)[..., None], L
DATA = {k: stack(v) for k, v in SPLIT.items()}
rows = []
for k, (X, Y, L) in DATA.items():
    pos = Y.reshape(len(Y), -1).any(1)
    les = lesions[lesions.ProxID.isin(SPLIT[k])]
    rows.append({'set': k, 'patients': len(SPLIT[k]), 'lesions': len(les), 'slices': len(Y),
                 'lesion_slices': int(pos.sum()), 'lesion_free_slices': int((~pos).sum()),
                 'lesion_pixel_fraction_%': round(100 * Y.mean(), 4),
                 **{f'GGG{g}': int((les.ggg == g).sum()) for g in range(1, 6)}})
split_table = pd.DataFrame(rows); print(split_table.to_string(index=False))
split_table.to_csv(OUT / 'table_split_composition.csv', index=False)
RESULTS['split_table'] = split_table.to_dict('records')

# %% One metric definition for training, validation and test (Comment 1)
def seg_metrics(y_true, y_prob, thr=THR):
    """Binary masks after thresholding. No smoothing term, so lesion-free slices cannot score 1."""
    yt = y_true.reshape(len(y_true), -1).astype(bool)
    yp = (y_prob.reshape(len(y_prob), -1) > thr)
    inter = (yt & yp).sum(1); st = yt.sum(1); sp = yp.sum(1)
    les = st > 0
    dice_les = 2 * inter[les] / (st[les] + sp[les])
    iou_les = inter[les] / (st[les] + sp[les] - inter[les])
    I, T, Pp = inter.sum(), st.sum(), sp.sum()
    return {'dice_lesion_slices': float(dice_les.mean()) if les.any() else np.nan,
            'iou_lesion_slices': float(iou_les.mean()) if les.any() else np.nan,
            'dice_pooled': float(2 * I / (T + Pp)) if (T + Pp) else np.nan,
            'iou_pooled': float(I / (T + Pp - I)) if (T + Pp - I) else np.nan,
            'lesion_slice_detection_rate': float((inter[les] > 0).mean()) if les.any() else np.nan,
            'false_positive_rate_lesion_free_slices': float((sp[~les] > 0).mean()) if (~les).any() else np.nan,
            'pixel_accuracy': float((yt == yp).mean()),
            'all_background_pixel_accuracy': float(1 - yt.mean()),
            'n_slices': int(len(yt)), 'n_lesion_slices': int(les.sum())}

def lesion_detection(L, y_prob, thr=THR):
    pred = (y_prob[..., 0] > thr)
    ids = [i for i in np.unique(L) if i > 0]
    hit = [bool((pred & (L == i)).any()) for i in ids]
    return {'lesions': len(ids), 'lesions_detected': int(sum(hit)),
            'lesion_sensitivity': float(np.mean(hit)) if ids else np.nan}

# %% Attention U-Net (architecture unchanged from the manuscript: 64-128-256-512 filters, 3 attention gates)
def attention_block(x, g, inter):
    tx = layers.BatchNormalization()(layers.Conv2D(inter, 1, padding='same')(x))
    pg = layers.BatchNormalization()(layers.Conv2D(inter, 1, padding='same')(g))
    f = layers.Activation('relu')(layers.Add()([tx, pg]))
    a = layers.Activation('sigmoid')(layers.BatchNormalization()(layers.Conv2D(1, 1, padding='same')(f)))
    return layers.Multiply()([x, a])

def build_attention_unet(shape=(IMG, IMG, 1)):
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
    y = K.cast(y, 'float32'); inter = K.sum(y * p); return 1 - (2 * inter + eps) / (K.sum(y) + K.sum(p) + eps)
def bce_dice(y, p): return tf.keras.losses.binary_crossentropy(y, p) + soft_dice_loss(y, p)

# training slices: every lesion slice of the training patients + an equal number of lesion-free slices
Xtr_all, Ytr_all, _ = DATA['train']
posi = np.where(Ytr_all.reshape(len(Ytr_all), -1).any(1))[0]
negi = np.random.RandomState(SEED).choice(np.setdiff1d(np.arange(len(Ytr_all)), posi), len(posi), replace=False)
tri = np.concatenate([posi, negi]); Xtr, Ytr = Xtr_all[tri], Ytr_all[tri]
mon = np.random.RandomState(SEED).choice(len(Xtr_all), min(600, len(Xtr_all)), replace=False)  # fixed monitoring subset
Xva, Yva, Lva = DATA['val']

class SameMetricLogger(tf.keras.callbacks.Callback):
    """Computes seg_metrics on a fixed training subset and on the full validation set every epoch."""
    def on_epoch_end(self, epoch, logs=None):
        tr = seg_metrics(Ytr_all[mon], self.model.predict(Xtr_all[mon], batch_size=32, verbose=0))
        va = seg_metrics(Yva, self.model.predict(Xva, batch_size=32, verbose=0))
        for k in ('dice_lesion_slices', 'dice_pooled', 'lesion_slice_detection_rate'):
            logs[f'train_{k}'] = tr[k]; logs[f'val_{k}'] = va[k]
        print(f" | train Dice(lesion slices)={tr['dice_lesion_slices']:.3f} val Dice(lesion slices)={va['dice_lesion_slices']:.3f}")

model = build_attention_unet()
model.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss=bce_dice)
ckpt = OUT / 'best_seg_model_revised.keras'
cbs = [SameMetricLogger(),
       tf.keras.callbacks.ModelCheckpoint(ckpt, monitor='val_dice_lesion_slices', mode='max', save_best_only=True),
       tf.keras.callbacks.EarlyStopping(monitor='val_dice_lesion_slices', mode='max', patience=10),
       tf.keras.callbacks.CSVLogger(OUT / 'training_history.csv')]
hist = model.fit(Xtr, Ytr, validation_data=(Xva, Yva), epochs=EPOCHS, batch_size=BATCH, shuffle=True, callbacks=cbs)

# %% Complete learning curve with the selected epoch marked (Comment 1)
h = pd.read_csv(OUT / 'training_history.csv'); h['epoch'] += 1
best = int(h.loc[h.val_dice_lesion_slices.idxmax(), 'epoch'])
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].plot(h.epoch, h.loss, 'o-', label='Training loss'); ax[0].plot(h.epoch, h.val_loss, 's-', label='Validation loss')
ax[1].plot(h.epoch, h.train_dice_lesion_slices, 'o-', label='Training Dice (lesion slices)')
ax[1].plot(h.epoch, h.val_dice_lesion_slices, 's-', label='Validation Dice (lesion slices)')
for a, yl in zip(ax, ['BCE + Dice loss', 'Dice coefficient']):
    a.axvline(best, ls='--', c='grey', label=f'Selected epoch ({best})'); a.set_xlabel('Epoch'); a.set_ylabel(yl); a.legend()
plt.tight_layout(); plt.savefig(OUT / 'figure14_learning_curve.png', dpi=300); plt.show()
RESULTS['selected_epoch'] = best; RESULTS['epochs_run'] = int(h.epoch.max())

# %% Validation and test evaluation with the selected model (identical definitions)
best_model = tf.keras.models.load_model(ckpt, compile=False)
seg = {}
for k in ('val', 'test'):
    X, Y, L = DATA[k]; prob = best_model.predict(X, batch_size=32, verbose=0)
    seg[k] = {**seg_metrics(Y, prob), **lesion_detection(L, prob)}
    if k == 'test': PROB_TEST = prob
seg_df = pd.DataFrame(seg).T; print(seg_df.round(4).to_string()); seg_df.to_csv(OUT / 'table_segmentation_metrics.csv')
RESULTS['segmentation'] = seg

# %% Figure 16 replacement: test slices that contain a lesion, with the reference and predicted masks
Xte, Yte, Lte = DATA['test']
cand = np.where(Yte.reshape(len(Yte), -1).any(1))[0][:3]
fig, ax = plt.subplots(len(cand), 3, figsize=(10, 3.4 * len(cand)), squeeze=False)
for r, i in enumerate(cand):
    ax[r, 0].imshow(Xte[i, ..., 0], cmap='gray'); ax[r, 0].set_title('T2W input')
    ax[r, 1].imshow(Xte[i, ..., 0], cmap='gray'); ax[r, 1].contour(Yte[i, ..., 0], [0.5], colors='lime'); ax[r, 1].set_title('Reference lesion')
    ax[r, 2].imshow(Xte[i, ..., 0], cmap='gray'); ax[r, 2].contour(PROB_TEST[i, ..., 0] > THR, [0.5], colors='red'); ax[r, 2].set_title('Prediction')
    for a in ax[r]: a.axis('off')
plt.tight_layout(); plt.savefig(OUT / 'figure16_test_predictions.png', dpi=300); plt.show()

# %% Figure 1: T2W slice with a correctly placed reference lesion (training patient, GGG >= 2)
fr = lesions[(lesions.ggg >= 2) & lesions.ProxID.isin(SPLIT['train'])].iloc[0]
img, lab = patients[fr.ProxID]['img'], patients[fr.ProxID]['lab']
k = int(np.argmax((lab == fr.lid).reshape(len(lab), -1).sum(1)))
plt.figure(figsize=(5, 5)); plt.imshow(img[k].astype(np.float32), cmap='gray')
plt.contour(lab[k] == fr.lid, [0.5], colors='yellow', linewidths=1.5); plt.axis('off')
plt.savefig(OUT / 'figure1_t2w_reference_lesion.png', dpi=300, bbox_inches='tight'); plt.show()
RESULTS['figure1_case'] = {'ProxID': fr.ProxID, 'zone': fr.zone, 'ggg': int(fr.ggg)}

# %% Lesion-level features for GGG classification
ZONES = ['PZ', 'TZ', 'AS', 'SV']
def region_features(img, region):
    v = img[region].astype(np.float32)
    if v.size < 5: return None
    hist = np.histogram(v, bins=32, range=(0, 1))[0] / v.size; hist = hist[hist > 0]
    f = {'mean': v.mean(), 'std': v.std(), 'median': np.median(v), 'p10': np.percentile(v, 10),
         'p90': np.percentile(v, 90), 'iqr': stats.iqr(v), 'skew': stats.skew(v), 'kurtosis': stats.kurtosis(v),
         'entropy': -(hist * np.log2(hist)).sum(), 'energy': (v ** 2).sum() / v.size, 'volume_voxels': int(region.sum())}
    k = int(np.argmax(region.reshape(len(region), -1).sum(1)))
    rr, cc = np.where(region[k]); r0, r1, c0, c1 = rr.min(), rr.max() + 1, cc.min(), cc.max() + 1
    patch = (img[k, max(r0 - 2, 0):r1 + 2, max(c0 - 2, 0):c1 + 2].astype(np.float32) * 31).astype(np.uint8)
    gl = graycomatrix(patch, [1], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=32, symmetric=True, normed=True)
    for prop in ('contrast', 'homogeneity', 'energy', 'correlation', 'dissimilarity'):
        f[f'glcm_{prop}'] = float(graycoprops(gl, prop).mean())
    return f

feat_rows = []
for r in lesions[lesions.ggg.notna()].itertuples():
    f = region_features(patients[r.ProxID]['img'], patients[r.ProxID]['lab'] == r.lid)
    if f is None: continue
    feat_rows.append({'lid': r.lid, 'ProxID': r.ProxID, 'ggg': int(r.ggg), **{f'zone_{z}': int(r.zone == z) for z in ZONES}, **f})
F = pd.DataFrame(feat_rows); F.to_csv(OUT / 'lesion_features_ggg.csv', index=False)
FEATS = [c for c in F.columns if c not in ('lid', 'ProxID', 'ggg')]
F['ggg3'] = F.ggg.clip(upper=3)   # GGG 1, 2, >=3

def make_ensemble():
    return VotingClassifier([
        ('rf', RandomForestClassifier(n_estimators=150, max_depth=7, class_weight='balanced', random_state=SEED)),
        ('svm', SVC(kernel='rbf', C=1.0, probability=True, class_weight='balanced', random_state=SEED)),
        ('xgb', XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.1, random_state=SEED, eval_metric='mlogloss'))],
        voting='soft')

# %% Primary classification result: 5-fold cross-validation grouped by patient
def grouped_cv(target, labels):
    le = LabelEncoder().fit(F[target]); y = le.transform(F[target]); X = F[FEATS].values
    oof = np.zeros(len(y), int); fold_acc = []
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, F.ProxID):
        assert not set(F.ProxID.iloc[tr]) & set(F.ProxID.iloc[te])
        m = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), make_ensemble()).fit(X[tr], y[tr])
        oof[te] = m.predict(X[te]); fold_acc.append(accuracy_score(y[te], oof[te]))
    yt, yp = le.inverse_transform(y), le.inverse_transform(oof)
    rep = classification_report(yt, yp, target_names=labels, zero_division=0, output_dict=True)
    print(classification_report(yt, yp, target_names=labels, zero_division=0))
    cm = confusion_matrix(yt, yp)
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(cmap='Blues'); plt.title(f'Grouped 5-fold CV ({target})')
    plt.savefig(OUT / f'figure_confusion_{target}.png', dpi=300); plt.show()
    return {'n_lesions': int(len(y)), 'n_patients': int(F.ProxID.nunique()),
            'accuracy': float(accuracy_score(yt, yp)), 'balanced_accuracy': float(balanced_accuracy_score(yt, yp)),
            'macro_f1': float(f1_score(yt, yp, average='macro')), 'fold_accuracy_mean': float(np.mean(fold_acc)),
            'fold_accuracy_sd': float(np.std(fold_acc)), 'majority_class_accuracy': float(pd.Series(yt).value_counts(normalize=True).max()),
            'class_counts': {str(k): int(v) for k, v in pd.Series(yt).value_counts().sort_index().items()},
            'report': rep, 'confusion_matrix': cm.tolist()}
RESULTS['classification_cv_3class'] = grouped_cv('ggg3', ['GGG 1', 'GGG 2', 'GGG >=3'])
RESULTS['classification_cv_5class'] = grouped_cv('ggg', [f'GGG {g}' for g in sorted(F.ggg.unique())])

# %% Integrated pipeline on the held-out test patients (segmentation output -> features -> classifier)
trn = F[~F.ProxID.isin(SPLIT['test'])]; tst = F[F.ProxID.isin(SPLIT['test'])]
le = LabelEncoder().fit(F.ggg3)
clf = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), make_ensemble()).fit(trn[FEATS].values, le.transform(trn.ggg3))
offs = np.cumsum([0] + [patients[p]['img'].shape[0] for p in SPLIT['test']])
integ = []
for r in tst.itertuples():
    j = SPLIT['test'].index(r.ProxID); pr = PROB_TEST[offs[j]:offs[j + 1], ..., 0] > THR
    lab = patients[r.ProxID]['lab']; comp, n = ndimage.label(pr)
    hit = [c for c in range(1, n + 1) if ((comp == c) & (lab == r.lid)).any()]
    ref_pred = le.inverse_transform(clf.predict(tst.loc[[r.Index], FEATS].values))[0]
    row = {'ProxID': r.ProxID, 'ggg3': r.ggg3, 'detected': bool(hit), 'pred_reference_region': ref_pred}
    if hit:
        f = region_features(patients[r.ProxID]['img'], np.isin(comp, hit))
        if f is not None:
            x = pd.DataFrame([{**{f'zone_{z}': getattr(r, f'zone_{z}') for z in ZONES}, **f}])[FEATS].values
            row['pred_segmented_region'] = le.inverse_transform(clf.predict(x))[0]
    integ.append(row)
I = pd.DataFrame(integ); I.to_csv(OUT / 'integrated_test_predictions.csv', index=False)
det = I[I.pred_segmented_region.notna()] if 'pred_segmented_region' in I else I.iloc[0:0]
RESULTS['integrated_test'] = {
    'test_lesions_with_ggg': int(len(I)), 'class_counts': {str(k): int(v) for k, v in I.ggg3.value_counts().sort_index().items()},
    'detected_by_segmentation': int(I.detected.sum()),
    'accuracy_reference_region': float(accuracy_score(I.ggg3, I.pred_reference_region)) if len(I) else np.nan,
    'accuracy_segmented_region_detected_only': float(accuracy_score(det.ggg3, det.pred_segmented_region)) if len(det) else np.nan}

# %% Save everything for the revision
json.dump(RESULTS, open(OUT / 'revision_results.json', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
print(json.dumps({k: v for k, v in RESULTS.items() if k not in ('classification_cv_3class', 'classification_cv_5class')},
                 indent=1, default=str))
print('All outputs written to', OUT)
