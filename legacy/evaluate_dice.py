"""
evaluate_dice.py - Re-evaluation of the Attention U-Net segmentation metrics
requested by the BMC Artificial Intelligence editor (Comment 1).

Run in the same environment (Colab/Jupyter) used to train the model:
    python evaluate_dice.py --model best_seg_model.h5 --x X_test.npy --y Y_test.npy \
        [--xval X_val.npy --yval Y_val.npy] [--history history.csv]

It reports, with ONE identical Dice definition for validation and test data:
  1. The Dice/IoU as originally reported (mean of per-slice smoothed scores),
  2. the proportion of slices with an empty ground-truth mask,
  3. Dice/IoU on lesion-containing slices only,
  4. global (pooled) Dice/IoU over all pixels of the set,
  5. lesion-slice detection rate (slices where prediction overlaps lesion),
  6. pixel accuracy and the background-only baseline accuracy,
  7. (optional) the complete learning curve with the selected epoch marked.
"""
import argparse
import numpy as np

SMOOTH = 1.0  # set to the same smoothing constant used in the training-time dice_coef


def per_slice_scores(y_true, y_pred, smooth=SMOOTH):
    yt = y_true.reshape(y_true.shape[0], -1).astype(np.float64)
    yp = y_pred.reshape(y_pred.shape[0], -1).astype(np.float64)
    inter = (yt * yp).sum(1)
    s_t, s_p = yt.sum(1), yp.sum(1)
    dice = (2 * inter + smooth) / (s_t + s_p + smooth)
    iou = (inter + smooth) / (s_t + s_p - inter + smooth)
    return dice, iou, s_t, inter


def pooled_scores(y_true, y_pred):
    yt, yp = y_true.astype(bool), y_pred.astype(bool)
    inter = np.logical_and(yt, yp).sum()
    union = np.logical_or(yt, yp).sum()
    tot = yt.sum() + yp.sum()
    return (2 * inter / tot if tot else float("nan"),
            inter / union if union else float("nan"))


def report(name, y_true, prob, thr=0.5):
    y_true = (y_true > 0.5).astype(np.uint8)
    y_pred = (prob > thr).astype(np.uint8)
    d, j, s_t, inter = per_slice_scores(y_true, y_pred)
    lesion = s_t > 0
    gd, gj = pooled_scores(y_true, y_pred)
    acc = (y_true == y_pred).mean()
    print(f"\n===== {name}: {len(y_true)} slices =====")
    print(f"Slices with lesion in ground truth : {lesion.sum()} ({lesion.mean()*100:.1f}%)")
    print(f"Slices with empty ground truth     : {(~lesion).sum()} ({(~lesion).mean()*100:.1f}%)")
    print(f"[A] Mean per-slice Dice (as originally reported): {d.mean():.3f} | IoU: {j.mean():.3f}")
    if lesion.any():
        print(f"[B] Dice on lesion-containing slices: {d[lesion].mean():.3f} +/- {d[lesion].std():.3f}"
              f" | IoU: {j[lesion].mean():.3f} +/- {j[lesion].std():.3f}")
        print(f"[C] Lesion-slice detection rate (any overlap): {(inter[lesion] > 0).mean()*100:.1f}%")
    print(f"[D] Pooled (global) Dice over all pixels: {gd:.3f} | pooled IoU: {gj:.3f}")
    print(f"[E] Pixel accuracy: {acc*100:.2f}% | all-background baseline: {(1-y_true.mean())*100:.2f}%")
    print(f"    Slices with empty prediction: {(y_pred.reshape(len(y_pred), -1).sum(1) == 0).mean()*100:.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--x", required=True); ap.add_argument("--y", required=True)
    ap.add_argument("--xval"); ap.add_argument("--yval")
    ap.add_argument("--history", help="CSV from keras CSVLogger or pd.DataFrame(history.history)")
    ap.add_argument("--monitor", default="val_loss", help="metric used by ModelCheckpoint")
    a = ap.parse_args()

    import tensorflow as tf
    import tensorflow.keras.backend as K

    def dice_coef(y_true, y_pred, smooth=SMOOTH):
        yt, yp = K.flatten(y_true), K.flatten(y_pred)
        inter = K.sum(yt * yp)
        return (2. * inter + smooth) / (K.sum(yt) + K.sum(yp) + smooth)

    def iou_coef(y_true, y_pred, smooth=SMOOTH):
        yt, yp = K.flatten(y_true), K.flatten(y_pred)
        inter = K.sum(yt * yp)
        return (inter + smooth) / (K.sum(yt) + K.sum(yp) - inter + smooth)

    model = tf.keras.models.load_model(a.model, custom_objects={"dice_coef": dice_coef, "iou_coef": iou_coef},
                                       compile=False)
    sets = [("TEST", a.x, a.y)]
    if a.xval and a.yval:
        sets.insert(0, ("VALIDATION", a.xval, a.yval))
    for name, xp, yp in sets:
        X, Y = np.load(xp), np.load(yp)
        if X.ndim == 3: X = X[..., None]
        if Y.ndim == 3: Y = Y[..., None]
        prob = model.predict(X, batch_size=8, verbose=0)
        report(name, Y, prob)

    if a.history:
        import pandas as pd, matplotlib
        matplotlib.use("Agg"); import matplotlib.pyplot as plt
        h = pd.read_csv(a.history)
        ep = np.arange(1, len(h) + 1)
        best = int(h[a.monitor].idxmin() if "loss" in a.monitor else h[a.monitor].idxmax()) + 1
        print(f"\nModel selected at epoch {best} by {a.monitor} = {h[a.monitor].iloc[best-1]:.4f}")
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))
        for k, axis in (("loss", ax[0]), ("dice_coef", ax[1])):
            if k in h: axis.plot(ep, h[k], "-o", label=f"Train {k}")
            if "val_" + k in h: axis.plot(ep, h["val_" + k], "-s", label=f"Validation {k}")
            axis.axvline(best, ls="--", c="grey", label=f"Selected epoch ({best})")
            axis.set_xlabel("Epoch"); axis.set_ylabel(k); axis.legend()
        plt.tight_layout(); plt.savefig("figure14_learning_curve_complete.png", dpi=300)
        print("Saved figure14_learning_curve_complete.png")


if __name__ == "__main__":
    main()
