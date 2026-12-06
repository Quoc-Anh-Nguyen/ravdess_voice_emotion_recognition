"""Evaluate emotion2vec embeddings with linear, SVM, then MLP probes.

All reported predictions are out-of-fold using the same deterministic
speaker-independent GroupKFold split. Preprocessing is fit inside each fold.
The best probe by macro-F1 is refit on all rows and saved for demo inference.
"""
from __future__ import annotations

import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, recall_score)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_FEATURES = os.path.join(ROOT, "data", "features_emotion2vec.csv")
REPORT_DIR = os.path.join(ROOT, "reports", "emotion2vec")
MODEL_DIR = os.path.join(ROOT, "models", "emotion2vec")
CLASSES = ["neutral", "calm", "happy", "sad", "angry", "fearful",
           "disgust", "surprised"]
LABEL_COLUMNS = {"filename", "actor", "gender", "emotion", "emotion_code",
                 "intensity", "intensity_code", "statement", "statement_code",
                 "repetition", "vocal_channel", "modality", "duration_sec",
                 "sample_rate", "n_frames", "raw_path", "processed_path",
                 "mel_path", "mfcc_path"}
SEED = 17


def metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "uar": float(recall_score(y_true, y_pred, labels=CLASSES,
                                  average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=CLASSES,
                                   average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=CLASSES,
                                      average="weighted", zero_division=0)),
    }


def mlp_model(input_dim: int, seed: int):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(input_dim, 256), nn.ReLU(), nn.Dropout(0.25),
                         nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.15),
                         nn.Linear(64, len(CLASSES)))


def fit_mlp(x_train, y_train, x_val, y_val, seed, epochs, patience, fold):
    model = mlp_model(x_train.shape[1], seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    criterion = nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(torch.from_numpy(x_train),
                                      torch.from_numpy(y_train)),
                        batch_size=64, shuffle=True, generator=generator)
    xv, yv = torch.from_numpy(x_val), torch.from_numpy(y_val)
    best_state, best_f1, best_epoch, stale = None, -1.0, 1, 0
    logs = []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            val_logits = model(xv)
            val_loss = float(criterion(val_logits, yv))
            pred = val_logits.argmax(1).numpy()
        score = f1_score(yv.numpy(), pred, labels=list(range(len(CLASSES))),
                         average="macro", zero_division=0)
        logs.append({"fold": fold, "epoch": epoch,
                     "train_loss": float(np.mean(losses)),
                     "val_loss": val_loss, "val_macro_f1": float(score),
                     "val_accuracy": float(accuracy_score(yv.numpy(), pred))})
        if score > best_f1:
            best_f1, best_epoch, stale = score, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    return model, best_epoch, logs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=DEFAULT_FEATURES)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--mlp-epochs", type=int, default=100)
    ap.add_argument("--mlp-patience", type=int, default=12)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--output-dir", default=REPORT_DIR)
    ap.add_argument("--select-probe", choices=("linear", "svm", "mlp"),
                    help="Optional probe selected on a separate development split; "
                         "leave unset to report all probes without choosing a winner.")
    args = ap.parse_args()
    if args.folds < 2 or args.mlp_epochs < 1 or args.mlp_patience < 1:
        ap.error("folds must be >=2 and MLP epochs/patience must be positive")

    df = pd.read_csv(args.features)
    meta_path = os.path.join(ROOT, "ravdess_metadata.csv")
    expected_rows = len(pd.read_csv(meta_path, usecols=["filename"]))
    required = {"actor", "emotion"}
    if not required.issubset(df.columns):
        raise SystemExit(f"Missing required columns: {sorted(required - set(df.columns))}")
    feature_cols = [c for c in df.columns if c not in LABEL_COLUMNS
                    and pd.api.types.is_numeric_dtype(df[c])]
    if not feature_cols:
        raise SystemExit("No numeric embedding columns found")
    if df[feature_cols].isna().any().any():
        raise SystemExit("Embedding matrix contains missing values")
    if df["filename"].duplicated().any():
        raise SystemExit("Feature file contains duplicate filenames")
    if len(df) != expected_rows:
        raise SystemExit(f"Expected embeddings for all {expected_rows} clips; found {len(df)}")
    metadata_names = set(pd.read_csv(meta_path, usecols=["filename"])["filename"])
    if set(df["filename"]) != metadata_names:
        raise SystemExit("Feature filenames do not exactly match the metadata dataset")
    unknown = sorted(set(df["emotion"]) - set(CLASSES))
    if unknown:
        raise SystemExit(f"Unexpected emotion labels: {unknown}")
    X = df[feature_cols].to_numpy(dtype=np.float32)
    y_labels = df["emotion"].to_numpy()
    y = np.array([CLASSES.index(e) for e in y_labels], dtype=np.int64)
    groups = df["actor"].to_numpy()
    if df["filename"].isna().any() or df["actor"].isna().any():
        raise SystemExit("Filename/actor metadata contains missing values")
    if len(np.unique(groups)) < args.folds:
        raise SystemExit("Number of actors is smaller than requested fold count")

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    splits = list(GroupKFold(n_splits=args.folds).split(X, y, groups))
    records, oof, mlp_logs = [], {}, []
    for probe_name in ("linear", "svm", "mlp"):
        preds = np.full(len(y), -1, dtype=np.int64)
        for fold, (train_idx, test_idx) in enumerate(splits, 1):
            if probe_name == "linear":
                model = Pipeline([("scale", StandardScaler()),
                                  ("probe", LogisticRegression(
                                      max_iter=3000, class_weight="balanced",
                                      random_state=args.seed))])
                model.fit(X[train_idx], y_labels[train_idx])
                pred = np.array([CLASSES.index(v) for v in model.predict(X[test_idx])])
                best_epoch = None
            elif probe_name == "svm":
                model = Pipeline([("scale", StandardScaler()),
                                  ("probe", SVC(C=10, gamma="scale", kernel="rbf",
                                                class_weight="balanced"))])
                model.fit(X[train_idx], y_labels[train_idx])
                pred = np.array([CLASSES.index(v) for v in model.predict(X[test_idx])])
                best_epoch = None
            else:
                inner = GroupShuffleSplit(n_splits=1, test_size=0.2,
                                          random_state=args.seed + fold)
                inner_train_rel, val_rel = next(inner.split(
                    X[train_idx], y[train_idx], groups[train_idx]))
                fit_idx, val_idx = train_idx[inner_train_rel], train_idx[val_rel]
                scaler = StandardScaler().fit(X[fit_idx])
                x_fit = scaler.transform(X[fit_idx]).astype(np.float32)
                x_val = scaler.transform(X[val_idx]).astype(np.float32)
                x_test = scaler.transform(X[test_idx]).astype(np.float32)
                model, best_epoch, logs = fit_mlp(
                    x_fit, y[fit_idx], x_val, y[val_idx], args.seed + fold,
                    args.mlp_epochs, args.mlp_patience, fold)
                mlp_logs.extend(logs)
                model.eval()
                with torch.no_grad():
                    pred = model(torch.from_numpy(x_test)).argmax(1).numpy()
            preds[test_idx] = pred
            fm = metrics(y_labels[test_idx], np.array(CLASSES)[pred])
            records.append({"probe": probe_name, "fold": fold,
                            "test_actors": ",".join(map(str, sorted(set(groups[test_idx])))),
                            **fm, "best_epoch": best_epoch})
            print(f"{probe_name} fold {fold}/{args.folds}: "
                  f"macro-F1={fm['macro_f1']:.4f} acc={fm['accuracy']:.4f}",
                  flush=True)
        oof[probe_name] = preds

    fold_df = pd.DataFrame(records)
    fold_df.to_csv(os.path.join(args.output_dir, "fold_results.csv"), index=False)
    pd.DataFrame(mlp_logs).to_csv(
        os.path.join(args.output_dir, "mlp_epoch_log.csv"), index=False)
    summaries = {}
    for name, pred_ids in oof.items():
        full_metrics = metrics(y_labels, np.array(CLASSES)[pred_ids])
        per_fold = fold_df[fold_df.probe == name]
        summaries[name] = {**full_metrics,
                           "fold_macro_f1_mean": float(per_fold.macro_f1.mean()),
                           "fold_macro_f1_std": float(per_fold.macro_f1.std(ddof=0))}
        cm = confusion_matrix(y_labels, np.array(CLASSES)[pred_ids], labels=CLASSES)
        pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(
            os.path.join(args.output_dir, f"{name}_confusion_matrix.csv"))
        pd.DataFrame({"y_true": y_labels, "y_pred": np.array(CLASSES)[pred_ids],
                      "actor": groups}).to_csv(
            os.path.join(args.output_dir, f"{name}_oof_predictions.csv"), index=False)
        with open(os.path.join(args.output_dir, f"{name}_classification_report.txt"),
                  "w", encoding="utf-8") as fh:
            fh.write(classification_report(y_labels, np.array(CLASSES)[pred_ids],
                                          labels=CLASSES, zero_division=0))

    summary = {"features": os.path.abspath(args.features), "n_samples": len(df),
               "n_actors": int(len(np.unique(groups))), "embedding_dim": len(feature_cols),
               "folds": args.folds, "protocol": "GroupKFold by actor",
               "probe_order": ["linear", "svm", "mlp"], "probes": summaries,
               "selected_probe_for_demo": args.select_probe}
    with open(os.path.join(args.output_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    if args.select_probe is None:
        print("Probe evaluation complete. No demo probe selected; "
              "choose one based on a separate development protocol.")
        return 0

    # Refit requested probe on all data for later inference/demo use.
    winner = args.select_probe
    if winner == "linear":
        final_model = Pipeline([("scale", StandardScaler()),
                                ("probe", LogisticRegression(max_iter=3000,
                                                              class_weight="balanced",
                                                              random_state=args.seed))])
        final_model.fit(X, y_labels)
        bundle = {"kind": winner, "model": final_model, "classes": CLASSES,
                  "feature_columns": feature_cols, "embedding_model": "iic/emotion2vec_plus_base"}
    elif winner == "svm":
        final_model = Pipeline([("scale", StandardScaler()),
                                ("probe", SVC(C=10, gamma="scale", kernel="rbf",
                                              class_weight="balanced",
                                              probability=True))])
        final_model.fit(X, y_labels)
        bundle = {"kind": winner, "model": final_model, "classes": CLASSES,
                  "feature_columns": feature_cols, "embedding_model": "iic/emotion2vec_plus_base"}
    else:
        scaler = StandardScaler().fit(X)
        xs = scaler.transform(X).astype(np.float32)
        best_epoch = max(1, int(round(fold_df.loc[
            fold_df.probe == "mlp", "best_epoch"].median())))
        # Train final MLP on all rows for the selected epoch count.
        final_net = mlp_model(X.shape[1], args.seed)
        optimizer = torch.optim.AdamW(final_net.parameters(), lr=1e-3, weight_decay=1e-3)
        loader = DataLoader(TensorDataset(torch.from_numpy(xs), torch.from_numpy(y)),
                            batch_size=64, shuffle=True,
                            generator=torch.Generator().manual_seed(args.seed))
        criterion = nn.CrossEntropyLoss()
        for _ in range(best_epoch):
            final_net.train()
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = criterion(final_net(xb), yb)
                loss.backward()
                optimizer.step()
        bundle = {"kind": winner, "model_state": final_net.state_dict(),
                  "scaler": scaler, "classes": CLASSES,
                  "feature_columns": feature_cols,
                  "input_dim": X.shape[1], "mlp_hidden_dims": [256, 64],
                  "mlp_dropout": [0.25, 0.15], "embedding_model": "iic/emotion2vec_plus_base"}
    model_path = os.path.join(MODEL_DIR, "best_probe.joblib" if winner != "mlp"
                              else "best_probe.pt")
    if winner == "mlp":
        torch.save(bundle, model_path)
    else:
        joblib.dump(bundle, model_path)
    summary["demo_model_path"] = model_path
    with open(os.path.join(args.output_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"Saved requested demo probe: {winner}; saved {model_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
