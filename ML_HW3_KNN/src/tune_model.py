"""
ขั้นตอนที่ 5: ปรับค่าพารามิเตอร์ของ KNN ด้วย GridSearchCV (Pipeline รวม StandardScaler)
สามารถรันไฟล์นี้เดี่ยว ๆ ได้ด้วยคำสั่ง: python src/tune_model.py

หน้าที่หลัก:
1. ค้นหาชุดพารามิเตอร์ที่ดีที่สุด (n_neighbors, weights, metric) ด้วย GridSearchCV โดยใส่ StandardScaler
   ไว้ภายใน Pipeline ทุก Fold เพื่อป้องกัน Data Leakage:
   - โจทย์ 1 (bin): 5-Fold Stratified CV, scoring = f1_macro
   - โจทย์ 2 (behavior): 3-Fold Stratified CV บน Train 20 คน (จำกัด k <= 11 เพราะแต่ละ Fold มี 13 คน)
   - โจทย์ 3 (bank): 5-Fold Stratified CV, scoring = f1_macro
   - โจทย์ 4 (amount_reg): 5-Fold KFold, scoring = neg_root_mean_squared_error
2. สร้างกราฟ K-Curve เทียบคะแนน Train vs CV ตามค่า k ทั้งงานจำแนกและงานพยากรณ์ยอดโอน
3. บันทึกตาราง 05_*.csv, กราฟ 05_*.png และโมเดล outputs/models/knn_best_*.pkl
"""

# ==============================================================================
# ส่วนที่ 1: นำเข้าไลบรารีและการตั้งค่ากลาง
# ==============================================================================
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import prepare_data, train_model
from src.config import (
    BEH_FEATURES,
    CSV_DIR,
    MODEL_DIR,
    PLOT_DIR,
    RANDOM_STATE,
    configure_console_utf8,
    ensure_dirs,
    setup_thai_matplotlib,
)


# ==============================================================================
# ส่วนที่ 2: ฟังก์ชันรัน GridSearchCV และสร้างกราฟ K-Curve
# ==============================================================================
def run_clf_grid_search(task_id: str, X_train: pd.DataFrame, y_train: pd.Series) -> GridSearchCV:
    """ปรับค่า KNN สำหรับโจทย์จำแนก โดยใส่ StandardScaler ไว้ใน Pipeline ทุก Fold"""
    if task_id == "behavior":
        k_values = [1, 2, 3, 4, 5, 7, 9, 11]
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    else:
        k_values = [1, 3, 5, 7, 9, 11, 13, 15]
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    pipe = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier())])
    param_grid = {
        "knn__n_neighbors": k_values,
        "knn__weights": ["uniform", "distance"],
        "knn__metric": ["euclidean", "manhattan"],
    }
    gs = GridSearchCV(
        pipe,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        return_train_score=True,
        n_jobs=1,
    )
    gs.fit(X_train, y_train)
    return gs


def run_reg_grid_search(X_train: pd.DataFrame, y_train: pd.Series) -> GridSearchCV:
    """ปรับค่า KNN Regressor สำหรับพยากรณ์ยอดโอน (บาท) ด้วย RMSE 5-Fold CV"""
    pipe = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsRegressor())])
    param_grid = {
        "knn__n_neighbors": [1, 3, 5, 7, 9, 11, 13, 15],
        "knn__weights": ["uniform", "distance"],
        "knn__metric": ["euclidean", "manhattan"],
    }
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    gs = GridSearchCV(
        pipe,
        param_grid=param_grid,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        return_train_score=True,
        n_jobs=1,
    )
    gs.fit(X_train, y_train)
    return gs


def compute_clf_k_curve(
    task_id: str,
    X: pd.DataFrame,
    y: pd.Series,
    best_weights: str,
    best_metric: str,
    k_values: List[int],
    n_splits: int,
) -> pd.DataFrame:
    """คำนวณ Train vs CV Macro F1 ตามค่า k โดยยึด weights และ metric ที่ดีที่สุด"""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    rows: List[Dict[str, Any]] = []
    for k in k_values:
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("knn", KNeighborsClassifier(n_neighbors=k, weights=best_weights, metric=best_metric)),
            ]
        )
        res = cross_validate(pipe, X, y, cv=cv, scoring="f1_macro", return_train_score=True, n_jobs=1)
        rows.append(
            {
                "task": task_id,
                "k": int(k),
                "weights": best_weights,
                "metric": best_metric,
                "cv_folds": int(n_splits),
                "train_f1_macro": round(float(res["train_score"].mean()), 4),
                "cv_f1_macro": round(float(res["test_score"].mean()), 4),
                "cv_std": round(float(res["test_score"].std()), 4),
            }
        )
    return pd.DataFrame(rows)


def compute_reg_k_curve(
    X: pd.DataFrame,
    y: pd.Series,
    best_weights: str,
    best_metric: str,
    k_values: List[int],
) -> pd.DataFrame:
    """คำนวณ Train vs 5-Fold CV RMSE (บาท) ตามค่า k สำหรับโจทย์พยากรณ์ยอดโอน"""
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows: List[Dict[str, Any]] = []
    for k in k_values:
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("knn", KNeighborsRegressor(n_neighbors=k, weights=best_weights, metric=best_metric)),
            ]
        )
        res = cross_validate(
            pipe, X, y, cv=cv, scoring="neg_root_mean_squared_error", return_train_score=True, n_jobs=1
        )
        rows.append(
            {
                "task": "amount_reg",
                "k": int(k),
                "weights": best_weights,
                "metric": best_metric,
                "cv_folds": 5,
                "train_rmse": round(float(-res["train_score"].mean()), 4),
                "cv_rmse": round(float(-res["test_score"].mean()), 4),
                "cv_std": round(float(res["test_score"].std()), 4),
            }
        )
    return pd.DataFrame(rows)


def plot_clf_k_curves(k_df: pd.DataFrame, best_k_map: Dict[str, int], out_path: Path) -> None:
    """วาดกราฟ K-Curve 3 แผงสำหรับโจทย์จำแนกทั้ง 3 โจทย์"""
    setup_thai_matplotlib()
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.0))
    fig.suptitle(
        "กราฟเลือกค่า k ที่เหมาะสม (Train vs CV Macro F1-score) ของ KNN งานจำแนก",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )

    panels = [
        ("bin", "1. ปกติ vs รวบยอด (5-Fold CV)"),
        ("behavior", "2. พฤติกรรมผู้โอน (4-Fold CV, N=25)"),
        ("bank", "3. ธนาคารจากภาพ (5-Fold CV)"),
    ]
    for ax, (tid, title) in zip(axes, panels):
        sub = k_df[k_df["task"] == tid].sort_values("k")
        ax.plot(sub["k"], sub["train_f1_macro"], marker="o", linestyle="--", color="#A0AEC0", label="Train Macro F1")
        ax.plot(sub["k"], sub["cv_f1_macro"], marker="o", linewidth=2.2, color="#2B6CB0", label="CV Macro F1")
        ax.fill_between(
            sub["k"],
            sub["cv_f1_macro"] - sub["cv_std"],
            sub["cv_f1_macro"] + sub["cv_std"],
            color="#90CDF4",
            alpha=0.25,
        )
        bk = best_k_map[tid]
        ax.axvline(bk, color="#E53E3E", linestyle=":", linewidth=1.8, label=f"ค่าที่เลือก (k={bk})")
        ax.set_xticks(sub["k"].tolist())
        ax.set_ylim(0.35, 1.08)
        ax.set_xlabel("จำนวนเพื่อนบ้าน (k)")
        ax.set_ylabel("Macro F1-score")
        ax.set_title(f"{title}\n(weights={sub['weights'].iloc[0]}, metric={sub['metric'].iloc[0]})", fontsize=10.5, fontweight="bold")
        ax.legend(fontsize=8.2, loc="lower right", frameon=True)
        ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_reg_k_curve(reg_k_df: pd.DataFrame, best_k: int, out_path: Path) -> None:
    """วาดกราฟ K-Curve สำหรับงานพยากรณ์ยอดโอน (Train vs 5-Fold CV RMSE)"""
    setup_thai_matplotlib()
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    sub = reg_k_df.sort_values("k")
    ax.plot(sub["k"], sub["train_rmse"], marker="o", linestyle="--", color="#A0AEC0", label="Train RMSE (บาท)")
    ax.plot(sub["k"], sub["cv_rmse"], marker="o", linewidth=2.2, color="#38A169", label="5-Fold CV RMSE (บาท)")
    ax.fill_between(
        sub["k"],
        np.maximum(0.0, sub["cv_rmse"] - sub["cv_std"]),
        sub["cv_rmse"] + sub["cv_std"],
        color="#9AE6B4",
        alpha=0.25,
    )
    ax.axvline(best_k, color="#E53E3E", linestyle=":", linewidth=1.8, label=f"ค่าที่เลือก (k={best_k})")
    ax.set_xticks(sub["k"].tolist())
    ax.set_xlabel("จำนวนเพื่อนบ้าน (k)")
    ax.set_ylabel("RMSE (บาท — ยิ่งต่ำยิ่งดี)")
    ax.set_title(
        f"กราฟเลือกค่า k สำหรับพยากรณ์ยอดโอน (weights={sub['weights'].iloc[0]}, metric={sub['metric'].iloc[0]})",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.legend(fontsize=9, frameon=True)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# ส่วนที่ 3: รันการปรับค่าทั้ง 4 โจทย์และบันทึกผลลัพธ์
# ==============================================================================
def main() -> None:
    """จุดเริ่มต้นขั้นตอนที่ 5: ปรับค่าพารามิเตอร์ KNN ด้วย GridSearchCV"""
    configure_console_utf8()
    ensure_dirs()

    if not (MODEL_DIR / "knn_base_bin.pkl").exists():
        train_model.main()

    best_rows: List[Dict[str, Any]] = []
    clf_k_curves: List[pd.DataFrame] = []
    best_k_map: Dict[str, int] = {}

    print("=== ขั้นตอนที่ 5: ปรับค่าพารามิเตอร์ KNN ด้วย GridSearchCV ===")
    for task_id in ("bin", "behavior", "bank"):
        X_train, _, y_train, _ = prepare_data.load_task_splits(task_id)
        gs = run_clf_grid_search(task_id, X_train, y_train)
        best_pipe: Pipeline = gs.best_estimator_
        bp = gs.best_params_
        bk = int(bp["knn__n_neighbors"])
        bw = str(bp["knn__weights"])
        bm = str(bp["knn__metric"])
        best_k_map[task_id] = bk

        cv_df = pd.DataFrame(gs.cv_results_)[
            [
                "rank_test_score",
                "param_knn__n_neighbors",
                "param_knn__weights",
                "param_knn__metric",
                "mean_train_score",
                "mean_test_score",
                "std_test_score",
            ]
        ].sort_values("rank_test_score")
        cv_df.to_csv(CSV_DIR / f"05_grid_search_{task_id}.csv", index=False, encoding="utf-8-sig")
        joblib.dump(best_pipe, MODEL_DIR / f"knn_best_{task_id}.pkl")

        if task_id == "behavior":
            full_beh = pd.read_csv(CSV_DIR / "full_behavior.csv", encoding="utf-8-sig")
            X_beh_full = full_beh[BEH_FEATURES]
            y_beh_full = full_beh["Cluster"]
            full_pipe = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("knn", KNeighborsClassifier(n_neighbors=bk, weights=bw, metric=bm)),
                ]
            ).fit(X_beh_full, y_beh_full)
            joblib.dump(full_pipe, MODEL_DIR / "knn_best_behavior_full.pkl")
            clf_k_curves.append(compute_clf_k_curve("behavior", X_beh_full, y_beh_full, bw, bm, [1, 2, 3, 4, 5, 7, 9, 11, 13], n_splits=4))
            cv_folds = 3
        else:
            clf_k_curves.append(compute_clf_k_curve(task_id, X_train, y_train, bw, bm, [1, 3, 5, 7, 9, 11, 13, 15], n_splits=5))
            cv_folds = 5

        best_rows.append(
            {
                "task": task_id,
                "task_type": "classification",
                "cv_folds": cv_folds,
                "n_candidates": int(len(cv_df)),
                "n_neighbors": bk,
                "weights": bw,
                "metric": bm,
                "scoring": "f1_macro",
                "best_cv_score": round(float(gs.best_score_), 4),
            }
        )
        print(f"- [{task_id}] k={bk}, weights={bw}, metric={bm} | Best CV F1={gs.best_score_:.4f}")

    # โจทย์ที่ 4: พยากรณ์ยอดโอน (Amount บาท)
    Xr_tr, _, yr_tr, _ = prepare_data.load_regression_splits()
    gs_reg = run_reg_grid_search(Xr_tr, yr_tr)
    best_reg_pipe: Pipeline = gs_reg.best_estimator_
    brp = gs_reg.best_params_
    reg_k = int(brp["knn__n_neighbors"])
    reg_w = str(brp["knn__weights"])
    reg_m = str(brp["knn__metric"])

    cv_reg_df = pd.DataFrame(gs_reg.cv_results_)[
        [
            "rank_test_score",
            "param_knn__n_neighbors",
            "param_knn__weights",
            "param_knn__metric",
            "mean_train_score",
            "mean_test_score",
            "std_test_score",
        ]
    ].sort_values("rank_test_score")
    cv_reg_df["mean_train_rmse"] = (-cv_reg_df["mean_train_score"]).round(4)
    cv_reg_df["mean_cv_rmse"] = (-cv_reg_df["mean_test_score"]).round(4)
    cv_reg_df.to_csv(CSV_DIR / "05_grid_search_amount_reg.csv", index=False, encoding="utf-8-sig")
    joblib.dump(best_reg_pipe, MODEL_DIR / "knn_best_amount_reg.pkl")

    reg_k_df = compute_reg_k_curve(Xr_tr, yr_tr, reg_w, reg_m, [1, 3, 5, 7, 9, 11, 13, 15])
    best_rows.append(
        {
            "task": "amount_reg",
            "task_type": "regression",
            "cv_folds": 5,
            "n_candidates": int(len(cv_reg_df)),
            "n_neighbors": reg_k,
            "weights": reg_w,
            "metric": reg_m,
            "scoring": "rmse",
            "best_cv_score": round(float(-gs_reg.best_score_), 4),
        }
    )
    print(f"- [amount_reg] k={reg_k}, weights={reg_w}, metric={reg_m} | Best CV RMSE={-gs_reg.best_score_:.2f} บ.")

    pd.DataFrame(best_rows).to_csv(CSV_DIR / "05_best_params.csv", index=False, encoding="utf-8-sig")
    k_clf_all = pd.concat(clf_k_curves, ignore_index=True)
    k_clf_all.to_csv(CSV_DIR / "05_k_curve_classification.csv", index=False, encoding="utf-8-sig")
    reg_k_df.to_csv(CSV_DIR / "05_k_curve_regression.csv", index=False, encoding="utf-8-sig")

    plot_clf_k_curves(k_clf_all, best_k_map, PLOT_DIR / "05_k_curve_classification.png")
    plot_reg_k_curve(reg_k_df, reg_k, PLOT_DIR / "05_k_curve_regression.png")
    print("บันทึกผลปรับค่า CSV, กราฟ 05_k_curve_*.png และ outputs/models/knn_best_*.pkl เรียบร้อย")


if __name__ == "__main__":
    main()
