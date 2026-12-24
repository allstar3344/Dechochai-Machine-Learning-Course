"""
ขั้นตอนที่ 4: ฝึก Dummy baseline และ KNN ค่าเริ่มต้น (k=5) เทียบก่อน/หลังปรับสเกล StandardScaler
สามารถรันไฟล์นี้เดี่ยว ๆ ได้ด้วยคำสั่ง: python src/train_model.py

หน้าที่หลัก:
1. โจทย์จำแนก 3 โจทย์ (bin, behavior, bank):
   - ฝึก DummyClassifier (ทำนายคลาสที่พบบ่อยสุดเป็นเกณฑ์ฐาน)
   - ฝึก KNN (k=5) แบบไม่ปรับสเกล vs แบบปรับด้วย StandardScaler ภายใน Pipeline
   - บันทึกโมเดลค่าเริ่มต้นแบบปรับสเกลลง outputs/models/knn_base_*.pkl
2. โจทย์พยากรณ์ยอดโอน (amount_reg):
   - ฝึก DummyRegressor (ค่าเฉลี่ยชุด Train) เทียบกับ KNN Regressor (k=5) ก่อน/หลังปรับสเกล
   - วัด RMSE, MAE และ R2 แล้วบันทึก outputs/models/knn_base_amount_reg.pkl
3. บันทึกตาราง 04_baseline_result.csv, 04_scaling_comparison.csv และกราฟ 04_scaling_comparison.png
"""

# ==============================================================================
# ส่วนที่ 1: นำเข้าไลบรารีและโมดูลเตรียมข้อมูล
# ==============================================================================
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import prepare_data
from src.config import (
    BEH_FEATURES,
    CSV_DIR,
    MODEL_DIR,
    PLOT_DIR,
    RANDOM_STATE,
    TASK_SPECS,
    configure_console_utf8,
    ensure_dirs,
    setup_thai_matplotlib,
)


# ==============================================================================
# ส่วนที่ 2: ฟังก์ชันสร้างโมเดลและวาดกราฟเปรียบเทียบก่อน/หลังปรับสเกล
# ==============================================================================
def make_scaled_knn_clf(n_neighbors: int = 5, weights: str = "uniform", metric: str = "euclidean") -> Pipeline:
    """สร้าง Pipeline รวม StandardScaler และ KNeighborsClassifier"""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights, metric=metric)),
        ]
    )


def make_scaled_knn_reg(n_neighbors: int = 5, weights: str = "uniform", metric: str = "euclidean") -> Pipeline:
    """สร้าง Pipeline รวม StandardScaler และ KNeighborsRegressor"""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("knn", KNeighborsRegressor(n_neighbors=n_neighbors, weights=weights, metric=metric)),
        ]
    )


def plot_scaling_comparison(scale_df: pd.DataFrame, out_path: Path) -> None:
    """วาดกราฟเทียบ Dummy vs KNN ไม่ปรับสเกล vs KNN + StandardScaler ทั้งจำแนกและพยากรณ์"""
    setup_thai_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.4))
    fig.suptitle(
        "เปรียบเทียบผลของ Dummy Baseline, KNN ไม่ปรับสเกล และ KNN + StandardScaler (k=5)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )

    # ซ้าย: งานจำแนก 3 โจทย์ (Macro F1)
    ax = axes[0]
    clf_df = scale_df[scale_df["task_type"] == "classification"].copy()
    tasks = ["bin", "behavior", "bank"]
    labels = ["1. ปกติ vs รวบยอด\n(Test 24)", "2. พฤติกรรมผู้โอน\n(4-Fold CV N=25)", "3. ธนาคารจากภาพ\n(Test 24)"]
    x = np.arange(len(tasks))
    w = 0.25

    def _pick(variant: str) -> List[float]:
        return [float(clf_df[(clf_df["task"] == t) & (clf_df["variant"] == variant)]["score_primary"].iloc[0]) for t in tasks]

    b1 = ax.bar(x - w, _pick("dummy"), w, label="Dummy (คลาสพบบ่อยสุด)", color="#CBD5E0", edgecolor="#4A5568")
    b2 = ax.bar(x, _pick("knn_unscaled_k5"), w, label="KNN ไม่ปรับสเกล (k=5)", color="#FC8181")
    b3 = ax.bar(x + w, _pick("knn_scaled_k5"), w, label="KNN + StandardScaler (k=5)", color="#3182CE")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0, 1.24)
    ax.set_ylabel("Macro F1-score (ยิ่งสูงยิ่งดี)")
    ax.set_title("งานจำแนก 3 โจทย์: Macro F1-score", fontweight="bold")
    ax.legend(fontsize=8.2, loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.25)
    for grp in (b1, b2, b3):
        for bar in grp:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", fontsize=8, fontweight="bold")

    # ขวา: งานพยากรณ์ยอดโอน (RMSE บาท — ยิ่งต่ำยิ่งดี)
    ax = axes[1]
    reg_df = scale_df[scale_df["task_type"] == "regression"].copy()
    variants = ["dummy", "knn_unscaled_k5", "knn_scaled_k5"]
    v_labels = ["Dummy\n(ค่าเฉลี่ย)", "KNN ไม่ปรับสเกล\n(k=5)", "KNN + StandardScaler\n(k=5)"]
    v_colors = ["#CBD5E0", "#FC8181", "#38A169"]
    rmse_vals = [float(reg_df[reg_df["variant"] == v]["score_primary"].iloc[0]) for v in variants]
    bars = ax.bar(v_labels, rmse_vals, color=v_colors, width=0.56, edgecolor="#2D3748", linewidth=0.6)
    ax.set_ylim(0, max(rmse_vals) * 1.28)
    ax.set_ylabel("Test RMSE (บาท — ยิ่งต่ำยิ่งดี)")
    ax.set_title("งานพยากรณ์ยอดโอน: Test RMSE (24 สลิป)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    for bar, val in zip(bars, rmse_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + max(rmse_vals) * 0.025, f"{val:.2f} บ.", ha="center", fontsize=9.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# ส่วนที่ 3: รันการฝึก Dummy และ KNN ค่าเริ่มต้นครบทั้ง 4 โจทย์
# ==============================================================================
def main() -> None:
    """จุดเริ่มต้นขั้นตอนที่ 4: ฝึก Dummy และ KNN ค่าเริ่มต้น (k=5)"""
    configure_console_utf8()
    ensure_dirs()

    if not (CSV_DIR / "train_bin.csv").exists():
        prepare_data.main()

    base_rows: List[Dict[str, Any]] = []
    scale_rows: List[Dict[str, Any]] = []

    print("=== ขั้นตอนที่ 4: ฝึก Dummy Baseline และ KNN ค่าเริ่มต้น (k=5) ===")
    for task_id in ("bin", "behavior", "bank"):
        X_train, X_test, y_train, y_test = prepare_data.load_task_splits(task_id)

        dummy_clf = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
        knn_raw = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)
        knn_scaled = make_scaled_knn_clf(n_neighbors=5).fit(X_train, y_train)
        joblib.dump(knn_scaled, MODEL_DIR / f"knn_base_{task_id}.pkl")

        if task_id == "behavior":
            full_beh = pd.read_csv(CSV_DIR / "full_behavior.csv", encoding="utf-8-sig")
            X_full = full_beh[BEH_FEATURES]
            y_full = full_beh["Cluster"].to_numpy()
            cv4 = StratifiedKFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE)
            oof_dummy = cross_val_predict(DummyClassifier(strategy="most_frequent"), X_full, y_full, cv=cv4)
            oof_raw = cross_val_predict(KNeighborsClassifier(n_neighbors=5), X_full, y_full, cv=cv4)
            oof_scaled = cross_val_predict(make_scaled_knn_clf(n_neighbors=5), X_full, y_full, cv=cv4)
            eval_scope = "4-Fold Stratified OOF (25 paid)"
            variant_preds = [
                ("dummy", y_full, oof_dummy),
                ("knn_unscaled_k5", y_full, oof_raw),
                ("knn_scaled_k5", y_full, oof_scaled),
            ]
        else:
            eval_scope = f"Holdout Test ({len(y_test)})"
            variant_preds = [
                ("dummy", y_test.to_numpy(), dummy_clf.predict(X_test)),
                ("knn_unscaled_k5", y_test.to_numpy(), knn_raw.predict(X_test)),
                ("knn_scaled_k5", y_test.to_numpy(), knn_scaled.predict(X_test)),
            ]

        for variant, yt, yp in variant_preds:
            acc = float(accuracy_score(yt, yp))
            f1m = float(f1_score(yt, yp, average="macro", zero_division=0))
            scale_rows.append(
                {
                    "task": task_id,
                    "task_type": "classification",
                    "eval_scope": eval_scope,
                    "variant": variant,
                    "accuracy": round(acc, 4),
                    "f1_macro": round(f1m, 4),
                    "rmse": "",
                    "mae": "",
                    "r2": "",
                    "score_primary": round(f1m, 4),
                    "primary_metric": "f1_macro",
                }
            )

        tr_acc_scaled = float(accuracy_score(y_train, knn_scaled.predict(X_train)))
        te_acc_scaled = float(accuracy_score(y_test, knn_scaled.predict(X_test)))
        te_f1_scaled = float(f1_score(y_test, knn_scaled.predict(X_test), average="macro", zero_division=0))
        base_rows.append(
            {
                "task": task_id,
                "model": "knn_scaled_k5",
                "train_accuracy": round(tr_acc_scaled, 4),
                "test_accuracy": round(te_acc_scaled, 4),
                "test_f1_macro": round(te_f1_scaled, 4),
                "train_rmse": "",
                "test_rmse": "",
                "test_mae": "",
                "test_r2": "",
            }
        )
        raw_f1 = scale_rows[-2]["f1_macro"]
        scl_f1 = scale_rows[-1]["f1_macro"]
        dum_f1 = scale_rows[-3]["f1_macro"]
        print(f"- [{task_id}] Dummy F1={dum_f1:.4f} | Unscaled k=5 F1={raw_f1:.4f} | Scaled k=5 F1={scl_f1:.4f} ({eval_scope})")

    # โจทย์ที่ 4: Regression พยากรณ์ยอดโอน (Amount บาท)
    Xr_tr, Xr_te, yr_tr, yr_te = prepare_data.load_regression_splits()
    dummy_reg = DummyRegressor(strategy="mean").fit(Xr_tr, yr_tr)
    reg_raw = KNeighborsRegressor(n_neighbors=5).fit(Xr_tr, yr_tr)
    reg_scaled = make_scaled_knn_reg(n_neighbors=5).fit(Xr_tr, yr_tr)
    joblib.dump(reg_scaled, MODEL_DIR / "knn_base_amount_reg.pkl")

    for variant, mdl in (
        ("dummy", dummy_reg),
        ("knn_unscaled_k5", reg_raw),
        ("knn_scaled_k5", reg_scaled),
    ):
        yp = mdl.predict(Xr_te)
        rmse = float(root_mean_squared_error(yr_te, yp))
        mae = float(mean_absolute_error(yr_te, yp))
        r2 = float(r2_score(yr_te, yp))
        scale_rows.append(
            {
                "task": "amount_reg",
                "task_type": "regression",
                "eval_scope": f"Holdout Test ({len(yr_te)})",
                "variant": variant,
                "accuracy": "",
                "f1_macro": "",
                "rmse": round(rmse, 4),
                "mae": round(mae, 4),
                "r2": round(r2, 4),
                "score_primary": round(rmse, 4),
                "primary_metric": "rmse",
            }
        )

    tr_pred_s = reg_scaled.predict(Xr_tr)
    te_pred_s = reg_scaled.predict(Xr_te)
    base_rows.append(
        {
            "task": "amount_reg",
            "model": "knn_scaled_k5",
            "train_accuracy": "",
            "test_accuracy": "",
            "test_f1_macro": "",
            "train_rmse": round(float(root_mean_squared_error(yr_tr, tr_pred_s)), 4),
            "test_rmse": round(float(root_mean_squared_error(yr_te, te_pred_s)), 4),
            "test_mae": round(float(mean_absolute_error(yr_te, te_pred_s)), 4),
            "test_r2": round(float(r2_score(yr_te, te_pred_s)), 4),
        }
    )
    print(
        f"- [amount_reg] Dummy RMSE={scale_rows[-3]['rmse']:.2f} บ. | "
        f"Unscaled k=5 RMSE={scale_rows[-2]['rmse']:.2f} บ. | "
        f"Scaled k=5 RMSE={scale_rows[-1]['rmse']:.2f} บ."
    )

    pd.DataFrame(base_rows).to_csv(CSV_DIR / "04_baseline_result.csv", index=False, encoding="utf-8-sig")
    scale_df = pd.DataFrame(scale_rows)
    scale_df.to_csv(CSV_DIR / "04_scaling_comparison.csv", index=False, encoding="utf-8-sig")
    plot_scaling_comparison(scale_df, PLOT_DIR / "04_scaling_comparison.png")
    print("บันทึกผลค่าเริ่มต้น CSV, กราฟ 04_scaling_comparison.png และ outputs/models/knn_base_*.pkl เรียบร้อย")


if __name__ == "__main__":
    main()
