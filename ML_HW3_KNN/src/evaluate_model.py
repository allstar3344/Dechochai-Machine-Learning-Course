"""
ขั้นตอนที่ 6: ประเมินผล ทดสอบเพิ่มเติม พยากรณ์ยอดโอน (RMSE) และเทียบผล KNN vs Decision Tree (ML_HW2)
สามารถรันไฟล์นี้เดี่ยว ๆ ได้ด้วยคำสั่ง: python src/evaluate_model.py

หน้าที่หลัก:
1. เปรียบเทียบ Dummy, KNN ค่าเริ่มต้น (Scaled k=5) และ KNN หลังปรับค่า ทั้ง 3 โจทย์จำแนก
2. ประเมินโจทย์พยากรณ์ยอดโอน (Amount บาท) ด้วย RMSE, MAE และ R2 ทั้ง Holdout Test และแบ่งตามเวลา
3. ทดสอบเพิ่มเติมแบบไม่ให้สเกลรั่ว (StandardScaler อยู่ภายใน Pipeline ทุก Fold):
   - โจทย์ 1: StratifiedGroupKFold (5-Fold แยกตามคน) และ Chronological 80/20 Split
   - โจทย์ 2: 4-Fold Stratified OOF และ Leave-One-Out CV (LOOCV, N=25 คน)
   - โจทย์ 3: StratifiedGroupKFold (5-Fold), 5-Fold OOF (N=117) และทดสอบสลิปที่ไม่มี QR Code (3 ใบ)
4. เทียบคะแนน KNN (ML_HW3) กับ Decision Tree (ML_HW2) และสร้างกราฟผลลัพธ์ 5 ภาพ
5. บันทึกตาราง 06_*.csv และสรุป JSON ลง outputs/evaluation_summary.json
"""

# ==============================================================================
# ส่วนที่ 1: นำเข้าไลบรารีและโมดูลก่อนหน้า
# ==============================================================================
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.model_selection import (
    LeaveOneOut,
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import prepare_data, tune_model
from src.config import (
    BANK_FEATURES,
    BEH_FEATURES,
    BIN_FEATURES,
    CSV_DIR,
    EVAL_SUMMARY_JSON,
    ML_HW2_DT_FALLBACK,
    ML_HW2_SUMMARY_JSON,
    MODEL_DIR,
    PLOT_DIR,
    RANDOM_STATE,
    TASK_SPECS,
    configure_console_utf8,
    ensure_dirs,
    setup_thai_matplotlib,
)


# ==============================================================================
# ส่วนที่ 2: ตัวช่วยแทนค่าว่างและคำนวณตัวชี้วัดมาตรฐาน
# ==============================================================================
class _HourNightImputer(BaseEstimator, TransformerMixin):
    """แทนค่าว่างของ hour ด้วย Median ของ Train ในแต่ละ Fold แล้วอัปเดต is_night"""

    def __init__(self, feature_names: List[str]) -> None:
        self.feature_names = feature_names

    def fit(self, X: pd.DataFrame | np.ndarray, y: Any = None) -> "_HourNightImputer":
        df = pd.DataFrame(X, columns=self.feature_names)
        self.hour_median_ = float(pd.to_numeric(df["hour"], errors="coerce").median())
        if np.isnan(self.hour_median_):
            self.hour_median_ = 18.0
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        df = pd.DataFrame(X, columns=self.feature_names).copy()
        df["hour"] = pd.to_numeric(df["hour"], errors="coerce").fillna(self.hour_median_)
        df["is_night"] = ((df["hour"] >= 20.0) | (df["hour"] < 6.0)).astype(float)
        return df.to_numpy(dtype=float)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """คำนวณ Accuracy, Precision, Recall และ F1-score ทั้ง Macro และ Weighted"""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def per_class_report_rows(
    task_id: str,
    model_name: str,
    eval_scope: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_values: List[Any],
    class_names: List[str],
) -> List[Dict[str, Any]]:
    """สร้างแถวตาราง Precision / Recall / F1 รายคลาส"""
    prec = precision_score(y_true, y_pred, labels=class_values, average=None, zero_division=0)
    rec = recall_score(y_true, y_pred, labels=class_values, average=None, zero_division=0)
    f1 = f1_score(y_true, y_pred, labels=class_values, average=None, zero_division=0)
    rows: List[Dict[str, Any]] = []
    for idx, (cval, cname) in enumerate(zip(class_values, class_names)):
        rows.append(
            {
                "task": task_id,
                "model": model_name,
                "eval_scope": eval_scope,
                "class_name": cname,
                "precision": round(float(prec[idx]), 4),
                "recall": round(float(rec[idx]), 4),
                "f1_score": round(float(f1[idx]), 4),
                "support": int(np.sum(y_true == cval)),
            }
        )
    return rows


def extract_knn_params(pipe: Pipeline) -> Dict[str, Any]:
    """ดึงพารามิเตอร์หลักของ KNeighbors จาก Pipeline"""
    knn = pipe.named_steps["knn"]
    return {
        "n_neighbors": int(knn.n_neighbors),
        "weights": str(knn.weights),
        "metric": str(knn.metric),
    }


def load_hw2_dt_scores() -> Dict[str, Dict[str, float]]:
    """อ่านคะแนน Decision Tree (ML_HW2 Tuned) จากไฟล์ JSON ข้างเคียง หรือใช้ค่าสำรอง"""
    if not ML_HW2_SUMMARY_JSON.exists():
        return ML_HW2_DT_FALLBACK
    try:
        raw = json.loads(ML_HW2_SUMMARY_JSON.read_text(encoding="utf-8"))
        rob = {(r["task"], r["check_name"], r["model"]): float(r["accuracy"]) for r in raw.get("robustness", [])}
        return {
            "bin": {
                "accuracy": float(raw["tasks"]["bin"]["tuned"]["accuracy"]),
                "precision_macro": float(raw["tasks"]["bin"]["tuned"]["precision_macro"]),
                "recall_macro": float(raw["tasks"]["bin"]["tuned"]["recall_macro"]),
                "f1_macro": float(raw["tasks"]["bin"]["tuned"]["f1_macro"]),
                "group_acc": rob.get(("bin", "StratifiedGroupKFold (5-Fold แยกตามนักเรียน)", "tuned"), 0.8890),
                "chrono_acc": rob.get(("bin", "Chronological 80/20 Split (ทำนายช่วงท้ายภาคเรียน)", "tuned"), 0.9167),
            },
            "behavior": {
                "accuracy": float(raw["tasks"]["behavior"]["tuned"]["accuracy"]),
                "precision_macro": float(raw["tasks"]["behavior"]["tuned"]["precision_macro"]),
                "recall_macro": float(raw["tasks"]["behavior"]["tuned"]["recall_macro"]),
                "f1_macro": float(raw["tasks"]["behavior"]["tuned"]["f1_macro"]),
                "loocv_acc": rob.get(("behavior", "Leave-One-Out CV (LOOCV, N=25 คน)", "tuned"), 0.8000),
            },
            "bank": {
                "accuracy": float(raw["tasks"]["bank"]["tuned"]["accuracy"]),
                "precision_macro": float(raw["tasks"]["bank"]["tuned"]["precision_macro"]),
                "recall_macro": float(raw["tasks"]["bank"]["tuned"]["recall_macro"]),
                "f1_macro": float(raw["tasks"]["bank"]["tuned"]["f1_macro"]),
                "group_acc": rob.get(("bank", "StratifiedGroupKFold (5-Fold แยกตามนักเรียน)", "tuned"), 0.8111),
                "oof_acc": rob.get(("bank", "5-Fold Stratified CV Out-of-Fold (N=117)", "tuned"), 0.8889),
                "no_qr_acc": rob.get(("bank", "No-QR Holdout Test (ฝึก 114 ใบที่มี QR -> ทดสอบ 3 ใบไร้ QR)", "tuned"), 1.0000),
            },
        }
    except Exception:
        return ML_HW2_DT_FALLBACK


# ==============================================================================
# ส่วนที่ 3: ฟังก์ชันวาดกราฟประเมินผลทั้งหมด (5 ภาพ)
# ==============================================================================
def plot_confusion_pair(
    y_true: np.ndarray,
    pred_base: np.ndarray,
    pred_tuned: np.ndarray,
    class_values: List[Any],
    class_names: List[str],
    out_path: Path,
    title: str,
    acc_base: float,
    acc_tuned: float,
    f1_base: float,
    f1_tuned: float,
    base_label: str = "Baseline KNN (k=5)",
    tuned_label: str = "Tuned KNN",
) -> None:
    """วาด Confusion Matrix คู่เทียบ Baseline vs Tuned KNN"""
    setup_thai_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.9))
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)

    panels = [
        (axes[0], pred_base, f"{base_label}\nAcc={acc_base:.3f} | Macro F1={f1_base:.3f}", "Blues"),
        (axes[1], pred_tuned, f"{tuned_label}\nAcc={acc_tuned:.3f} | Macro F1={f1_tuned:.3f}", "Greens"),
    ]
    for ax, pred, sub_title, cmap in panels:
        cm = confusion_matrix(y_true, pred, labels=class_values)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap=cmap,
            xticklabels=class_names,
            yticklabels=class_names,
            cbar=False,
            linewidths=0.6,
            annot_kws={"fontsize": 11, "fontweight": "bold"},
            ax=ax,
        )
        ax.set_title(sub_title, fontsize=11, fontweight="bold")
        ax.set_xlabel("ค่าที่โมเดลทำนาย (Predicted)")
        ax.set_ylabel("ค่าจริง (Actual)")
        ax.tick_params(axis="x", rotation=20)
        ax.tick_params(axis="y", rotation=0)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_regression_results(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    rmse: float,
    mae: float,
    r2: float,
    k_val: int,
    out_path: Path,
) -> None:
    """วาดกราฟเทียบยอดโอนจริง vs ค่าพยากรณ์ และค่าคลาดเคลื่อน (Residuals)"""
    setup_thai_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    fig.suptitle(
        f"ผลพยากรณ์ยอดโอนเงินด้วย KNN Regressor (k={k_val}, Test 24 สลิป) | RMSE={rmse:.2f} บ., MAE={mae:.2f} บ., R2={r2:.3f}",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )

    # ซ้าย: Actual vs Predicted
    ax = axes[0]
    lo = min(float(np.min(y_true)), float(np.min(y_pred)), 0.0)
    hi = max(float(np.max(y_true)), float(np.max(y_pred)), 120.0) * 1.08
    ax.scatter(y_true, y_pred, s=85, color="#3182CE", edgecolor="#1A202C", alpha=0.85, label="สลิปชุดทดสอบ (24 ใบ)")
    ax.plot([lo, hi], [lo, hi], linestyle="--", color="#E53E3E", linewidth=1.6, label="เส้นทำนายตรงเป๊ะ (y = x)")
    ax.set_xlim(lo - 5, hi)
    ax.set_ylim(lo - 5, hi)
    ax.set_xlabel("ยอดโอนจริง (บาท)")
    ax.set_ylabel("ยอดที่โมเดลพยากรณ์ (บาท)")
    ax.set_title("เทียบยอดโอนจริงกับค่าพยากรณ์", fontweight="bold")
    ax.legend(fontsize=8.5, frameon=True)
    ax.grid(alpha=0.25)

    # ขวา: ค่าคลาดเคลื่อนรายใบ (Actual - Predicted)
    ax = axes[1]
    residuals = y_true - y_pred
    x_idx = np.arange(1, len(residuals) + 1)
    bar_colors = ["#38A169" if abs(v) <= 20 else "#DD6B20" for v in residuals]
    ax.bar(x_idx, residuals, color=bar_colors, edgecolor="#2D3748", linewidth=0.5)
    ax.axhline(0.0, color="#1A202C", linewidth=1.0)
    ax.set_xlabel("ลำดับสลิปในชุดทดสอบ (1..24)")
    ax.set_ylabel("ความคลาดเคลื่อน: จริง - พยากรณ์ (บาท)")
    ax.set_title("ความคลาดเคลื่อนรายใบ (เขียว = คลาดไม่เกิน 20 บ.)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_knn_vs_dt(cmp_df: pd.DataFrame, out_path: Path) -> None:
    """วาดกราฟแท่งเปรียบเทียบ Dummy vs KNN (ML_HW3) vs Decision Tree (ML_HW2)"""
    setup_thai_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.2))
    fig.suptitle(
        "เปรียบเทียบผล Dummy vs KNN (ML_HW3) vs Decision Tree (ML_HW2)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )

    tasks_order = ["bin", "behavior", "bank"]
    task_labels = ["1. ปกติ vs รวบยอด\n(Test 24)", "2. พฤติกรรมผู้โอน\n(4-Fold CV N=25)", "3. ธนาคารจากภาพ\n(Test 24)"]
    x = np.arange(len(tasks_order))
    w = 0.25

    for ax, metric_col, y_label, sub_title in (
        (axes[0], "accuracy", "Accuracy (0.00 - 1.00)", "เปรียบเทียบ Accuracy"),
        (axes[1], "f1_macro", "Macro F1-score (0.00 - 1.00)", "เปรียบเทียบ Macro F1-score"),
    ):
        def _vals(model_key: str) -> List[float]:
            return [float(cmp_df[(cmp_df["task"] == t) & (cmp_df["model_key"] == model_key)][metric_col].iloc[0]) for t in tasks_order]

        b1 = ax.bar(x - w, _vals("dummy"), w, label="Dummy (คลาสพบบ่อยสุด)", color="#CBD5E0", edgecolor="#4A5568")
        b2 = ax.bar(x, _vals("knn_tuned"), w, label="KNN (ML_HW3 Tuned)", color="#3182CE")
        b3 = ax.bar(x + w, _vals("dt_tuned"), w, label="Decision Tree (ML_HW2 Tuned)", color="#38A169")
        ax.set_xticks(x)
        ax.set_xticklabels(task_labels, fontsize=9.5)
        ax.set_ylim(0, 1.24)
        ax.set_ylabel(y_label)
        ax.set_title(sub_title, fontweight="bold")
        ax.legend(fontsize=8.2, loc="upper left", frameon=True)
        ax.grid(axis="y", alpha=0.25)
        for grp in (b1, b2, b3):
            for bar in grp:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", fontsize=8, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# ส่วนที่ 4: การทดสอบเพิ่มเติม (GroupKFold, แบ่งตามเวลา, LOOCV, สลิปที่ไม่มี QR)
# ==============================================================================
def run_extra_checks(
    best_bin_pipe: Pipeline,
    best_beh_pipe: Pipeline,
    best_bank_pipe: Pipeline,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[Dict[str, Any]]]:
    """ทดสอบความน่าเชื่อถือเพิ่มเติมโดยใส่ StandardScaler ไว้ใน Pipeline ทุก Fold"""
    rows: List[Dict[str, Any]] = []
    sgk5 = StratifiedGroupKFold(n_splits=5)

    # 1) โจทย์ 1 (bin): StratifiedGroupKFold + Chronological 80/20
    full_bin = pd.read_csv(CSV_DIR / "full_bin.csv", encoding="utf-8-sig")
    X_bin_raw = full_bin[BIN_FEATURES].copy()
    X_bin_raw["hour"] = full_bin["hour_raw"]
    y_bin_full = full_bin["y_bin"].to_numpy()
    groups_bin = full_bin["Student_ID"].to_numpy()
    bin_p = extract_knn_params(best_bin_pipe)

    for m_label, kp in (("baseline", {"n_neighbors": 5}), ("tuned", bin_p)):
        pipe = Pipeline(
            [
                ("imputer", _HourNightImputer(BIN_FEATURES)),
                ("scaler", StandardScaler()),
                ("knn", KNeighborsClassifier(**kp)),
            ]
        )
        acc = cross_val_score(pipe, X_bin_raw, y_bin_full, cv=sgk5, groups=groups_bin, scoring="accuracy", n_jobs=1)
        f1m = cross_val_score(pipe, X_bin_raw, y_bin_full, cv=sgk5, groups=groups_bin, scoring="f1_macro", n_jobs=1)
        rows.append(
            {
                "task": "bin",
                "check_name": "StratifiedGroupKFold (5-Fold แยกตามนักเรียน)",
                "model": m_label,
                "n_eval": int(len(full_bin)),
                "accuracy": round(float(acc.mean()), 4),
                "f1_macro": round(float(f1m.mean()), 4),
                "detail": "ป้องกันข้อมูลนักเรียนคนเดียวกันปนระหว่าง Train และ Test",
            }
        )

    dfc = full_bin.copy()
    dfc["dt_sort"] = pd.to_datetime(dfc["Date"])
    dfc = dfc.sort_values(["dt_sort", "Slip_No"]).reset_index(drop=True)
    cut = int(len(dfc) * 0.80)
    tr_c, te_c = dfc.iloc[:cut].copy(), dfc.iloc[cut:].copy()
    c_med = float(tr_c["hour_raw"].median())
    for part in (tr_c, te_c):
        part["hour"] = part["hour_raw"].fillna(c_med)
        part["is_night"] = ((part["hour"] >= 20.0) | (part["hour"] < 6.0)).astype(int)

    for m_label, kp in (("baseline", {"n_neighbors": 5}), ("tuned", bin_p)):
        pipe_c = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(**kp))])
        pipe_c.fit(tr_c[BIN_FEATURES], tr_c["y_bin"])
        pred_c = pipe_c.predict(te_c[BIN_FEATURES])
        rows.append(
            {
                "task": "bin",
                "check_name": "Chronological 80/20 Split (ทำนายช่วงท้ายภาคเรียน)",
                "model": m_label,
                "n_eval": int(len(te_c)),
                "accuracy": round(float(accuracy_score(te_c["y_bin"], pred_c)), 4),
                "f1_macro": round(float(f1_score(te_c["y_bin"], pred_c, average="macro", zero_division=0)), 4),
                "detail": f"ฝึกจาก {len(tr_c)} สลิปแรก ทดสอบ {len(te_c)} สลิปหลัง (รวบยอดจริง {int(te_c['y_bin'].sum())} ใบ)",
            }
        )

    # 2) โจทย์ 2 (behavior): LOOCV บน 25 คนที่จ่ายแล้ว
    full_beh = pd.read_csv(CSV_DIR / "full_behavior.csv", encoding="utf-8-sig")
    X_beh_full = full_beh[BEH_FEATURES]
    y_beh_full = full_beh["Cluster"].to_numpy()
    beh_p = extract_knn_params(best_beh_pipe)
    loo = LeaveOneOut()
    for m_label, kp in (("baseline", {"n_neighbors": 5}), ("tuned", beh_p)):
        pipe_l = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(**kp))])
        oof_l = cross_val_predict(pipe_l, X_beh_full, y_beh_full, cv=loo, n_jobs=1)
        rows.append(
            {
                "task": "behavior",
                "check_name": "Leave-One-Out CV (LOOCV, N=25 คน)",
                "model": m_label,
                "n_eval": int(len(full_beh)),
                "accuracy": round(float(accuracy_score(y_beh_full, oof_l)), 4),
                "f1_macro": round(float(f1_score(y_beh_full, oof_l, average="macro", zero_division=0)), 4),
                "detail": f"ทำนายถูก {int(np.sum(oof_l == y_beh_full))}/25 คน (+ เงื่อนไข C3 สำหรับเลขที่ 22)",
            }
        )

    # 3) โจทย์ 3 (bank): StratifiedGroupKFold, 5-Fold OOF, และสลิปที่ไม่มี QR Code (3 ใบ)
    full_bank = pd.read_csv(CSV_DIR / "full_bank.csv", encoding="utf-8-sig")
    X_bank_full = full_bank[BANK_FEATURES]
    y_bank_full = full_bank["Bank_Class"].to_numpy()
    groups_bank = full_bank["Student_ID"].to_numpy()
    bank_p = extract_knn_params(best_bank_pipe)

    for m_label, kp in (("baseline", {"n_neighbors": 5}), ("tuned", bank_p)):
        pipe_b = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(**kp))])
        acc = cross_val_score(pipe_b, X_bank_full, y_bank_full, cv=sgk5, groups=groups_bank, scoring="accuracy", n_jobs=1)
        f1m = cross_val_score(pipe_b, X_bank_full, y_bank_full, cv=sgk5, groups=groups_bank, scoring="f1_macro", n_jobs=1)
        rows.append(
            {
                "task": "bank",
                "check_name": "StratifiedGroupKFold (5-Fold แยกตามนักเรียน)",
                "model": m_label,
                "n_eval": int(len(full_bank)),
                "accuracy": round(float(acc.mean()), 4),
                "f1_macro": round(float(f1m.mean()), 4),
                "detail": "ป้องกันโมเดลจำสลิปของนักเรียนคนเดิมหรือธีมมือถือเฉพาะคน",
            }
        )

    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    pipe_oof = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(**bank_p))])
    oof_bank = cross_val_predict(pipe_oof, X_bank_full, y_bank_full, cv=cv5, n_jobs=1)
    rows.append(
        {
            "task": "bank",
            "check_name": "5-Fold Stratified CV Out-of-Fold (N=117)",
            "model": "tuned",
            "n_eval": int(len(full_bank)),
            "accuracy": round(float(accuracy_score(y_bank_full, oof_bank)), 4),
            "f1_macro": round(float(f1_score(y_bank_full, oof_bank, average="macro", zero_division=0)), 4),
            "detail": f"ทำนายถูก {int(np.sum(oof_bank == y_bank_full))}/117 ใบ (ประเมินทุกสลิปแบบ OOF)",
        }
    )

    bank_oof_errors: List[Dict[str, Any]] = []
    for idx in range(len(full_bank)):
        if oof_bank[idx] != y_bank_full[idx]:
            bank_oof_errors.append(
                {
                    "Slip_No": int(full_bank.loc[idx, "Slip_No"]),
                    "Bank": str(full_bank.loc[idx, "Bank"]),
                    "Actual_Class": str(y_bank_full[idx]),
                    "Predicted_Class": str(oof_bank[idx]),
                    "QR_Valid": bool(full_bank.loc[idx, "QR_Valid"]),
                }
            )

    qr_mask = full_bank["QR_Valid"].astype(bool)
    no_qr_df = full_bank[~qr_mask].copy().reset_index(drop=True)
    pipe_no_qr = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(**bank_p))])
    pipe_no_qr.fit(full_bank.loc[qr_mask, BANK_FEATURES], y_bank_full[qr_mask])
    pred_no_qr = pipe_no_qr.predict(no_qr_df[BANK_FEATURES])
    proba_no_qr = pipe_no_qr.predict_proba(no_qr_df[BANK_FEATURES])
    no_qr_classes = list(pipe_no_qr.classes_)

    no_qr_rows: List[Dict[str, Any]] = []
    for i, r in no_qr_df.iterrows():
        pcls = str(pred_no_qr[i])
        conf = float(proba_no_qr[i][no_qr_classes.index(pcls)])
        no_qr_rows.append(
            {
                "Slip_No": int(r["Slip_No"]),
                "Bank_Original": str(r["Bank"]),
                "Actual_Class": str(r["Bank_Class"]),
                "Predicted_Class": pcls,
                "Confidence": round(conf, 4),
                "Correct": bool(pcls == str(r["Bank_Class"])),
            }
        )
    no_qr_out_df = pd.DataFrame(no_qr_rows)
    no_qr_out_df.to_csv(CSV_DIR / "06_no_qr_holdout.csv", index=False, encoding="utf-8-sig")

    rows.append(
        {
            "task": "bank",
            "check_name": "No-QR Holdout Test (ฝึก 114 ใบที่มี QR -> ทดสอบ 3 ใบไร้ QR)",
            "model": "tuned",
            "n_eval": int(len(no_qr_out_df)),
            "accuracy": round(float(no_qr_out_df["Correct"].mean()), 4),
            "f1_macro": round(
                float(f1_score(no_qr_out_df["Actual_Class"], no_qr_out_df["Predicted_Class"], average="macro", zero_division=0)),
                4,
            ),
            "detail": f"ทายถูก {int(no_qr_out_df['Correct'].sum())}/{len(no_qr_out_df)} ใบที่ไม่มี QR Code",
        }
    )

    return pd.DataFrame(rows), no_qr_out_df, bank_oof_errors


# ==============================================================================
# ส่วนที่ 5: รันการประเมินครบทั้ง 4 โจทย์และบันทึกผลทั้งหมด
# ==============================================================================
def main() -> None:
    """จุดเริ่มต้นขั้นตอนที่ 6: ประเมินผลและเทียบ KNN (ML_HW3) กับ Decision Tree (ML_HW2)"""
    configure_console_utf8()
    ensure_dirs()

    required_models = (
        MODEL_DIR / "knn_base_bin.pkl",
        MODEL_DIR / "knn_base_behavior.pkl",
        MODEL_DIR / "knn_base_bank.pkl",
        MODEL_DIR / "knn_base_amount_reg.pkl",
        MODEL_DIR / "knn_best_bin.pkl",
        MODEL_DIR / "knn_best_behavior.pkl",
        MODEL_DIR / "knn_best_behavior_full.pkl",
        MODEL_DIR / "knn_best_bank.pkl",
        MODEL_DIR / "knn_best_amount_reg.pkl",
    )
    if any(not p.exists() for p in required_models):
        tune_model.main()

    compare_rows: List[Dict[str, Any]] = []
    report_rows: List[Dict[str, Any]] = []
    summary_payload: Dict[str, Any] = {"tasks": {}, "regression": {}, "robustness": [], "knn_vs_dt": []}

    # 1) โจทย์จำแนก bin และ bank (Holdout Test 24 แถว)
    for task_id, cm_filename, pred_filename in (
        ("bin", "06_confusion_matrix_bin.png", "06_predictions_bin.csv"),
        ("bank", "06_confusion_matrix_bank.png", "06_predictions_bank.csv"),
    ):
        spec = TASK_SPECS[task_id]
        X_train, X_test, y_train, y_test = prepare_data.load_task_splits(task_id)
        dummy_m = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
        base_m: Pipeline = joblib.load(MODEL_DIR / f"knn_base_{task_id}.pkl")
        best_m: Pipeline = joblib.load(MODEL_DIR / f"knn_best_{task_id}.pkl")

        y_true = y_test.to_numpy()
        pred_dummy = dummy_m.predict(X_test)
        pred_base = base_m.predict(X_test)
        pred_best = best_m.predict(X_test)

        m_dummy = compute_metrics(y_true, pred_dummy)
        m_base = compute_metrics(y_true, pred_base)
        m_best = compute_metrics(y_true, pred_best)
        tr_acc_base = float(accuracy_score(y_train, base_m.predict(X_train)))
        tr_acc_best = float(accuracy_score(y_train, best_m.predict(X_train)))
        bp = extract_knn_params(best_m)

        for label, tr_acc, m_dict, p_arr, param_str in (
            ("dummy", float(accuracy_score(y_train, dummy_m.predict(X_train))), m_dummy, pred_dummy, "most_frequent"),
            ("baseline", tr_acc_base, m_base, pred_base, "k=5, uniform, euclidean (scaled)"),
            ("tuned", tr_acc_best, m_best, pred_best, f"k={bp['n_neighbors']}, {bp['weights']}, {bp['metric']}"),
        ):
            compare_rows.append(
                {
                    "task": task_id,
                    "model": label,
                    "eval_scope": f"Holdout Test ({len(y_true)} rows)",
                    "n_eval": int(len(y_true)),
                    "params": param_str,
                    "train_accuracy": round(tr_acc, 4),
                    "accuracy": round(m_dict["accuracy"], 4),
                    "precision_macro": round(m_dict["precision_macro"], 4),
                    "recall_macro": round(m_dict["recall_macro"], 4),
                    "f1_macro": round(m_dict["f1_macro"], 4),
                    "precision_weighted": round(m_dict["precision_weighted"], 4),
                    "recall_weighted": round(m_dict["recall_weighted"], 4),
                    "f1_weighted": round(m_dict["f1_weighted"], 4),
                }
            )
            if label != "dummy":
                report_rows.extend(
                    per_class_report_rows(
                        task_id, label, f"Holdout Test ({len(y_true)})", y_true, p_arr, spec["class_values"], spec["class_names"]
                    )
                )

        te_meta = pd.read_csv(CSV_DIR / spec["test_file"], encoding="utf-8-sig")
        pred_df = te_meta[[c for c in ("Slip_No", "Student_ID", "Date", "Amount", "Bank") if c in te_meta.columns]].copy()
        pred_df["Actual"] = y_true
        pred_df["Pred_Dummy"] = pred_dummy
        pred_df["Pred_Baseline"] = pred_base
        pred_df["Pred_Tuned"] = pred_best
        pred_df["Correct_Tuned"] = pred_best == y_true
        pred_df.to_csv(CSV_DIR / pred_filename, index=False, encoding="utf-8-sig")

        plot_confusion_pair(
            y_true,
            pred_base,
            pred_best,
            spec["class_values"],
            spec["class_names"],
            PLOT_DIR / cm_filename,
            f"Confusion Matrix — {spec['title']}",
            m_base["accuracy"],
            m_best["accuracy"],
            m_base["f1_macro"],
            m_best["f1_macro"],
            tuned_label=f"Tuned KNN (k={bp['n_neighbors']}, {bp['weights']})",
        )
        summary_payload["tasks"][task_id] = {
            "eval_scope": f"Holdout Test ({len(y_true)} rows)",
            "dummy": {k: round(v, 4) for k, v in m_dummy.items()},
            "baseline": {**{k: round(v, 4) for k, v in m_base.items()}, "train_accuracy": round(tr_acc_base, 4), "params": {"n_neighbors": 5, "weights": "uniform", "metric": "euclidean"}},
            "tuned": {**{k: round(v, 4) for k, v in m_best.items()}, "train_accuracy": round(tr_acc_best, 4), "params": bp},
        }

    # 2) โจทย์ 2 (behavior): 4-Fold Stratified OOF (25 คนที่ชำระแล้ว)
    beh_spec = TASK_SPECS["behavior"]
    full_beh = pd.read_csv(CSV_DIR / "full_behavior.csv", encoding="utf-8-sig")
    X_beh_full = full_beh[BEH_FEATURES]
    y_beh_full = full_beh["Cluster"].to_numpy()
    _, X_beh_te, _, y_beh_te = prepare_data.load_task_splits("behavior")

    best_beh: Pipeline = joblib.load(MODEL_DIR / "knn_best_behavior.pkl")
    best_beh_full: Pipeline = joblib.load(MODEL_DIR / "knn_best_behavior_full.pkl")
    bp_beh = extract_knn_params(best_beh)
    base_beh_full = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(n_neighbors=5))]).fit(X_beh_full, y_beh_full)

    cv4 = StratifiedKFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE)
    oof_beh_dummy = cross_val_predict(DummyClassifier(strategy="most_frequent"), X_beh_full, y_beh_full, cv=cv4, n_jobs=1)
    oof_beh_base = cross_val_predict(Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(n_neighbors=5))]), X_beh_full, y_beh_full, cv=cv4, n_jobs=1)
    oof_beh_best = cross_val_predict(Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(**bp_beh))]), X_beh_full, y_beh_full, cv=cv4, n_jobs=1)

    m_beh_dummy = compute_metrics(y_beh_full, oof_beh_dummy)
    m_beh_base = compute_metrics(y_beh_full, oof_beh_base)
    m_beh_best = compute_metrics(y_beh_full, oof_beh_best)

    for label, tr_acc, m_dict, p_arr, param_str in (
        ("dummy", float(np.mean(y_beh_full == 0)), m_beh_dummy, oof_beh_dummy, "most_frequent"),
        ("baseline", float(accuracy_score(y_beh_full, base_beh_full.predict(X_beh_full))), m_beh_base, oof_beh_base, "k=5, uniform, euclidean (scaled)"),
        ("tuned", float(accuracy_score(y_beh_full, best_beh_full.predict(X_beh_full))), m_beh_best, oof_beh_best, f"k={bp_beh['n_neighbors']}, {bp_beh['weights']}, {bp_beh['metric']}"),
    ):
        compare_rows.append(
            {
                "task": "behavior",
                "model": label,
                "eval_scope": "4-Fold Stratified OOF (25 paid students)",
                "n_eval": int(len(y_beh_full)),
                "params": param_str,
                "train_accuracy": round(tr_acc, 4),
                "accuracy": round(m_dict["accuracy"], 4),
                "precision_macro": round(m_dict["precision_macro"], 4),
                "recall_macro": round(m_dict["recall_macro"], 4),
                "f1_macro": round(m_dict["f1_macro"], 4),
                "precision_weighted": round(m_dict["precision_weighted"], 4),
                "recall_weighted": round(m_dict["recall_weighted"], 4),
                "f1_weighted": round(m_dict["f1_weighted"], 4),
            }
        )
        if label != "dummy":
            report_rows.extend(
                per_class_report_rows(
                    "behavior", label, "4-Fold OOF (25 paid)", y_beh_full, p_arr, beh_spec["class_values"], beh_spec["class_names"]
                )
            )

    beh_pred_df = full_beh[["Student_ID", "Cluster_Label"]].copy()
    beh_pred_df["Actual_Cluster"] = y_beh_full
    beh_pred_df["OOF_Pred_Baseline"] = oof_beh_base
    beh_pred_df["OOF_Pred_Tuned"] = oof_beh_best
    beh_pred_df["Correct_Tuned"] = oof_beh_best == y_beh_full
    beh_pred_df.to_csv(CSV_DIR / "06_predictions_behavior_cv4.csv", index=False, encoding="utf-8-sig")

    plot_confusion_pair(
        y_beh_full,
        oof_beh_base,
        oof_beh_best,
        beh_spec["class_values"],
        ["C0", "C1", "C2"],
        PLOT_DIR / "06_confusion_matrix_behavior.png",
        "Confusion Matrix (4-Fold CV OOF, N=25) — กลุ่มพฤติกรรมผู้โอน",
        m_beh_base["accuracy"],
        m_beh_best["accuracy"],
        m_beh_base["f1_macro"],
        m_beh_best["f1_macro"],
        tuned_label=f"Tuned KNN (k={bp_beh['n_neighbors']}, {bp_beh['weights']})",
    )
    summary_payload["tasks"]["behavior"] = {
        "eval_scope": "4-Fold Stratified OOF (25 paid students) + C3 rule (ID 22)",
        "dummy": {k: round(v, 4) for k, v in m_beh_dummy.items()},
        "baseline": {**{k: round(v, 4) for k, v in m_beh_base.items()}, "params": {"n_neighbors": 5, "weights": "uniform", "metric": "euclidean"}},
        "tuned": {**{k: round(v, 4) for k, v in m_beh_best.items()}, "holdout_5_acc": round(float(accuracy_score(y_beh_te, best_beh.predict(X_beh_te))), 4), "params": bp_beh},
    }

    # 3) โจทย์ 4 (Regression): พยากรณ์ยอดโอน (Amount บาท)
    Xr_tr, Xr_te, yr_tr, yr_te = prepare_data.load_regression_splits()
    dummy_reg = DummyRegressor(strategy="mean").fit(Xr_tr, yr_tr)
    raw_reg = KNeighborsRegressor(n_neighbors=5).fit(Xr_tr, yr_tr)
    base_reg: Pipeline = joblib.load(MODEL_DIR / "knn_base_amount_reg.pkl")
    best_reg: Pipeline = joblib.load(MODEL_DIR / "knn_best_amount_reg.pkl")
    bp_reg = extract_knn_params(best_reg)

    reg_rows: List[Dict[str, Any]] = []
    yr_true = yr_te.to_numpy(dtype=float)
    for m_name, mdl, p_desc in (
        ("dummy_mean", dummy_reg, "mean"),
        ("unscaled_k5", raw_reg, "k=5, uniform, euclidean (unscaled)"),
        ("baseline_scaled_k5", base_reg, "k=5, uniform, euclidean (scaled)"),
        ("tuned_knn", best_reg, f"k={bp_reg['n_neighbors']}, {bp_reg['weights']}, {bp_reg['metric']} (scaled)"),
    ):
        yp = mdl.predict(Xr_te)
        reg_rows.append(
            {
                "eval_scope": f"Holdout Test ({len(yr_true)} rows)",
                "model": m_name,
                "params": p_desc,
                "n_eval": int(len(yr_true)),
                "rmse": round(float(root_mean_squared_error(yr_true, yp)), 4),
                "mae": round(float(mean_absolute_error(yr_true, yp)), 4),
                "r2": round(float(r2_score(yr_true, yp)), 4),
            }
        )

    # ทดสอบ Regression แบบแบ่งตามเวลา (Chronological 80/20: 92 ใบแรก -> 24 ใบหลัง)
    full_bin = pd.read_csv(CSV_DIR / "full_bin.csv", encoding="utf-8-sig")
    dfc = full_bin.copy()
    dfc["dt_sort"] = pd.to_datetime(dfc["Date"])
    dfc = dfc.sort_values(["dt_sort", "Slip_No"]).reset_index(drop=True)
    cut = int(len(dfc) * 0.80)
    tr_c, te_c = dfc.iloc[:cut].copy(), dfc.iloc[cut:].copy()
    c_med = float(tr_c["hour_raw"].median())
    for part in (tr_c, te_c):
        part["hour"] = part["hour_raw"].fillna(c_med)
        part["is_night"] = ((part["hour"] >= 20.0) | (part["hour"] < 6.0)).astype(int)

    for m_name, mdl, p_desc in (
        ("dummy_mean", DummyRegressor(strategy="mean"), "mean"),
        ("tuned_knn", Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsRegressor(**bp_reg))]), f"k={bp_reg['n_neighbors']}, {bp_reg['weights']}, {bp_reg['metric']}"),
    ):
        mdl.fit(tr_c[BIN_FEATURES], tr_c["Amount"])
        yp_c = mdl.predict(te_c[BIN_FEATURES])
        yt_c = te_c["Amount"].to_numpy(dtype=float)
        reg_rows.append(
            {
                "eval_scope": f"Chronological 80/20 ({len(yt_c)} latest slips)",
                "model": m_name,
                "params": p_desc,
                "n_eval": int(len(yt_c)),
                "rmse": round(float(root_mean_squared_error(yt_c, yp_c)), 4),
                "mae": round(float(mean_absolute_error(yt_c, yp_c)), 4),
                "r2": round(float(r2_score(yt_c, yp_c)), 4),
            }
        )

    reg_df = pd.DataFrame(reg_rows)
    reg_df.to_csv(CSV_DIR / "06_regression_summary.csv", index=False, encoding="utf-8-sig")
    best_yr_pred = best_reg.predict(Xr_te)
    te_bin_meta = pd.read_csv(CSV_DIR / "test_bin.csv", encoding="utf-8-sig")
    reg_pred_df = te_bin_meta[["Slip_No", "Student_ID", "Date", "Amount"]].copy()
    reg_pred_df["Pred_Dummy_Mean"] = np.round(dummy_reg.predict(Xr_te), 2)
    reg_pred_df["Pred_Tuned_KNN"] = np.round(best_yr_pred, 2)
    reg_pred_df["Error_Baht"] = np.round(reg_pred_df["Amount"] - reg_pred_df["Pred_Tuned_KNN"], 2)
    reg_pred_df.to_csv(CSV_DIR / "06_predictions_amount_reg.csv", index=False, encoding="utf-8-sig")

    tuned_reg_row = reg_df[(reg_df["eval_scope"].str.startswith("Holdout")) & (reg_df["model"] == "tuned_knn")].iloc[0]
    plot_regression_results(
        yr_true,
        best_yr_pred,
        float(tuned_reg_row["rmse"]),
        float(tuned_reg_row["mae"]),
        float(tuned_reg_row["r2"]),
        bp_reg["n_neighbors"],
        PLOT_DIR / "06_regression_actual_vs_pred.png",
    )
    summary_payload["regression"] = {
        "params": bp_reg,
        "holdout": reg_df[reg_df["eval_scope"].str.startswith("Holdout")].to_dict(orient="records"),
        "chronological": reg_df[reg_df["eval_scope"].str.startswith("Chronological")].to_dict(orient="records"),
    }

    # 4) บันทึกตารางสรุปผล ทดสอบเพิ่มเติม และเทียบ KNN (ML_HW3) vs Decision Tree (ML_HW2)
    compare_df = pd.DataFrame(compare_rows)
    compare_df.to_csv(CSV_DIR / "06_compare_models.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(report_rows).to_csv(CSV_DIR / "06_report_all.csv", index=False, encoding="utf-8-sig")

    best_bin_pipe: Pipeline = joblib.load(MODEL_DIR / "knn_best_bin.pkl")
    best_bank_pipe: Pipeline = joblib.load(MODEL_DIR / "knn_best_bank.pkl")
    robust_df, no_qr_df, bank_oof_errors = run_extra_checks(best_bin_pipe, best_beh, best_bank_pipe)
    robust_df.to_csv(CSV_DIR / "06_robustness_checks.csv", index=False, encoding="utf-8-sig")

    dt_scores = load_hw2_dt_scores()
    knn_vs_dt_rows: List[Dict[str, Any]] = []
    for task_id, scope_txt in (
        ("bin", "Holdout Test (24 ใบ)"),
        ("behavior", "4-Fold OOF (25 คนที่จ่ายแล้ว)"),
        ("bank", "Holdout Test (24 ใบ)"),
    ):
        t_dum = summary_payload["tasks"][task_id]["dummy"]
        t_knn = summary_payload["tasks"][task_id]["tuned"]
        t_dt = dt_scores[task_id]
        knn_vs_dt_rows.extend(
            [
                {
                    "task": task_id,
                    "eval_scope": scope_txt,
                    "model_key": "dummy",
                    "model_name": "Dummy (Most Frequent)",
                    "accuracy": round(t_dum["accuracy"], 4),
                    "precision_macro": round(t_dum["precision_macro"], 4),
                    "recall_macro": round(t_dum["recall_macro"], 4),
                    "f1_macro": round(t_dum["f1_macro"], 4),
                },
                {
                    "task": task_id,
                    "eval_scope": scope_txt,
                    "model_key": "knn_tuned",
                    "model_name": "KNN (ML_HW3 Tuned)",
                    "accuracy": round(t_knn["accuracy"], 4),
                    "precision_macro": round(t_knn["precision_macro"], 4),
                    "recall_macro": round(t_knn["recall_macro"], 4),
                    "f1_macro": round(t_knn["f1_macro"], 4),
                },
                {
                    "task": task_id,
                    "eval_scope": scope_txt,
                    "model_key": "dt_tuned",
                    "model_name": "Decision Tree (ML_HW2 Tuned)",
                    "accuracy": round(t_dt["accuracy"], 4),
                    "precision_macro": round(t_dt["precision_macro"], 4),
                    "recall_macro": round(t_dt["recall_macro"], 4),
                    "f1_macro": round(t_dt["f1_macro"], 4),
                },
            ]
        )

    cmp_knn_dt_df = pd.DataFrame(knn_vs_dt_rows)
    cmp_knn_dt_df.to_csv(CSV_DIR / "06_compare_knn_vs_dt.csv", index=False, encoding="utf-8-sig")
    plot_knn_vs_dt(cmp_knn_dt_df, PLOT_DIR / "06_compare_knn_vs_dt.png")

    summary_payload["robustness"] = robust_df.to_dict(orient="records")
    summary_payload["no_qr_holdout"] = no_qr_df.to_dict(orient="records")
    summary_payload["bank_oof_errors"] = bank_oof_errors
    summary_payload["knn_vs_dt"] = knn_vs_dt_rows
    summary_payload["hw2_dt_extra"] = dt_scores

    EVAL_SUMMARY_JSON.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== ขั้นตอนที่ 6: ประเมินผลและเทียบ KNN กับ Decision Tree (ML_HW2) ===")
    for _, r in cmp_knn_dt_df.iterrows():
        print(f"- [{r['task']:8s} | {r['model_name']:28s}] Acc={r['accuracy']:.4f}, F1(M)={r['f1_macro']:.4f}")
    print("ผลพยากรณ์ยอดโอน (Amount บาท):")
    for _, r in reg_df.iterrows():
        print(f"  * [{r['eval_scope']}] {r['model']:18s}: RMSE={r['rmse']:.2f} บ., MAE={r['mae']:.2f} บ., R2={r['r2']:.4f}")
    print("ผลการทดสอบเพิ่มเติม:")
    for _, r in robust_df.iterrows():
        print(f"  * [{r['task']} | {r['model']}] {r['check_name']}: Acc={r['accuracy']:.4f}, F1(M)={r['f1_macro']:.4f}")


if __name__ == "__main__":
    main()
