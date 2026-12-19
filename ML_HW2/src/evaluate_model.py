"""
ขั้นตอนที่ 6: ประเมินผล เปรียบเทียบ Baseline vs Tuned และทดสอบเพิ่มเติม
สามารถรันไฟล์นี้เดี่ยว ๆ ได้ด้วยคำสั่ง: python src/evaluate_model.py

หน้าที่หลัก:
1. เปรียบเทียบผล Baseline กับ Tuned Model ทั้ง 3 โจทย์ (Accuracy, Precision, Recall, F1, Depth, Leaves)
2. สร้าง Confusion Matrix แบบคู่เทียบ (Baseline vs Tuned) และกราฟเปรียบเทียบผลทั้ง 3 โจทย์
3. ทดสอบเพิ่มเติมเพื่อเช็กความน่าเชื่อถือ:
   - โจทย์ 1: StratifiedGroupKFold (5-Fold แยกตามคน ไม่ให้สลิปของนักเรียนคนเดียวอยู่ทั้ง Train/Test)
             และ Chronological 80/20 Split (ฝึกจาก 92 ใบแรก ทดสอบ 24 ใบล่าสุด)
   - โจทย์ 2: 4-Fold Stratified CV Out-of-Fold + Leave-One-Out CV (LOOCV) บนนักเรียน 25 คน
   - โจทย์ 3: StratifiedGroupKFold (5-Fold แยกตามคน 117 ใบ) + ทดสอบสลิปไม่มี QR (ฝึก 114 ใบที่มี QR ทดสอบ 3 ใบที่ไม่มี QR)
4. ถอดกฎการตัดสินใจเป็นข้อความ (If-Else Rules) ลง outputs/tree_rules.txt และสรุป JSON ลง outputs/evaluation_summary.json
"""

# ==============================================================================
# ส่วนที่ 1: นำเข้าไลบรารีและโหลดโมดูลก่อนหน้า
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
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    LeaveOneOut,
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text

# เพิ่มโฟลเดอร์ ML_HW2 เข้าสู่ sys.path เพื่อให้รันสคริปต์นี้โดยตรงได้
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import prepare_data, tune_model
from src.config import (
    BANK_CLASSES,
    BANK_FEATURES,
    BEH_CLASS_NAMES,
    BEH_FEATURES,
    BIN_CLASS_NAMES,
    BIN_FEATURES,
    CSV_DIR,
    EVAL_SUMMARY_JSON,
    MODEL_DIR,
    PLOT_DIR,
    RANDOM_STATE,
    TASK_SPECS,
    TREE_RULES_TXT,
    configure_console_utf8,
    ensure_dirs,
    setup_thai_matplotlib,
)


# ==============================================================================
# ส่วนที่ 2: ตัวช่วยแทนค่าว่างแบบไม่มี Data Leakage และฟังก์ชันคำนวณตัวชี้วัด
# ==============================================================================
class _HourNightImputer(BaseEstimator, TransformerMixin):
    """แทนค่าว่างของ hour ด้วยค่า Median ของชุด Train ในแต่ละ Fold แล้วอัปเดต is_night ใหม่"""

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
    """คำนวณ Accuracy, Precision, Recall และ F1-score ทั้งแบบ Macro และ Weighted"""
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
    """สร้างตารางตัวชี้วัดรายคลาส (Precision, Recall, F1, Support)"""
    prec = precision_score(y_true, y_pred, labels=class_values, average=None, zero_division=0)
    rec = recall_score(y_true, y_pred, labels=class_values, average=None, zero_division=0)
    f1 = f1_score(y_true, y_pred, labels=class_values, average=None, zero_division=0)
    rows: List[Dict[str, Any]] = []
    for idx, (cval, cname) in enumerate(zip(class_values, class_names)):
        support = int(np.sum(y_true == cval))
        rows.append(
            {
                "task": task_id,
                "model": model_name,
                "eval_scope": eval_scope,
                "class_name": cname,
                "precision": round(float(prec[idx]), 4),
                "recall": round(float(rec[idx]), 4),
                "f1_score": round(float(f1[idx]), 4),
                "support": support,
            }
        )
    return rows


def extract_tree_hyperparams(model: DecisionTreeClassifier) -> Dict[str, Any]:
    """ดึงไฮเปอร์พารามิเตอร์หลักของ DecisionTreeClassifier เพื่อนำไปฝึกซ้ำใน CV/Holdout"""
    return {
        "criterion": model.criterion,
        "max_depth": model.max_depth,
        "min_samples_leaf": model.min_samples_leaf,
        "min_samples_split": model.min_samples_split,
        "random_state": RANDOM_STATE,
    }


# ==============================================================================
# ส่วนที่ 3: ฟังก์ชันวาด Confusion Matrix และกราฟเปรียบเทียบโมเดลทั้งหมด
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
) -> None:
    """วาด Confusion Matrix เปรียบเทียบระหว่าง Baseline กับ Tuned แบบคู่ซ้าย-ขวา"""
    setup_thai_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.2))
    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=1.02)

    panels = [
        (axes[0], pred_base, f"Baseline (Default)\nAcc={acc_base:.3f} | Macro F1={f1_base:.3f}", "Blues"),
        (axes[1], pred_tuned, f"Tuned (GridSearchCV)\nAcc={acc_tuned:.3f} | Macro F1={f1_tuned:.3f}", "Greens"),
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


def plot_model_comparison(compare_df: pd.DataFrame, out_path: Path) -> None:
    """วาดกราฟสรุปเปรียบเทียบ Accuracy, Macro F1 และขนาดต้นไม้ (Leaves) ทั้ง 3 โจทย์"""
    setup_thai_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))
    fig.suptitle(
        "เปรียบเทียบผลและขนาดต้นไม้: Baseline vs Tuned Decision Tree",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )

    tasks_order = ["bin", "behavior", "bank"]
    task_labels = [
        "1. ปกติ vs รวบยอด\n(Test 24)",
        "2. พฤติกรรมผู้โอน\n(4-Fold CV N=25)",
        "3. ธนาคารจากภาพ\n(Test 24)",
    ]

    def _get_vals(model_name: str, col: str) -> List[float]:
        return [
            float(compare_df.loc[(compare_df["task"] == t) & (compare_df["model"] == model_name), col].iloc[0])
            for t in tasks_order
        ]

    # ซ้าย: Accuracy และ Macro F1
    ax = axes[0]
    x = np.arange(len(tasks_order))
    w = 0.20
    b1 = ax.bar(x - 1.5 * w, _get_vals("baseline", "accuracy"), w, label="Baseline Acc", color="#90CDF4")
    b2 = ax.bar(x - 0.5 * w, _get_vals("tuned", "accuracy"), w, label="Tuned Acc", color="#2B6CB0")
    b3 = ax.bar(x + 0.5 * w, _get_vals("baseline", "f1_macro"), w, label="Baseline F1-macro", color="#FBD38D")
    b4 = ax.bar(x + 1.5 * w, _get_vals("tuned", "f1_macro"), w, label="Tuned F1-macro", color="#DD6B20")
    ax.set_xticks(x)
    ax.set_xticklabels(task_labels, fontsize=9.5)
    ax.set_ylim(0, 1.26)
    ax.set_ylabel("คะแนน (0.00 - 1.00)")
    ax.set_title("เปรียบเทียบ Accuracy และ F1-score (Macro)", fontweight="bold")
    ax.legend(ncol=2, fontsize=8.5, loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.25)
    for bar_group in (b1, b2, b3, b4):
        for b in bar_group:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", fontsize=7.8, fontweight="bold")

    # ขวา: จำนวนใบ (n_leaves) สะท้อนความซับซ้อนและการลด Overfitting
    ax = axes[1]
    w2 = 0.34
    lb = ax.bar(x - w2 / 2, _get_vals("baseline", "n_leaves"), w2, label="Baseline (จำนวนใบ)", color="#CBD5E0", edgecolor="#4A5568")
    lt = ax.bar(x + w2 / 2, _get_vals("tuned", "n_leaves"), w2, label="Tuned (จำนวนใบ)", color="#38A169")
    ax.set_xticks(x)
    ax.set_xticklabels(task_labels, fontsize=9.5)
    ax.set_ylim(0, max(_get_vals("baseline", "n_leaves")) * 1.25)
    ax.set_ylabel("จำนวนใบของต้นไม้ (Leaves)")
    ax.set_title("ความซับซ้อนของต้นไม้ (ยิ่งน้อยยิ่งเข้าใจง่าย/ลด Overfit)", fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    for bar_group in (lb, lt):
        for b in bar_group:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.35, f"{int(h)}", ha="center", fontsize=9.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# ส่วนที่ 4: การทดสอบความทนทานเพิ่มเติม (GroupKFold, Chrono, LOOCV, No-QR Holdout)
# ==============================================================================
def run_robustness_checks(
    best_bin_model: DecisionTreeClassifier,
    best_beh_model: DecisionTreeClassifier,
    best_bank_model: DecisionTreeClassifier,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[Dict[str, Any]]]:
    """รันการทดสอบความทนทานทุกแบบเพื่อป้องกัน Data Leakage และพิสูจน์การใช้งานจริง"""
    rows: List[Dict[str, Any]] = []

    # 1) โจทย์ Binary: StratifiedGroupKFold (5-Fold แยกตาม Student_ID) และ Chronological 80/20
    full_bin = pd.read_csv(CSV_DIR / "full_bin.csv", encoding="utf-8-sig")
    X_bin_raw = full_bin[BIN_FEATURES].copy()
    X_bin_raw["hour"] = full_bin["hour_raw"]
    y_bin_full = full_bin["y_bin"].to_numpy()
    groups_bin = full_bin["Student_ID"].to_numpy()

    best_bin_params = extract_tree_hyperparams(best_bin_model)
    sgk5 = StratifiedGroupKFold(n_splits=5)

    for m_label, clf in [
        ("baseline", DecisionTreeClassifier(random_state=RANDOM_STATE)),
        ("tuned", DecisionTreeClassifier(**best_bin_params)),
    ]:
        pipe = Pipeline([("imputer", _HourNightImputer(BIN_FEATURES)), ("dt", clf)])
        sgk_acc = cross_val_score(pipe, X_bin_raw, y_bin_full, cv=sgk5, groups=groups_bin, scoring="accuracy", n_jobs=1)
        sgk_f1 = cross_val_score(pipe, X_bin_raw, y_bin_full, cv=sgk5, groups=groups_bin, scoring="f1_macro", n_jobs=1)
        rows.append(
            {
                "task": "bin",
                "check_name": "StratifiedGroupKFold (5-Fold แยกตามนักเรียน)",
                "model": m_label,
                "n_eval": int(len(full_bin)),
                "accuracy": round(float(sgk_acc.mean()), 4),
                "f1_macro": round(float(sgk_f1.mean()), 4),
                "detail": "ป้องกันข้อมูลนักเรียนคนเดียวกันปนระหว่าง Train และ Test",
            }
        )

    # Chronological 80/20 Split (92 ใบแรก -> ทดสอบ 24 ใบล่าสุด)
    dfc = full_bin.copy()
    dfc["dt_sort"] = pd.to_datetime(dfc["Date"])
    dfc = dfc.sort_values(["dt_sort", "Slip_No"]).reset_index(drop=True)
    cut = int(len(dfc) * 0.80)
    tr_c = dfc.iloc[:cut].copy()
    te_c = dfc.iloc[cut:].copy()
    c_med = float(tr_c["hour_raw"].median())
    for p in (tr_c, te_c):
        p["hour"] = p["hour_raw"].fillna(c_med)
        p["is_night"] = ((p["hour"] >= 20.0) | (p["hour"] < 6.0)).astype(int)

    for m_label, params in [
        ("baseline", {"random_state": RANDOM_STATE}),
        ("tuned", best_bin_params),
    ]:
        clf_c = DecisionTreeClassifier(**params).fit(tr_c[BIN_FEATURES], tr_c["y_bin"])
        pred_c = clf_c.predict(te_c[BIN_FEATURES])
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

    # 2) โจทย์ Behavior: Leave-One-Out CV (LOOCV) บนนักเรียน 25 คน
    full_beh = pd.read_csv(CSV_DIR / "full_behavior.csv", encoding="utf-8-sig")
    X_beh_full = full_beh[BEH_FEATURES]
    y_beh_full = full_beh["Cluster"].to_numpy()
    best_beh_params = extract_tree_hyperparams(best_beh_model)
    loo = LeaveOneOut()
    for m_label, params in [
        ("baseline", {"random_state": RANDOM_STATE}),
        ("tuned", best_beh_params),
    ]:
        loo_acc = cross_val_score(DecisionTreeClassifier(**params), X_beh_full, y_beh_full, cv=loo, scoring="accuracy", n_jobs=1)
        oof_loo = cross_val_predict(DecisionTreeClassifier(**params), X_beh_full, y_beh_full, cv=loo, n_jobs=1)
        rows.append(
            {
                "task": "behavior",
                "check_name": "Leave-One-Out CV (LOOCV, N=25 คน)",
                "model": m_label,
                "n_eval": int(len(full_beh)),
                "accuracy": round(float(loo_acc.mean()), 4),
                "f1_macro": round(float(f1_score(y_beh_full, oof_loo, average="macro", zero_division=0)), 4),
                "detail": f"ทำนายถูก {int(np.sum(oof_loo == y_beh_full))}/25 คน (+ กฎ C3 สำหรับเลขที่ 22)",
            }
        )

    # 3) โจทย์ Bank: StratifiedGroupKFold (5-Fold), 5-Fold OOF error check, และ No-QR Holdout
    full_bank = pd.read_csv(CSV_DIR / "full_bank.csv", encoding="utf-8-sig")
    X_bank_full = full_bank[BANK_FEATURES]
    y_bank_full = full_bank["Bank_Class"].to_numpy()
    groups_bank = full_bank["Student_ID"].to_numpy()
    best_bank_params = extract_tree_hyperparams(best_bank_model)

    for m_label, params in [
        ("baseline", {"random_state": RANDOM_STATE}),
        ("tuned", best_bank_params),
    ]:
        sgk_acc = cross_val_score(DecisionTreeClassifier(**params), X_bank_full, y_bank_full, cv=sgk5, groups=groups_bank, scoring="accuracy", n_jobs=1)
        sgk_f1 = cross_val_score(DecisionTreeClassifier(**params), X_bank_full, y_bank_full, cv=sgk5, groups=groups_bank, scoring="f1_macro", n_jobs=1)
        rows.append(
            {
                "task": "bank",
                "check_name": "StratifiedGroupKFold (5-Fold แยกตามนักเรียน)",
                "model": m_label,
                "n_eval": int(len(full_bank)),
                "accuracy": round(float(sgk_acc.mean()), 4),
                "f1_macro": round(float(sgk_f1.mean()), 4),
                "detail": "ป้องกันโมเดลจำสลิปของนักเรียนคนเดิมหรือธีมมือถือเฉพาะคน",
            }
        )

    # ตรวจสอบความผิดพลาด 5-Fold Stratified OOF เพื่อดูรายการที่ทายพลาด (เช่น Slip_No=91)
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof_bank = cross_val_predict(DecisionTreeClassifier(**best_bank_params), X_bank_full, y_bank_full, cv=cv5, n_jobs=1)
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

    misclassified_bank: List[Dict[str, Any]] = []
    for idx in range(len(full_bank)):
        if oof_bank[idx] != y_bank_full[idx]:
            misclassified_bank.append(
                {
                    "Slip_No": int(full_bank.loc[idx, "Slip_No"]),
                    "Bank": str(full_bank.loc[idx, "Bank"]),
                    "Actual_Class": str(y_bank_full[idx]),
                    "Predicted_Class": str(oof_bank[idx]),
                    "QR_Valid": bool(full_bank.loc[idx, "QR_Valid"]),
                }
            )

    # No-QR Holdout: ฝึกเฉพาะสลิปที่มี QR (114 ใบ) แล้วทดสอบสลิปที่ไม่มี QR (3 ใบ)
    qr_mask = full_bank["QR_Valid"].astype(bool)
    no_qr_df = full_bank[~qr_mask].copy().reset_index(drop=True)
    clf_no_qr = DecisionTreeClassifier(**best_bank_params).fit(full_bank.loc[qr_mask, BANK_FEATURES], y_bank_full[qr_mask])
    pred_no_qr = clf_no_qr.predict(no_qr_df[BANK_FEATURES])
    proba_no_qr = clf_no_qr.predict_proba(no_qr_df[BANK_FEATURES])
    no_qr_classes = list(clf_no_qr.classes_)

    no_qr_out_rows: List[Dict[str, Any]] = []
    for i, r in no_qr_df.iterrows():
        pred_cls = str(pred_no_qr[i])
        conf = float(proba_no_qr[i][no_qr_classes.index(pred_cls)])
        no_qr_out_rows.append(
            {
                "Slip_No": int(r["Slip_No"]),
                "Bank_Original": str(r["Bank"]),
                "Actual_Class": str(r["Bank_Class"]),
                "Predicted_Class": pred_cls,
                "Confidence": round(conf, 4),
                "Correct": bool(pred_cls == str(r["Bank_Class"])),
            }
        )
    no_qr_out_df = pd.DataFrame(no_qr_out_rows)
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

    return pd.DataFrame(rows), no_qr_out_df, misclassified_bank


# ==============================================================================
# ส่วนที่ 5: รันการประเมินผลครบวงจรและบันทึกไฟล์ CSV / PNG / TXT / JSON
# ==============================================================================
def main() -> None:
    """จุดเริ่มต้นขั้นตอนที่ 6: ประเมินและเปรียบเทียบ Baseline vs Tuned ครบทั้ง 3 โจทย์"""
    configure_console_utf8()
    ensure_dirs()

    required_models = (
        MODEL_DIR / "dt_base_bin.pkl",
        MODEL_DIR / "dt_base_behavior.pkl",
        MODEL_DIR / "dt_base_bank.pkl",
        MODEL_DIR / "dt_best_bin.pkl",
        MODEL_DIR / "dt_best_behavior.pkl",
        MODEL_DIR / "dt_best_behavior_full.pkl",
        MODEL_DIR / "dt_best_bank.pkl",
    )
    if any(not p.exists() for p in required_models):
        tune_model.main()

    compare_rows: List[Dict[str, Any]] = []
    report_rows: List[Dict[str, Any]] = []
    summary_payload: Dict[str, Any] = {"tasks": {}, "robustness": {}, "bank_oof_errors": []}

    # 1) โจทย์ 1 (bin) และ โจทย์ 3 (bank): ประเมินบน Holdout Test 80/20
    for task_id, cm_filename, pred_filename in [
        ("bin", "06_confusion_matrix_bin.png", "06_predictions_bin.csv"),
        ("bank", "06_confusion_matrix_bank.png", "06_predictions_bank.csv"),
    ]:
        spec = TASK_SPECS[task_id]
        X_train, X_test, y_train, y_test = prepare_data.load_task_splits(task_id)
        base_m: DecisionTreeClassifier = joblib.load(MODEL_DIR / f"dt_base_{task_id}.pkl")
        best_m: DecisionTreeClassifier = joblib.load(MODEL_DIR / f"dt_best_{task_id}.pkl")

        y_true = y_test.to_numpy()
        pred_base = base_m.predict(X_test)
        pred_best = best_m.predict(X_test)
        tr_acc_base = float(accuracy_score(y_train, base_m.predict(X_train)))
        tr_acc_best = float(accuracy_score(y_train, best_m.predict(X_train)))

        m_base = compute_metrics(y_true, pred_base)
        m_best = compute_metrics(y_true, pred_best)

        for model_label, mdl, tr_acc, m_dict, pred_arr in [
            ("baseline", base_m, tr_acc_base, m_base, pred_base),
            ("tuned", best_m, tr_acc_best, m_best, pred_best),
        ]:
            compare_rows.append(
                {
                    "task": task_id,
                    "model": model_label,
                    "eval_scope": f"Holdout Test ({len(y_true)} rows)",
                    "n_eval": int(len(y_true)),
                    "depth": int(mdl.get_depth()),
                    "n_leaves": int(mdl.get_n_leaves()),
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
            report_rows.extend(
                per_class_report_rows(
                    task_id,
                    model_label,
                    f"Holdout Test ({len(y_true)})",
                    y_true,
                    pred_arr,
                    spec["class_values"],
                    spec["class_names"],
                )
            )

        # บันทึกตารางผลทำนายรายแถวบนชุด Test
        te_meta = pd.read_csv(CSV_DIR / spec["test_file"], encoding="utf-8-sig")
        pred_df = te_meta[[c for c in ("Slip_No", "Student_ID", "Date", "Amount", "Bank") if c in te_meta.columns]].copy()
        pred_df["Actual"] = y_true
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
        )
        summary_payload["tasks"][task_id] = {
            "eval_scope": f"Holdout Test ({len(y_true)} rows)",
            "baseline": {**{k: round(v, 4) for k, v in m_base.items()}, "train_accuracy": round(tr_acc_base, 4), "depth": int(base_m.get_depth()), "n_leaves": int(base_m.get_n_leaves())},
            "tuned": {**{k: round(v, 4) for k, v in m_best.items()}, "train_accuracy": round(tr_acc_best, 4), "depth": int(best_m.get_depth()), "n_leaves": int(best_m.get_n_leaves()), "params": extract_tree_hyperparams(best_m)},
        }

    # 2) โจทย์ 2 (behavior): ประเมินหลักด้วย 4-Fold Stratified OOF บนทั้ง 25 คน (และบันทึก Holdout 20/5 ไว้ใน JSON)
    beh_spec = TASK_SPECS["behavior"]
    full_beh = pd.read_csv(CSV_DIR / "full_behavior.csv", encoding="utf-8-sig")
    X_beh_full = full_beh[BEH_FEATURES]
    y_beh_full = full_beh["Cluster"].to_numpy()
    X_beh_tr, X_beh_te, y_beh_tr, y_beh_te = prepare_data.load_task_splits("behavior")

    base_beh: DecisionTreeClassifier = joblib.load(MODEL_DIR / "dt_base_behavior.pkl")
    best_beh: DecisionTreeClassifier = joblib.load(MODEL_DIR / "dt_best_behavior.pkl")
    best_beh_full: DecisionTreeClassifier = joblib.load(MODEL_DIR / "dt_best_behavior_full.pkl")
    best_beh_params = extract_tree_hyperparams(best_beh)

    cv4 = StratifiedKFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE)
    oof_beh_base = cross_val_predict(DecisionTreeClassifier(random_state=RANDOM_STATE), X_beh_full, y_beh_full, cv=cv4, n_jobs=1)
    oof_beh_best = cross_val_predict(DecisionTreeClassifier(**best_beh_params), X_beh_full, y_beh_full, cv=cv4, n_jobs=1)

    m_beh_base = compute_metrics(y_beh_full, oof_beh_base)
    m_beh_best = compute_metrics(y_beh_full, oof_beh_best)
    full_base_beh = DecisionTreeClassifier(random_state=RANDOM_STATE).fit(X_beh_full, y_beh_full)

    for model_label, mdl_ref, m_dict, pred_arr in [
        ("baseline", full_base_beh, m_beh_base, oof_beh_base),
        ("tuned", best_beh_full, m_beh_best, oof_beh_best),
    ]:
        tr_acc_full = float(accuracy_score(y_beh_full, mdl_ref.predict(X_beh_full)))
        compare_rows.append(
            {
                "task": "behavior",
                "model": model_label,
                "eval_scope": "4-Fold Stratified OOF (25 paid students)",
                "n_eval": int(len(y_beh_full)),
                "depth": int(mdl_ref.get_depth()),
                "n_leaves": int(mdl_ref.get_n_leaves()),
                "train_accuracy": round(tr_acc_full, 4),
                "accuracy": round(m_dict["accuracy"], 4),
                "precision_macro": round(m_dict["precision_macro"], 4),
                "recall_macro": round(m_dict["recall_macro"], 4),
                "f1_macro": round(m_dict["f1_macro"], 4),
                "precision_weighted": round(m_dict["precision_weighted"], 4),
                "recall_weighted": round(m_dict["recall_weighted"], 4),
                "f1_weighted": round(m_dict["f1_weighted"], 4),
            }
        )
        report_rows.extend(
            per_class_report_rows(
                "behavior",
                model_label,
                "4-Fold OOF (25 paid)",
                y_beh_full,
                pred_arr,
                beh_spec["class_values"],
                beh_spec["class_names"],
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
    )

    holdout_beh_base = compute_metrics(y_beh_te.to_numpy(), base_beh.predict(X_beh_te))
    holdout_beh_best = compute_metrics(y_beh_te.to_numpy(), best_beh.predict(X_beh_te))
    summary_payload["tasks"]["behavior"] = {
        "eval_scope": "4-Fold Stratified OOF (25 paid students) + C3 rule (ID 22)",
        "baseline": {**{k: round(v, 4) for k, v in m_beh_base.items()}, "depth": int(full_base_beh.get_depth()), "n_leaves": int(full_base_beh.get_n_leaves()), "holdout_5_acc": round(holdout_beh_base["accuracy"], 4)},
        "tuned": {**{k: round(v, 4) for k, v in m_beh_best.items()}, "depth": int(best_beh_full.get_depth()), "n_leaves": int(best_beh_full.get_n_leaves()), "holdout_5_acc": round(holdout_beh_best["accuracy"], 4), "params": best_beh_params},
    }

    # 3) บันทึกตารางเปรียบเทียบ กราฟสรุป ผลความทนทาน และกฎ If-Else
    compare_df = pd.DataFrame(compare_rows)
    compare_df.to_csv(CSV_DIR / "06_compare_models.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(report_rows).to_csv(CSV_DIR / "06_report_all.csv", index=False, encoding="utf-8-sig")
    plot_model_comparison(compare_df, PLOT_DIR / "06_compare_models.png")

    best_bin = joblib.load(MODEL_DIR / "dt_best_bin.pkl")
    best_bank = joblib.load(MODEL_DIR / "dt_best_bank.pkl")
    robust_df, no_qr_df, bank_oof_errors = run_robustness_checks(best_bin, best_beh, best_bank)
    robust_df.to_csv(CSV_DIR / "06_robustness_checks.csv", index=False, encoding="utf-8-sig")

    # ถอดกฎการตัดสินใจเป็นข้อความ (If-Else Rules) สำหรับอ่านอธิบายในรายงาน
    rules_text = "\n".join(
        [
            "=== กฎการตัดสินใจ 1: รูปแบบการโอน (ปกติ 40 บ. = 0, รวบยอด >40 บ. = 1) ===",
            export_text(best_bin, feature_names=BIN_FEATURES),
            "=== กฎการตัดสินใจ 2: กลุ่มพฤติกรรมผู้โอน (อิงผลจาก ML_HW1) ===",
            "เงื่อนไขเพิ่มเติม: IF payment_count == 0 THEN class C3 (ยังไม่ชำระ/ค้างติดตาม: Student_ID 22)",
            "ELSE (25 คนที่ชำระแล้ว):",
            export_text(best_beh_full, feature_names=BEH_FEATURES),
            "=== กฎการตัดสินใจ 3: ธนาคารจากสีภาพสลิป ===",
            export_text(best_bank, feature_names=BANK_FEATURES),
        ]
    )
    TREE_RULES_TXT.write_text(rules_text, encoding="utf-8")

    summary_payload["robustness"] = robust_df.to_dict(orient="records")
    summary_payload["no_qr_holdout"] = no_qr_df.to_dict(orient="records")
    summary_payload["bank_oof_errors"] = bank_oof_errors
    EVAL_SUMMARY_JSON.write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=== ขั้นตอนที่ 6: ประเมินผลและทดสอบเพิ่มเติม ===")
    for _, r in compare_df.iterrows():
        print(
            f"- [{r['task']} | {r['model']}] Depth={int(r['depth'])}, Leaves={int(r['n_leaves'])} | "
            f"Acc={r['accuracy']:.4f}, Prec(M)={r['precision_macro']:.4f}, "
            f"Rec(M)={r['recall_macro']:.4f}, F1(M)={r['f1_macro']:.4f}"
        )
    print("ผลการทดสอบเพิ่มเติม:")
    for _, r in robust_df.iterrows():
        print(f"  * [{r['task']} | {r['model']}] {r['check_name']}: Acc={r['accuracy']:.4f}, F1(M)={r['f1_macro']:.4f}")


if __name__ == "__main__":
    main()
