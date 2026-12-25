"""
ขั้นตอนที่ 4: ฝึกแบบจำลอง Decision Tree ค่าเริ่มต้น (Baseline Model)
สามารถรันไฟล์นี้เดี่ยว ๆ ได้ด้วยคำสั่ง: python src/train_model.py

หน้าที่หลัก:
1. ฝึก DecisionTreeClassifier ค่าเริ่มต้น (default parameters, random_state=42) ทั้ง 3 โจทย์
2. วัด Accuracy และ F1-score (Macro) บนทั้งชุด Train และ Test (สังเกตอาการ Overfitting)
   พร้อมประเมินแบบ 4-Fold Stratified Cross-Validation เพิ่มเติมสำหรับโจทย์ที่ 2 (N=25)
3. บันทึกตารางผลลัพธ์ (outputs/tables/04_*.csv), รูปโครงสร้างต้นไม้ (outputs/figures/04_*.png)
   และไฟล์โมเดล (outputs/models/dt_base_*.pkl)
"""

# ==============================================================================
# ส่วนที่ 1: นำเข้าไลบรารีและโหลดโมดูลเตรียมข้อมูล
# ==============================================================================
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree

# เพิ่มโฟลเดอร์ ML_HW2 เข้าสู่ sys.path เพื่อให้รันสคริปต์นี้โดยตรงได้
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import prepare_data
from src.config import (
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
# ส่วนที่ 2: ฟังก์ชันฝึก ประเมินผล และวาดรูปต้นไม้ Baseline
# ==============================================================================
def train_baseline_tree(X_train: pd.DataFrame, y_train: pd.Series) -> DecisionTreeClassifier:
    """สร้างและฝึก DecisionTreeClassifier ด้วยพารามิเตอร์เริ่มต้น (ไม่จำกัดความลึก)"""
    model = DecisionTreeClassifier(random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    return model


def evaluate_predictions(
    model: DecisionTreeClassifier, X: pd.DataFrame, y: pd.Series
) -> Dict[str, float]:
    """คำนวณค่า Accuracy และ Macro F1-score ของโมเดลบนชุดข้อมูลที่ระบุ"""
    y_pred = model.predict(X)
    return {
        "accuracy": float(accuracy_score(y, y_pred)),
        "f1_macro": float(f1_score(y, y_pred, average="macro", zero_division=0)),
    }


def save_baseline_tree_plot(
    model: DecisionTreeClassifier,
    feature_names: List[str],
    class_names: List[str],
    out_path: Path,
    title: str,
    max_depth: int = 4,
    figsize: tuple[int, int] = (22, 10),
) -> None:
    """วาดแผนภาพต้นไม้ตัดสินใจระดับบน (Top levels) เพื่อให้เห็นโครงสร้างการแตกกิ่งก่อนปรับจูน"""
    setup_thai_matplotlib()
    fig, ax = plt.subplots(figsize=figsize)
    plot_tree(
        model,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        max_depth=max_depth,
        fontsize=9,
        ax=ax,
    )
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# ส่วนที่ 3: รันการฝึก Baseline ครบทั้ง 3 โจทย์และบันทึกผลลัพธ์
# ==============================================================================
def main() -> None:
    """จุดเริ่มต้นขั้นตอนที่ 4: ฝึก Baseline Decision Tree ทั้ง 3 โจทย์"""
    configure_console_utf8()
    ensure_dirs()

    # หากยังไม่มีไฟล์แบ่ง Train/Test ให้รันขั้นตอนเตรียมข้อมูลอัตโนมัติ
    if not (CSV_DIR / "train_bin.csv").exists():
        prepare_data.main()

    result_rows: List[Dict[str, Any]] = []
    imp_rows: List[Dict[str, Any]] = []

    print("=== ขั้นตอนที่ 4: ฝึก Baseline Decision Tree (พารามิเตอร์เริ่มต้น) ===")
    for task_id in ("bin", "behavior", "bank"):
        spec = TASK_SPECS[task_id]
        X_train, X_test, y_train, y_test = prepare_data.load_task_splits(task_id)

        model = train_baseline_tree(X_train, y_train)
        tr_m = evaluate_predictions(model, X_train, y_train)
        te_m = evaluate_predictions(model, X_test, y_test)

        # สำหรับโจทย์ 2 (N=25) คำนวณ 4-Fold Stratified CV บนทั้ง 25 คนร่วมด้วย
        cv_acc_val = None
        cv_f1_val = None
        if task_id == "behavior":
            full_beh = pd.read_csv(CSV_DIR / "full_behavior.csv", encoding="utf-8-sig")
            X_full = full_beh[spec["features"]]
            y_full = full_beh[spec["target_col"]]
            cv4 = StratifiedKFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE)
            cv_acc_val = round(
                float(cross_val_score(DecisionTreeClassifier(random_state=RANDOM_STATE), X_full, y_full, cv=cv4, scoring="accuracy").mean()),
                4,
            )
            cv_f1_val = round(
                float(cross_val_score(DecisionTreeClassifier(random_state=RANDOM_STATE), X_full, y_full, cv=cv4, scoring="f1_macro").mean()),
                4,
            )

        # บันทึกโมเดล Baseline เป็น .pkl
        model_path = MODEL_DIR / f"dt_base_{task_id}.pkl"
        joblib.dump(model, model_path)

        row = {
            "task": task_id,
            "model": "baseline",
            "depth": int(model.get_depth()),
            "n_leaves": int(model.get_n_leaves()),
            "train_accuracy": round(tr_m["accuracy"], 4),
            "train_f1_macro": round(tr_m["f1_macro"], 4),
            "test_accuracy": round(te_m["accuracy"], 4),
            "test_f1_macro": round(te_m["f1_macro"], 4),
            "cv4_full_accuracy": cv_acc_val,
            "cv4_full_f1_macro": cv_f1_val,
        }
        result_rows.append(row)

        # เก็บค่าความสำคัญของฟีเจอร์ (Feature Importance)
        for feat_name, imp_val in sorted(
            zip(spec["features"], model.feature_importances_), key=lambda x: -x[1]
        ):
            imp_rows.append(
                {
                    "task": task_id,
                    "feature": feat_name,
                    "importance": round(float(imp_val), 6),
                }
            )

        extra = f" | 4-Fold CV Acc={cv_acc_val}" if cv_acc_val is not None else ""
        print(
            f"- [{task_id}] Depth={row['depth']}, Leaves={row['n_leaves']} | "
            f"Train Acc={row['train_accuracy']:.4f}, Test Acc={row['test_accuracy']:.4f}, "
            f"Test F1={row['test_f1_macro']:.4f}{extra}"
        )

        # วาดแผนภาพต้นไม้ Baseline สำหรับโจทย์หลัก (Binary และ Bank)
        if task_id == "bin":
            save_baseline_tree_plot(
                model,
                spec["features"],
                spec["class_names"],
                PLOT_DIR / "04_baseline_tree_bin.png",
                "โครงสร้าง Baseline Decision Tree — โจทย์ Binary (สูงสุด 4 ระดับแรก)",
                max_depth=4,
                figsize=(22, 10),
            )
        elif task_id == "bank":
            save_baseline_tree_plot(
                model,
                spec["features"],
                spec["class_names"],
                PLOT_DIR / "04_baseline_tree_bank.png",
                "โครงสร้าง Baseline Decision Tree — โจทย์จำแนกธนาคาร 5 คลาส (สูงสุด 4 ระดับแรก)",
                max_depth=4,
                figsize=(24, 11),
            )

    pd.DataFrame(result_rows).to_csv(CSV_DIR / "04_baseline_result.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(imp_rows).to_csv(
        CSV_DIR / "04_baseline_feature_importance.csv", index=False, encoding="utf-8-sig"
    )
    print("บันทึกผล Baseline CSV, กราฟ 04_*.png และ outputs/models/dt_base_*.pkl เรียบร้อย")


if __name__ == "__main__":
    main()
