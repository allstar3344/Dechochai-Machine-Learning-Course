"""
ขั้นตอนที่ 5: ปรับค่าพารามิเตอร์ของ Decision Tree ด้วย GridSearchCV
สามารถรันไฟล์นี้เดี่ยว ๆ ได้ด้วยคำสั่ง: python src/tune_model.py

หน้าที่หลัก:
1. ค้นหาชุดพารามิเตอร์ที่เหมาะสมที่สุด (criterion, max_depth, min_samples_leaf, min_samples_split)
   ด้วย GridSearchCV (StratifiedKFold) สำหรับทั้ง 3 โจทย์ โดยใช้คะแนน F1-score (Macro) เป็นเกณฑ์หลัก
2. สร้างกราฟ Depth Curve (Accuracy/F1 บนชุด Train เทียบกับ CV) เพื่อวิเคราะห์จุดสมดุลป้องกัน Overfitting
3. บันทึกตารางผลจูน (outputs/tables/05_*.csv), รูปกราฟและรูปต้นไม้ที่ดีที่สุด (outputs/figures/05_*.png)
   และโมเดลที่ดีที่สุด (outputs/models/dt_best_*.pkl)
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
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier, plot_tree

# เพิ่มโฟลเดอร์ ML_HW2 เข้าสู่ sys.path เพื่อให้รันสคริปต์นี้โดยตรงได้
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import prepare_data, train_model
from src.config import (
    BEH_CLASS_NAMES,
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
# ส่วนที่ 2: กำหนดช่วงพารามิเตอร์และรัน GridSearchCV ของแต่ละโจทย์
# ==============================================================================
PARAM_GRIDS: Dict[str, Dict[str, List[Any]]] = {
    "bin": {
        "criterion": ["gini", "entropy"],
        "max_depth": [1, 2, 3, 4, 5, 6, None],
        "min_samples_leaf": [1, 2, 3, 5, 8],
        "min_samples_split": [2, 4, 6, 10],
    },
    "behavior": {
        "criterion": ["gini", "entropy"],
        "max_depth": [1, 2, 3, 4, None],
        "min_samples_leaf": [1, 2, 3],
        "min_samples_split": [2, 3, 4],
    },
    "bank": {
        "criterion": ["gini", "entropy"],
        "max_depth": [2, 3, 4, 5, 6, 8, None],
        "min_samples_leaf": [1, 2, 3, 5],
        "min_samples_split": [2, 4, 6, 10],
    },
}


def run_grid_search_for_task(
    task_id: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int,
) -> GridSearchCV:
    """รัน GridSearchCV เพื่อหาชุดพารามิเตอร์ที่ดีที่สุดของ Decision Tree ด้วย StratifiedKFold"""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    gs = GridSearchCV(
        estimator=DecisionTreeClassifier(random_state=RANDOM_STATE),
        param_grid=PARAM_GRIDS[task_id],
        cv=cv,
        scoring="f1_macro",
        return_train_score=True,
        n_jobs=1,
    )
    gs.fit(X_train, y_train)
    return gs


def compute_depth_curve(
    task_id: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    best_params: Dict[str, Any],
    depths: List[int],
    n_splits: int = 5,
) -> pd.DataFrame:
    """วัดคะแนน F1-score (Macro) และ Accuracy บน Train vs CV ตามระดับความลึก max_depth"""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    rows: List[Dict[str, Any]] = []
    for d in depths:
        clf = DecisionTreeClassifier(
            criterion=best_params["criterion"],
            max_depth=d,
            min_samples_leaf=best_params["min_samples_leaf"],
            min_samples_split=best_params["min_samples_split"],
            random_state=RANDOM_STATE,
        )
        scores = cross_validate(
            clf,
            X_train,
            y_train,
            cv=cv,
            scoring={"acc": "accuracy", "f1": "f1_macro"},
            return_train_score=True,
            n_jobs=1,
        )
        rows.append(
            {
                "task": task_id,
                "max_depth": d,
                "train_f1_mean": round(float(scores["train_f1"].mean()), 4),
                "cv_f1_mean": round(float(scores["test_f1"].mean()), 4),
                "train_acc_mean": round(float(scores["train_acc"].mean()), 4),
                "cv_acc_mean": round(float(scores["test_acc"].mean()), 4),
            }
        )
    return pd.DataFrame(rows)


# ==============================================================================
# ส่วนที่ 3: ฟังก์ชันวาดกราฟผลจูน (Depth Curve, Best Trees, Feature Importance)
# ==============================================================================
def plot_depth_curve(
    curve_df: pd.DataFrame, best_depth: Any, out_path: Path, title: str
) -> None:
    """วาดเส้นเปรียบเทียบคะแนน F1 และ Accuracy บนชุด Train กับ CV เมื่อเพิ่ม max_depth"""
    setup_thai_matplotlib()
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(curve_df["max_depth"], curve_df["train_f1_mean"], "o-", color="#3182CE", lw=2, label="Train F1-macro")
    ax.plot(curve_df["max_depth"], curve_df["cv_f1_mean"], "s-", color="#38A169", lw=2.2, label="CV F1-macro (Validation)")
    ax.plot(curve_df["max_depth"], curve_df["cv_acc_mean"], "^--", color="#DD6B20", lw=1.6, alpha=0.85, label="CV Accuracy")

    if best_depth is not None:
        ax.axvline(best_depth, color="#E53E3E", linestyle="--", lw=1.5, label=f"ค่าที่เลือก (max_depth={best_depth})")

    ax.set_title(title, fontsize=12.5, fontweight="bold")
    ax.set_xlabel("ความลึกสูงสุดของต้นไม้ (max_depth)")
    ax.set_ylabel("คะแนนเฉลี่ย (5-Fold CV)")
    ax.set_xticks(curve_df["max_depth"])
    y_min = max(0.0, min(float(curve_df["cv_f1_mean"].min()), float(curve_df["train_f1_mean"].min())) - 0.06)
    ax.set_ylim(y_min, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_best_tree_figure(
    model: DecisionTreeClassifier,
    feature_names: List[str],
    class_names: List[str],
    out_path: Path,
    title: str,
    subtitle: str = "",
    figsize: tuple[int, int] = (16, 8),
    fontsize: int = 10,
) -> None:
    """วาดโครงสร้างต้นไม้ Decision Tree ที่จูนแล้วทั้งต้นอย่างชัดเจน"""
    setup_thai_matplotlib()
    fig, ax = plt.subplots(figsize=figsize)
    plot_tree(
        model,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        fontsize=int(fontsize),
        ax=ax,
    )
    ax.set_title(title, fontsize=13.5, fontweight="bold", pad=12)
    if subtitle:
        fig.text(
            0.5,
            0.01,
            subtitle,
            ha="center",
            fontsize=9.5,
            color="#9B2C2C",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF5F5", edgecolor="#FC8181"),
        )
    fig.tight_layout(rect=(0, 0.04 if subtitle else 0, 1, 1))
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_all_feature_importances(imp_df: pd.DataFrame, out_path: Path) -> None:
    """วาดกราฟเปรียบเทียบค่า Feature Importance ของโมเดลที่ปรับจูนแล้วทั้ง 3 โจทย์"""
    setup_thai_matplotlib()
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4))
    fig.suptitle(
        "ความสำคัญของคุณลักษณะ (Feature Importance) ของ Decision Tree หลังปรับจูนทั้ง 3 โจทย์",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    panel_meta = [
        ("bin", "1. ปกติ vs รวบยอด", "#3182CE"),
        ("behavior", "2. พฤติกรรมผู้โอน", "#38A169"),
        ("bank", "3. ธนาคารจากภาพ", "#805AD5"),
    ]
    for ax, (tid, title, color) in zip(axes, panel_meta):
        sub = imp_df[(imp_df["task"] == tid) & (imp_df["importance"] > 0)].head(8)
        if sub.empty:
            sub = imp_df[imp_df["task"] == tid].head(5)
        sub_rev = sub.iloc[::-1]
        bars = ax.barh(sub_rev["feature"], sub_rev["importance"], color=color)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("ค่า Importance (ลด Gini/Entropy)")
        ax.set_xlim(0, max(float(sub_rev["importance"].max()) * 1.24, 0.1))
        for b in bars:
            w = b.get_width()
            ax.text(w + 0.015, b.get_y() + b.get_height() / 2, f"{w:.3f}", va="center", fontsize=8.8, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# ส่วนที่ 4: รันการปรับจูนครบทั้ง 3 โจทย์และบันทึกผลทั้งหมด
# ==============================================================================
def main() -> None:
    """จุดเริ่มต้นขั้นตอนที่ 5: ปรับจูนพารามิเตอร์ด้วย GridSearchCV ทั้ง 3 โจทย์"""
    configure_console_utf8()
    ensure_dirs()

    if not (MODEL_DIR / "dt_base_bin.pkl").exists():
        train_model.main()

    cv_splits_map = {"bin": 5, "behavior": 3, "bank": 5}
    best_param_rows: List[Dict[str, Any]] = []
    imp_rows: List[Dict[str, Any]] = []
    depth_curves: List[pd.DataFrame] = []

    print("=== ขั้นตอนที่ 5: ปรับค่าพารามิเตอร์ด้วย GridSearchCV ===")
    for task_id in ("bin", "behavior", "bank"):
        spec = TASK_SPECS[task_id]
        X_train, X_test, y_train, y_test = prepare_data.load_task_splits(task_id)

        gs = run_grid_search_for_task(task_id, X_train, y_train, n_splits=cv_splits_map[task_id])
        best_model: DecisionTreeClassifier = gs.best_estimator_
        best_p = gs.best_params_

        # บันทึกผลทุกชุดพารามิเตอร์ของ GridSearchCV
        cv_df = pd.DataFrame(gs.cv_results_)[
            [
                "rank_test_score",
                "param_criterion",
                "param_max_depth",
                "param_min_samples_leaf",
                "param_min_samples_split",
                "mean_train_score",
                "mean_test_score",
                "std_test_score",
            ]
        ].sort_values("rank_test_score")
        cv_df.to_csv(CSV_DIR / f"05_grid_search_{task_id}.csv", index=False, encoding="utf-8-sig")

        joblib.dump(best_model, MODEL_DIR / f"dt_best_{task_id}.pkl")

        # สำหรับโจทย์ 2 ฝึกโมเดลด้วย best_params บนทั้ง 25 คนที่จ่ายแล้ว เพื่อสกัดกฎการตัดสินใจที่สมบูรณ์
        rule_model = best_model
        if task_id == "behavior":
            full_beh = pd.read_csv(CSV_DIR / "full_behavior.csv", encoding="utf-8-sig")
            rule_model = DecisionTreeClassifier(**best_p, random_state=RANDOM_STATE)
            rule_model.fit(full_beh[BEH_FEATURES], full_beh["Cluster"])
            joblib.dump(rule_model, MODEL_DIR / "dt_best_behavior_full.pkl")

        best_param_rows.append(
            {
                "task": task_id,
                "cv_folds": cv_splits_map[task_id],
                "n_candidates": int(len(cv_df)),
                "criterion": best_p["criterion"],
                "max_depth": "None" if best_p["max_depth"] is None else int(best_p["max_depth"]),
                "min_samples_leaf": int(best_p["min_samples_leaf"]),
                "min_samples_split": int(best_p["min_samples_split"]),
                "best_cv_f1_macro": round(float(gs.best_score_), 4),
                "tuned_depth": int(best_model.get_depth()),
                "tuned_n_leaves": int(best_model.get_n_leaves()),
            }
        )

        # บันทึก Feature Importance ของโมเดลหลังปรับจูน
        for feat_name, imp_val in sorted(
            zip(spec["features"], rule_model.feature_importances_), key=lambda x: -x[1]
        ):
            imp_rows.append(
                {
                    "task": task_id,
                    "feature": feat_name,
                    "importance": round(float(imp_val), 6),
                }
            )

        # สร้างเส้นกราฟ Depth Curve สำหรับโจทย์ Binary และ Bank
        if task_id in ("bin", "bank"):
            depths = [1, 2, 3, 4, 5, 6, 8, 10]
            dc = compute_depth_curve(task_id, X_train, y_train, best_p, depths, n_splits=5)
            depth_curves.append(dc)
            plot_depth_curve(
                dc,
                best_p["max_depth"],
                PLOT_DIR / f"05_depth_curve_{task_id}.png",
                f"Depth Curve (Train vs 5-Fold CV) — {spec['short_label']}",
            )

        # วาดแผนภาพต้นไม้หลังปรับจูนของแต่ละโจทย์
        if task_id == "bin":
            plot_best_tree_figure(
                best_model,
                spec["features"],
                spec["class_names"],
                PLOT_DIR / "05_best_tree_bin.png",
                "Best Decision Tree (หลังปรับจูน) — โจทย์ 1: ปกติ (40 บ.) vs รวบยอด (>40 บ.)",
                figsize=(14, 7),
                fontsize=10,
            )
        elif task_id == "behavior":
            plot_best_tree_figure(
                rule_model,
                BEH_FEATURES,
                BEH_CLASS_NAMES,
                PLOT_DIR / "05_best_tree_behavior.png",
                "Decision Tree หลังปรับค่า — กลุ่มพฤติกรรมผู้โอน (N=25)",
                subtitle="หมายเหตุ: หาก payment_count == 0 จะจัดเป็น C3: ยังไม่ชำระ/ค้างติดตาม (เลขที่ 22)",
                figsize=(14, 7.2),
                fontsize=10,
            )
        elif task_id == "bank":
            plot_best_tree_figure(
                best_model,
                spec["features"],
                spec["class_names"],
                PLOT_DIR / "05_best_tree_bank.png",
                "Best Decision Tree (หลังปรับจูน) — โจทย์ 3: จำแนกธนาคาร 5 คลาสจากสีภาพสลิป",
                figsize=(19, 8.5),
                fontsize=9,
            )

        print(
            f"- [{task_id}] Best={best_p} | CV F1={gs.best_score_:.4f} | "
            f"Depth={best_model.get_depth()}, Leaves={best_model.get_n_leaves()}"
        )

    pd.DataFrame(best_param_rows).to_csv(CSV_DIR / "05_best_params.csv", index=False, encoding="utf-8-sig")
    pd.concat(depth_curves, ignore_index=True).to_csv(
        CSV_DIR / "05_depth_curve.csv", index=False, encoding="utf-8-sig"
    )
    imp_df = pd.DataFrame(imp_rows)
    imp_df.to_csv(CSV_DIR / "05_best_feature_importance.csv", index=False, encoding="utf-8-sig")
    plot_all_feature_importances(imp_df, PLOT_DIR / "05_best_feature_importance.png")

    print("บันทึกผลปรับจูน outputs/tables/05_*.csv, กราฟ 05_*.png และ outputs/models/dt_best_*.pkl เรียบร้อย")


if __name__ == "__main__":
    main()
