"""
เว็บแอปพลิเคชันจำแนกสลิปเงินห้องและพยากรณ์ยอดโอนด้วย KNN (Streamlit Dashboard)

ส่วนประกอบหลักของไฟล์นี้:
- แท็บ 1: อัปโหลดรูปสลิปเพื่อจำแนกธนาคาร พร้อมแสดงสลิปเพื่อนบ้านที่ใกล้ที่สุด และทำนายการโอน/ยอดเงิน (บาท)/พฤติกรรม
- แท็บ 2: ดูตารางประวัติการโอน ข้อมูลสรุปรายคน เทียบผลทำนาย 4-Fold OOF ค้นหา กรอง และดาวน์โหลด CSV
- แท็บ 3: ทดลองปรับค่า k, weights, metric และเปิด/ปิด StandardScaler แบบโต้ตอบครบทั้ง 4 โจทย์
- แท็บ 4: ดูตารางเทียบ KNN กับ Decision Tree (ML_HW2), ผลพยากรณ์ RMSE และกราฟทั้งหมด 11 ภาพ
"""

# ==============================================================================
# ส่วนที่ 1: นำเข้าไลบรารีและโมดูลภายในโปรเจกต์
# ==============================================================================
from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

APP_ROOT = Path(__file__).resolve().parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from src.config import (
    BANK_FEATURES,
    BEH_CLASS_NAMES,
    BEH_FEATURES,
    BIN_CLASS_NAMES,
    BIN_FEATURES,
    CSV_DIR,
    EVAL_SUMMARY_JSON,
    IMAGE_FEATURES_CSV,
    MODEL_DIR,
    PLOT_DIR,
    RANDOM_STATE,
    SUMMARY_CSV,
    TASK_SPECS,
    TRANSACTIONS_CSV,
    setup_thai_matplotlib,
)
from src.data_loader import extract_single_slip_visual_features
from src.evaluate_model import compute_metrics
from src.prepare_data import load_regression_splits, load_task_splits


# ==============================================================================
# ส่วนที่ 2: ตั้งค่าหน้าเว็บและฟังก์ชันโหลดข้อมูล (พร้อมแคช)
# ==============================================================================
st.set_page_config(
    page_title="ระบบจำแนกสลิปเงินห้อง - KNN",
    page_icon="📍",
    layout="wide",
)
setup_thai_matplotlib()


@st.cache_resource
def load_trained_models() -> Dict[str, Pipeline]:
    """โหลดไฟล์โมเดล KNN Pipeline (.pkl) ที่บันทึกไว้ใน outputs/models/"""
    return {
        "bin": joblib.load(MODEL_DIR / "knn_best_bin.pkl"),
        "behavior": joblib.load(MODEL_DIR / "knn_best_behavior.pkl"),
        "behavior_full": joblib.load(MODEL_DIR / "knn_best_behavior_full.pkl"),
        "bank": joblib.load(MODEL_DIR / "knn_best_bank.pkl"),
        "amount_reg": joblib.load(MODEL_DIR / "knn_best_amount_reg.pkl"),
    }


@st.cache_data
def load_project_tables() -> Dict[str, pd.DataFrame]:
    """โหลดตารางข้อมูลและผลลัพธ์ทั้งหมดจาก data/ และ outputs/tables/"""
    return {
        "tx": pd.read_csv(TRANSACTIONS_CSV, encoding="utf-8-sig", dtype={"Bank_Code": str, "Ref_ID": str}),
        "summary": pd.read_csv(SUMMARY_CSV, encoding="utf-8-sig"),
        "img_feat": pd.read_csv(IMAGE_FEATURES_CSV, encoding="utf-8-sig"),
        "full_bin": pd.read_csv(CSV_DIR / "full_bin.csv", encoding="utf-8-sig"),
        "train_bin": pd.read_csv(CSV_DIR / "train_bin.csv", encoding="utf-8-sig"),
        "full_beh": pd.read_csv(CSV_DIR / "full_behavior.csv", encoding="utf-8-sig"),
        "train_bank": pd.read_csv(CSV_DIR / "train_bank.csv", encoding="utf-8-sig"),
        "beh_cv4": pd.read_csv(CSV_DIR / "06_predictions_behavior_cv4.csv", encoding="utf-8-sig"),
        "scale_cmp": pd.read_csv(CSV_DIR / "04_scaling_comparison.csv", encoding="utf-8-sig"),
        "best_params": pd.read_csv(CSV_DIR / "05_best_params.csv", encoding="utf-8-sig"),
        "compare": pd.read_csv(CSV_DIR / "06_compare_models.csv", encoding="utf-8-sig"),
        "knn_vs_dt": pd.read_csv(CSV_DIR / "06_compare_knn_vs_dt.csv", encoding="utf-8-sig"),
        "reg_summary": pd.read_csv(CSV_DIR / "06_regression_summary.csv", encoding="utf-8-sig"),
        "robust": pd.read_csv(CSV_DIR / "06_robustness_checks.csv", encoding="utf-8-sig"),
        "report_all": pd.read_csv(CSV_DIR / "06_report_all.csv", encoding="utf-8-sig"),
    }


@st.cache_data
def load_summary_json() -> Dict[str, Any]:
    """โหลดไฟล์สรุป evaluation_summary.json"""
    return json.loads(EVAL_SUMMARY_JSON.read_text(encoding="utf-8"))


@st.cache_data
def get_cached_task_splits(task_id: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """โหลดชุด Train/Test ของโจทย์จำแนก"""
    return load_task_splits(task_id)


@st.cache_data
def get_cached_reg_splits() -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """โหลดชุด Train/Test ของโจทย์พยากรณ์ยอดโอน"""
    return load_regression_splits()


# ==============================================================================
# ส่วนที่ 3: คำอธิบายรูปทั้งหมด 11 ภาพ และฟังก์ชันช่วยหาเพื่อนบ้าน/วาดกราฟ
# ==============================================================================
FIGURE_CAPTIONS: Dict[str, str] = {
    "00_system_flowchart.png": "ผังงานการทำงานของระบบ (ML_HW3 — KNN)",
    "02_eda_scaling_effect.png": "เปรียบเทียบช่วงค่าตัวแปรก่อนและหลัง StandardScaler",
    "02_eda_pca_neighbors.png": "แผนภาพ PCA 2D แสดงกลุ่มเพื่อนบ้านหลังปรับสเกล",
    "04_scaling_comparison.png": "เทียบผล Dummy, KNN ไม่ปรับสเกล และ KNN + StandardScaler (k=5)",
    "05_k_curve_classification.png": "กราฟเลือกค่า k งานจำแนก 3 โจทย์ (Train vs CV Macro F1)",
    "05_k_curve_regression.png": "กราฟเลือกค่า k งานพยากรณ์ยอดโอน (Train vs CV RMSE)",
    "06_confusion_matrix_bin.png": "Confusion Matrix — รูปแบบการโอน (Test 24 ใบ)",
    "06_confusion_matrix_behavior.png": "Confusion Matrix — กลุ่มพฤติกรรมผู้โอน (4-Fold CV, 25 คน)",
    "06_confusion_matrix_bank.png": "Confusion Matrix — ธนาคารจากภาพ (Test 24 ใบ)",
    "06_regression_actual_vs_pred.png": "เทียบยอดโอนจริงกับค่าพยากรณ์ และความคลาดเคลื่อนรายใบ",
    "06_compare_knn_vs_dt.png": "เปรียบเทียบผล Dummy vs KNN (ML_HW3) vs Decision Tree (ML_HW2)",
}


def find_nearest_neighbors(pipe: Pipeline, X_query: pd.DataFrame, n_show: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """ค้นหาดัชนีและระยะห่างของเพื่อนบ้านที่ใกล้ที่สุด โดยผ่าน StandardScaler ใน Pipeline ก่อนเสมอ"""
    scaler = pipe.named_steps["scaler"]
    knn = pipe.named_steps["knn"]
    X_scaled = scaler.transform(X_query)
    k_eff = min(int(n_show), int(knn.n_samples_fit_))
    dists, idxs = knn.kneighbors(X_scaled, n_neighbors=k_eff)
    return dists[0], idxs[0]


def render_prob_chart(classes: List[str], probs: np.ndarray, title: str) -> None:
    """วาดกราฟแท่งแนวนอนแสดงความน่าจะเป็นของ KNN"""
    order = np.argsort(probs)
    ordered_cls = [str(classes[i]) for i in order]
    ordered_probs = [float(probs[i]) * 100.0 for i in order]

    fig, ax = plt.subplots(figsize=(6.2, 3.0), dpi=130)
    try:
        colors = ["#2E86AB" if i < len(ordered_cls) - 1 else "#1B998B" for i in range(len(ordered_cls))]
        bars = ax.barh(ordered_cls, ordered_probs, color=colors, edgecolor="#222222", linewidth=0.6)
        ax.set_xlim(0, 112)
        ax.set_xlabel("ความมั่นใจของโมเดล (%)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        for bar, val in zip(bars, ordered_probs):
            ax.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)
    finally:
        plt.close(fig)


def render_interactive_cm(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: List[Any],
    display_names: List[str],
    title: str,
) -> None:
    """วาด Confusion Matrix แบบโต้ตอบ"""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(5.4, 4.3), dpi=130)
    try:
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=display_names,
            yticklabels=display_names,
            linewidths=0.6,
            linecolor="#DDDDDD",
            ax=ax,
        )
        ax.set_xlabel("ค่าที่โมเดลทำนาย (Predicted)")
        ax.set_ylabel("ค่าจริง (Actual)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        plt.xticks(rotation=20, ha="right", fontsize=8.5)
        plt.yticks(rotation=0, fontsize=8.5)
        plt.tight_layout()
        st.pyplot(fig)
    finally:
        plt.close(fig)


def render_live_k_curve(
    k_axis: List[int],
    scores: List[float],
    chosen_k: int,
    y_label: str,
    title: str,
    is_rmse: bool = False,
) -> None:
    """วาดกราฟผลลัพธ์ตามค่า k สำหรับหน้าทดลองปรับค่า"""
    fig, ax = plt.subplots(figsize=(6.8, 4.3), dpi=130)
    try:
        color = "#38A169" if is_rmse else "#2B6CB0"
        ax.plot(k_axis, scores, marker="o", linewidth=2.2, color=color, label="CV Score")
        ax.axvline(chosen_k, color="#E53E3E", linestyle=":", linewidth=1.8, label=f"k ที่เลือก ({chosen_k})")
        ax.set_xticks(k_axis)
        ax.set_xlabel("จำนวนเพื่อนบ้าน (k)")
        ax.set_ylabel(y_label)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(fontsize=8.5, frameon=True)
        ax.grid(alpha=0.25)
        plt.tight_layout()
        st.pyplot(fig)
    finally:
        plt.close(fig)


def render_live_reg_scatter(y_true: np.ndarray, y_pred: np.ndarray, title: str) -> None:
    """วาดกราฟเทียบยอดโอนจริง vs ค่าพยากรณ์สำหรับหน้าทดลองปรับค่า"""
    fig, ax = plt.subplots(figsize=(5.4, 4.3), dpi=130)
    try:
        lo = min(float(np.min(y_true)), float(np.min(y_pred)), 0.0)
        hi = max(float(np.max(y_true)), float(np.max(y_pred)), 120.0) * 1.08
        ax.scatter(y_true, y_pred, s=75, color="#3182CE", edgecolor="#1A202C", alpha=0.85)
        ax.plot([lo, hi], [lo, hi], linestyle="--", color="#E53E3E", linewidth=1.5, label="y = x")
        ax.set_xlim(lo - 5, hi)
        ax.set_ylim(lo - 5, hi)
        ax.set_xlabel("ยอดโอนจริง (บาท)")
        ax.set_ylabel("ยอดพยากรณ์ (บาท)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(fontsize=8.5)
        ax.grid(alpha=0.25)
        plt.tight_layout()
        st.pyplot(fig)
    finally:
        plt.close(fig)


# ==============================================================================
# ส่วนที่ 4: โหลดข้อมูลและสร้างแถบนำทาง 4 แท็บหลัก
# ==============================================================================
models = load_trained_models()
tables = load_project_tables()
summary_json = load_summary_json()

tx_df = tables["tx"].copy()
summary_df = tables["summary"].copy()
img_feat_df = tables["img_feat"].copy()
full_bin_df = tables["full_bin"].copy()
train_bin_df = tables["train_bin"].copy()
full_beh_df = tables["full_beh"].copy()
train_bank_df = tables["train_bank"].copy()
beh_cv4_df = tables["beh_cv4"].copy()

st.title("📍 ระบบจำแนกสลิปเงินห้องและพยากรณ์ยอดโอนด้วย KNN (ML_HW3)")
st.caption(
    "ต่อยอดข้อมูลจาก ML_HW1 และ ML_HW2 (117 สลิป · 26 คน) มาฝึก k-Nearest Neighbors (KNN) "
    "ทั้งงานจำแนก 3 โจทย์ งานพยากรณ์ยอดโอนเป็นบาท (RMSE) และเทียบผลกับ Decision Tree"
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1️⃣ ทำนายสลิปและพฤติกรรม",
        "2️⃣ ตารางประวัติการโอนและข้อมูลรายคน",
        "3️⃣ ทดลองปรับค่า KNN",
        "4️⃣ ผลการประเมินและเทียบกับ Decision Tree",
    ]
)


# ------------------------------------------------------------------------------
# แท็บที่ 1: ทำนายธนาคาร + เพื่อนบ้านที่ใกล้ที่สุด และทำนายยอดเงิน/พฤติกรรม
# ------------------------------------------------------------------------------
with tab1:
    st.subheader("จำแนกธนาคารจากภาพสลิปและดูสลิปเพื่อนบ้านที่ใกล้ที่สุด")
    st.caption(
        "โมเดล KNN เทียบค่าสี RGB/HSV และขอบภาพ 28 ค่า กับสลิปในชุดฝึก (StandardScaler + ระยะห่าง Euclidean) "
        "โดยไม่อ่าน QR Code หรือข้อความใด ๆ"
    )

    col_up, col_pred = st.columns([1.0, 1.35])
    with col_up:
        uploaded_file = st.file_uploader(
            "เลือกรูปภาพสลิปโอนเงิน (.jpg, .jpeg, .png, .webp)",
            type=["jpg", "jpeg", "png", "webp"],
            key="hw3_slip_uploader",
        )
        if uploaded_file is not None:
            raw_bytes = uploaded_file.getvalue()
            st.image(raw_bytes, caption=uploaded_file.name, width="stretch")
        else:
            st.info(
                "อัปโหลดรูปสลิปด้านบนเพื่อดูผลจำแนกธนาคารและสลิปที่มีโทนสีใกล้เคียงที่สุด "
                "หรือลองเปิดตัวอย่างสลิปที่ไม่มี QR Code ด้านล่างได้ทันที"
            )

    with col_pred:
        if uploaded_file is not None:
            raw_bytes = uploaded_file.getvalue()
            extracted = extract_single_slip_visual_features(io.BytesIO(raw_bytes))
            X_visual = pd.DataFrame([[extracted[col] for col in BANK_FEATURES]], columns=BANK_FEATURES)
            bank_pipe = models["bank"]
            pred_bank = str(bank_pipe.predict(X_visual)[0])
            bank_probs = bank_pipe.predict_proba(X_visual)[0]
            top_conf = float(np.max(bank_probs)) * 100.0

            m_b1, m_b2 = st.columns(2)
            m_b1.metric("ธนาคารที่ทำนายได้", pred_bank)
            m_b2.metric("ความมั่นใจ", f"{top_conf:.1f}%")
            render_prob_chart(list(bank_pipe.classes_), bank_probs, f"ความน่าจะเป็นรายธนาคาร: {uploaded_file.name}")

            dists, idxs = find_nearest_neighbors(bank_pipe, X_visual, n_show=5)
            nbr_df = train_bank_df.iloc[idxs][["Slip_No", "Bank", "Bank_Class"]].copy()
            nbr_df["ระยะห่าง (Scaled)"] = np.round(dists, 3)
            with st.expander("ดูสลิปเพื่อนบ้านที่สีใกล้เคียงที่สุด 5 ใบ"):
                st.dataframe(nbr_df, width="stretch", hide_index=True)

            with st.expander("ดูค่าตัวเลข 28 ฟีเจอร์ที่ดึงจากภาพนี้"):
                feat_view = pd.DataFrame(
                    [{"ตัวแปร": col, "ค่าที่คำนวณได้": round(extracted[col], 6)} for col in BANK_FEATURES]
                )
                st.dataframe(feat_view, width="stretch", hide_index=True)

    with st.expander("ทดสอบตัวอย่างสลิปที่ไม่มี QR Code (เลขที่สลิป 12, 95, 97)"):
        no_qr_df = img_feat_df[img_feat_df["QR_Valid"] == False].copy()  # noqa: E712
        if not no_qr_df.empty:
            no_qr_options = {
                int(row["Slip_No"]): f"สลิปที่ {int(row['Slip_No'])} — ต้นฉบับ: {row['Bank']} ({row['Bank_Class']})"
                for _, row in no_qr_df.iterrows()
            }
            chosen_slip_no = st.selectbox(
                "เลือกสลิปที่ไม่มี QR Code จากชุดข้อมูลจริง",
                options=list(no_qr_options.keys()),
                format_func=lambda s: no_qr_options[s],
                key="hw3_no_qr_demo_select",
            )
            sample_row = no_qr_df[no_qr_df["Slip_No"] == chosen_slip_no].iloc[0]
            X_sample = pd.DataFrame([[float(sample_row[c]) for c in BANK_FEATURES]], columns=BANK_FEATURES)
            bank_pipe = models["bank"]
            demo_pred = str(bank_pipe.predict(X_sample)[0])
            demo_probs = bank_pipe.predict_proba(X_sample)[0]
            demo_conf = float(np.max(demo_probs)) * 100.0
            actual_cls = str(sample_row["Bank_Class"])

            dc1, dc2, dc3 = st.columns(3)
            dc1.metric("ธนาคารจริง", actual_cls)
            dc2.metric("โมเดลทำนาย", demo_pred)
            dc3.metric("ความมั่นใจ / ผลลัพธ์", f"{demo_conf:.1f}% ({'ถูก' if demo_pred == actual_cls else 'ผิด'})")
            render_prob_chart(list(bank_pipe.classes_), demo_probs, f"ผลทำนายสลิปไม่มี QR (เลขที่สลิป {chosen_slip_no})")

    st.divider()
    st.subheader("ทำนายการโอนรวบยอด ยอดเงิน (บาท) และกลุ่มพฤติกรรม")

    student_options = [int(s) for s in summary_df["Student_ID"].tolist()]
    student_name_map = {
        int(row["Student_ID"]): f"เลขที่ {int(row['Student_ID']):02d}: {row['Student_Name']} (กลุ่มจริงใน ML_HW1: {row['Cluster_Label']})"
        for _, row in summary_df.iterrows()
    }
    selected_sid = st.selectbox(
        "เลือกนักเรียนจากรายชื่อใน ML_HW1 เพื่อดึงค่าเริ่มต้น (แก้ตัวเลขด้านล่างเพื่อลองจำลองได้)",
        options=student_options,
        format_func=lambda sid: student_name_map[sid],
        key="hw3_predict_student_selector",
    )

    selected_stu_row = summary_df[summary_df["Student_ID"] == selected_sid].iloc[0]
    stu_bin_rows = full_bin_df[full_bin_df["Student_ID"] == selected_sid]
    if not stu_bin_rows.empty:
        latest_bin = stu_bin_rows.sort_values("Slip_No").iloc[-1]
        bin_notice = f"ดึงค่าตั้งต้นจากสลิปล่าสุดของเลขที่ {selected_sid:02d} (สลิปที่ {int(latest_bin['Slip_No'])}, ยอดจริง {latest_bin['Amount']:.0f} บ.)"
    else:
        latest_bin = pd.Series(
            {
                "hour": 19.0,
                "day_of_week": 4,
                "day_of_month": 30,
                "days_from_start": 45,
                "slip_seq": 1,
                "days_since_prev": 0.0,
                "prev_amount": 0.0,
                "cum_before": 0.0,
                "expected_due_gap": 160.0,
                "qr_valid": 1,
            }
        )
        bin_notice = f"เลขที่ {selected_sid:02d} ยังไม่มีสลิปในระบบ (ค้างชำระ) — ใส่ค่าจำลองสำหรับการโอนครั้งแรก"

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("#### 1. รูปแบบการโอนและพยากรณ์ยอดเงิน (บาท)")
        st.caption(bin_notice)

        bc1, bc2 = st.columns(2)
        with bc1:
            in_expected_gap = st.number_input("ยอดค้างตามรอบสัปดาห์ (บาท)", 0.0, 500.0, float(latest_bin["expected_due_gap"]), 20.0, key=f"hw3_gap_{selected_sid}")
            in_prev_amt = st.number_input("ยอดโอนครั้งก่อน (บาท)", 0.0, 500.0, float(latest_bin["prev_amount"]), 20.0, key=f"hw3_prev_{selected_sid}")
            in_days_start = st.number_input("จำนวนวันจากวันเริ่มเก็บเงิน", 0, 120, int(latest_bin["days_from_start"]), 1, key=f"hw3_dfs_{selected_sid}")
            in_slip_seq = st.number_input("ครั้งที่โอน", 1, 20, int(latest_bin["slip_seq"]), 1, key=f"hw3_seq_{selected_sid}")
            in_days_prev = st.number_input("ห่างจากครั้งก่อน (วัน)", 0.0, 120.0, float(latest_bin["days_since_prev"]), 1.0, key=f"hw3_dsp_{selected_sid}")
        with bc2:
            in_cum_before = st.number_input("ยอดสะสมก่อนหน้า (บาท)", 0.0, 1000.0, float(latest_bin["cum_before"]), 40.0, key=f"hw3_cum_{selected_sid}")
            in_hour = st.slider("เวลาที่โอน (ชั่วโมง)", 0.0, 23.99, float(latest_bin["hour"]), 0.25, key=f"hw3_hr_{selected_sid}")
            in_dow = st.slider("วันในสัปดาห์ (0=จ. ... 6=อา.)", 0, 6, int(latest_bin["day_of_week"]), key=f"hw3_dow_{selected_sid}")
            in_dom = st.slider("วันที่", 1, 31, int(latest_bin["day_of_month"]), key=f"hw3_dom_{selected_sid}")
            in_qr = st.selectbox(
                "สถานะ QR Code",
                options=[1, 0],
                index=0 if int(latest_bin["qr_valid"]) == 1 else 1,
                format_func=lambda v: "1 (มี QR ผ่านตรวจ)" if v == 1 else "0 (ไม่มี QR / ตรวจไม่ได้)",
                key=f"hw3_qr_{selected_sid}",
            )

        bin_row_dict = {
            "hour": float(in_hour),
            "day_of_week": int(in_dow),
            "day_of_month": int(in_dom),
            "is_friday": int(in_dow == 4),
            "is_weekend": int(in_dow >= 5),
            "is_night": int(in_hour >= 20.0 or in_hour < 6.0),
            "days_from_start": int(in_days_start),
            "slip_seq": int(in_slip_seq),
            "is_first_slip": int(in_slip_seq == 1),
            "days_since_prev": float(in_days_prev),
            "prev_amount": float(in_prev_amt),
            "cum_before": float(in_cum_before),
            "expected_due_gap": float(in_expected_gap),
            "qr_valid": int(in_qr),
        }
        X_bin_in = pd.DataFrame([[bin_row_dict[f] for f in BIN_FEATURES]], columns=BIN_FEATURES)
        bin_pipe = models["bin"]
        reg_pipe = models["amount_reg"]
        bin_pred = int(bin_pipe.predict(X_bin_in)[0])
        bin_prob = float(bin_pipe.predict_proba(X_bin_in)[0][bin_pred]) * 100.0
        est_amount = float(reg_pipe.predict(X_bin_in)[0])

        rm1, rm2 = st.columns(2)
        rm1.metric("รูปแบบการโอน (KNN)", BIN_CLASS_NAMES[bin_pred], f"ความมั่นใจ {bin_prob:.0f}%")
        rm2.metric("ยอดโอนที่พยากรณ์ (บาท)", f"{est_amount:.1f} บาท", f"KNN Regressor k={reg_pipe.named_steps['knn'].n_neighbors}")

        rdists, ridxs = find_nearest_neighbors(reg_pipe, X_bin_in, n_show=5)
        rnbr = train_bin_df.iloc[ridxs][["Slip_No", "Date", "Amount", "expected_due_gap", "prev_amount"]].copy()
        rnbr["ระยะห่าง (Scaled)"] = np.round(rdists, 3)
        with st.expander("ดูสลิปเพื่อนบ้านที่ใกล้ที่สุด 5 ใบ (ใช้คำนวณยอดโอนเฉลี่ย)"):
            st.dataframe(rnbr, width="stretch", hide_index=True)

    with col_right:
        st.markdown("#### 2. กลุ่มพฤติกรรมผู้โอน (C0–C3)")
        st.caption(
            f"กลุ่มจริงจาก K-Means (ML_HW1): **{selected_stu_row['Cluster_Label']}** | "
            "ใช้เงื่อนไขกรณีค้างชำระ (`payment_count == 0 -> C3`) ร่วมกับ `knn_best_behavior_full.pkl`"
        )

        bh1, bh2 = st.columns(2)
        with bh1:
            beh_count = st.number_input("จำนวนครั้งที่โอน (payment_count)", 0, 20, int(selected_stu_row["payment_count"]), 1, key=f"hw3_cnt_{selected_sid}")
            beh_total = st.number_input("ยอดเงินรวม (total_amount, บาท)", 0.0, 2000.0, float(selected_stu_row["total_amount"]), 40.0, key=f"hw3_tot_{selected_sid}")
            beh_avg = st.number_input("ยอดเฉลี่ยต่อครั้ง (avg_amount, บาท)", 0.0, 500.0, float(selected_stu_row["avg_amount"]), 10.0, key=f"hw3_avg_{selected_sid}")
            beh_std = st.number_input("ส่วนเบี่ยงเบนยอดโอน (std_amount)", 0.0, 300.0, float(selected_stu_row["std_amount"]), 5.0, key=f"hw3_std_{selected_sid}")
        with bh2:
            beh_hr = st.slider("เวลาโอนเฉลี่ย (avg_payment_hour)", 0.0, 23.99, float(selected_stu_row["avg_payment_hour"]), 0.25, key=f"hw3_bhr_{selected_sid}")
            beh_span = st.number_input("ช่วงวันสลิปแรก-ล่าสุด (active_span_days)", 0, 120, int(selected_stu_row["active_span_days"]), 1, key=f"hw3_span_{selected_sid}")
            beh_qr_rate = st.slider("อัตราส่วนสลิป QR ผ่าน (qr_valid_rate)", 0.0, 1.0, float(selected_stu_row["qr_valid_rate"]), 0.05, key=f"hw3_qrr_{selected_sid}")

        if beh_count == 0:
            st.warning("ผลการทำนายพฤติกรรม: **C3: ยังไม่ชำระ / ค้างติดตาม** (แยกตามเงื่อนไข `payment_count == 0`)")
        else:
            X_beh_in = pd.DataFrame(
                [[float(beh_count), float(beh_total), float(beh_avg), float(beh_std), float(beh_hr), float(beh_span), float(beh_qr_rate)]],
                columns=BEH_FEATURES,
            )
            beh_pipe = models["behavior_full"]
            beh_pred = int(beh_pipe.predict(X_beh_in)[0])
            beh_probs = beh_pipe.predict_proba(X_beh_in)[0]
            prob_map = {BEH_CLASS_NAMES[int(cls)]: float(p) * 100.0 for cls, p in zip(beh_pipe.classes_, beh_probs)}
            pred_label = BEH_CLASS_NAMES[beh_pred]
            st.success(f"ผลการทำนายพฤติกรรม: **{pred_label}** (ความมั่นใจ {prob_map[pred_label]:.1f}%)")
            st.dataframe(
                pd.DataFrame([{"กลุ่มพฤติกรรม": k, "ความน่าจะเป็น (%)": round(v, 1)} for k, v in prob_map.items()]),
                width="stretch",
                hide_index=True,
            )
            bdists, bidxs = find_nearest_neighbors(beh_pipe, X_beh_in, n_show=3)
            bnbr = full_beh_df.iloc[bidxs][["Student_ID", "Cluster_Label", "payment_count", "total_amount", "active_span_days"]].copy()
            bnbr["ระยะห่าง (Scaled)"] = np.round(bdists, 3)
            with st.expander("ดูนักเรียนเพื่อนบ้านที่พฤติกรรมใกล้เคียงที่สุด 3 คน"):
                st.dataframe(bnbr, width="stretch", hide_index=True)


# ------------------------------------------------------------------------------
# แท็บที่ 2: ตารางประวัติการโอนและข้อมูลรายคน (ต่อจาก ML_HW1 & ML_HW2)
# ------------------------------------------------------------------------------
with tab2:
    st.subheader("ตารางประวัติการโอนและสรุปรายคน")
    st.markdown(
        "ใช้ตารางข้อมูลสลิปชุดเดียวกับ `ML_HW1` และ `ML_HW2` "
        "(`data/slip_transactions.csv`, `data/student_payment_summary.csv` และ `data/slip_image_features.csv`)"
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("สลิปทั้งหมด", f"{len(tx_df)} ใบ", "ใช้ในโจทย์รายสลิป 116 ใบ (ตัดสลิป #91)")
    k2.metric("จำนวนนักเรียน", f"{len(summary_df)} คน", f"ชำระแล้ว {int((summary_df['has_paid'] == 1).sum())} / ค้าง 1 คน")
    k3.metric("ยอดเงินรวมทั้งหมด", f"{summary_df['total_amount'].sum():,.0f} บาท", "เกณฑ์ห้อง 40 บ./สัปดาห์")
    k4.metric("ค่าสี/ขอบภาพที่เก็บไว้", f"{len(img_feat_df)} ใบ", f"{len(BANK_FEATURES)} ตัวแปร (รวม 3 ใบไม่มี QR)")

    st.markdown("#### 1) ตารางประวัติการโอนรายสลิป (`data/slip_transactions.csv`)")
    fc1, fc2, fc3 = st.columns([1.4, 1.0, 1.0])
    with fc1:
        search_text = st.text_input("ค้นหาชื่อนักเรียน ธนาคาร หรือเลขที่อ้างอิง", value="", key="hw3_tx_search")
    with fc2:
        bank_opts = ["ทั้งหมด"] + sorted(tx_df["Bank"].dropna().astype(str).unique().tolist())
        chosen_bank = st.selectbox("กรองตามธนาคาร", options=bank_opts, key="hw3_tx_bank")
    with fc3:
        cluster_opts = ["ทั้งหมด"] + sorted(tx_df["Tx_Cluster_Label"].dropna().astype(str).unique().tolist())
        chosen_tx_cluster = st.selectbox("กรองตามกลุ่มรายการจาก ML_HW1", options=cluster_opts, key="hw3_tx_cluster")

    filtered_tx = tx_df.copy()
    if search_text.strip():
        q = search_text.strip().lower()
        mask = (
            filtered_tx["Student_Name"].astype(str).str.lower().str.contains(q, na=False)
            | filtered_tx["Bank"].astype(str).str.lower().str.contains(q, na=False)
            | filtered_tx["Ref_ID"].astype(str).str.lower().str.contains(q, na=False)
        )
        filtered_tx = filtered_tx[mask]
    if chosen_bank != "ทั้งหมด":
        filtered_tx = filtered_tx[filtered_tx["Bank"].astype(str) == chosen_bank]
    if chosen_tx_cluster != "ทั้งหมด":
        filtered_tx = filtered_tx[filtered_tx["Tx_Cluster_Label"].astype(str) == chosen_tx_cluster]

    display_tx_cols = [
        "Slip_No", "Student_ID", "Student_Name", "Date", "Time",
        "Amount", "Bank", "QR_Valid", "Verification_Status", "Tx_Cluster_Label",
    ]
    st.dataframe(filtered_tx[display_tx_cols], width="stretch", hide_index=True)
    st.download_button(
        label="ดาวน์โหลดประวัติสลิปที่กรองแล้ว (.csv)",
        data=filtered_tx[display_tx_cols].to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"),
        file_name="ml_hw3_filtered_slip_transactions.csv",
        mime="text/csv",
        key="hw3_dl_tx",
    )

    st.markdown("#### 2) สรุปรายบุคคล เทียบกับผลทำนาย KNN (4-Fold OOF)")
    merged_stu = summary_df.merge(
        beh_cv4_df[["Student_ID", "OOF_Pred_Baseline", "OOF_Pred_Tuned", "Correct_Tuned"]],
        on="Student_ID",
        how="left",
    )
    cluster_id_to_text = {0: BEH_CLASS_NAMES[0], 1: BEH_CLASS_NAMES[1], 2: BEH_CLASS_NAMES[2], 3: "C3: ยังไม่ชำระ / ค้างติดตาม"}
    merged_stu["ผลทำนาย (KNN)"] = merged_stu.apply(
        lambda r: "C3 (ยังไม่ชำระ)" if int(r["payment_count"]) == 0 else cluster_id_to_text.get(int(r["OOF_Pred_Tuned"]), "-"),
        axis=1,
    )
    merged_stu["ตรงกับ ML_HW1"] = merged_stu.apply(
        lambda r: True if int(r["payment_count"]) == 0 else bool(r["Correct_Tuned"]),
        axis=1,
    )
    stu_view_cols = [
        "Student_ID", "Student_Name", "payment_count", "total_amount",
        "avg_amount", "active_span_days", "qr_valid_rate", "Cluster_Label",
        "ผลทำนาย (KNN)", "ตรงกับ ML_HW1",
    ]
    st.dataframe(merged_stu[stu_view_cols], width="stretch", hide_index=True)
    st.download_button(
        label="ดาวน์โหลดตารางสรุปรายคน + ผลทำนาย KNN (.csv)",
        data=merged_stu[stu_view_cols].to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"),
        file_name="ml_hw3_student_behavior_knn_oof.csv",
        mime="text/csv",
        key="hw3_dl_stu",
    )

    with st.expander("ดูตัวอย่างตารางค่าสีและขอบภาพ 28 ฟีเจอร์ (data/slip_image_features.csv)"):
        preview_cols = [
            "Slip_No", "Student_ID", "QR_Valid", "Bank", "Bank_Class",
            "r_mean", "g_mean", "b_mean", "pct_green", "pct_blue", "pct_purple", "pct_pink", "edge_density",
        ]
        st.dataframe(img_feat_df[preview_cols], width="stretch", hide_index=True)


# ------------------------------------------------------------------------------
# แท็บที่ 3: ทดลองปรับค่า KNN แบบโต้ตอบครบทั้ง 4 โจทย์
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("ทดลองปรับค่าพารามิเตอร์ KNN")
    st.caption("ปรับค่า k, weights, ระยะทาง และลองเปิด/ปิด StandardScaler เพื่อเห็นผลกระทบต่อคะแนนและกราฟทันที")

    task_labels = {
        "bin": "1. ปกติ 40 บ. vs รวบยอด (Train 92 / Test 24)",
        "behavior": "2. กลุ่มพฤติกรรม C0–C2 (4-Fold CV, 25 คน + แยก C3)",
        "bank": "3. ธนาคาร 5 กลุ่มจากภาพ (Train 93 / Test 24)",
        "amount_reg": "4. พยากรณ์ยอดโอน เป็นบาท (RMSE, Train 92 / Test 24)",
    }
    chosen_task = st.radio(
        "เลือกโจทย์ที่ต้องการทดลองปรับค่า",
        options=["bin", "behavior", "bank", "amount_reg"],
        format_func=lambda k: task_labels[k],
        horizontal=True,
        key="hw3_interactive_task",
    )

    best_row = tables["best_params"][tables["best_params"]["task"] == chosen_task].iloc[0]
    default_k = int(best_row["n_neighbors"])
    default_w = str(best_row["weights"])
    default_m = str(best_row["metric"])
    max_k_allowed = 11 if chosen_task == "behavior" else 15

    c1, c2, c3, c4 = st.columns([1.2, 1.0, 1.0, 1.1])
    with c1:
        ctrl_k = st.slider("จำนวนเพื่อนบ้าน (k)", 1, max_k_allowed, min(default_k, max_k_allowed), 1, key=f"hw3_ctrl_k_{chosen_task}")
    with c2:
        w_opts = ["uniform", "distance"]
        ctrl_w = st.selectbox("น้ำหนักโหวต (weights)", w_opts, index=w_opts.index(default_w), key=f"hw3_ctrl_w_{chosen_task}")
    with c3:
        m_opts = ["euclidean", "manhattan"]
        ctrl_m = st.selectbox("สูตรระยะทาง (metric)", m_opts, index=m_opts.index(default_m), key=f"hw3_ctrl_m_{chosen_task}")
    with c4:
        ctrl_scaler = st.checkbox("ใช้ StandardScaler", value=True, key=f"hw3_ctrl_scaler_{chosen_task}")

    def _build_live_model(k_val: int, is_reg: bool) -> Any:
        knn_obj = (
            KNeighborsRegressor(n_neighbors=k_val, weights=ctrl_w, metric=ctrl_m)
            if is_reg
            else KNeighborsClassifier(n_neighbors=k_val, weights=ctrl_w, metric=ctrl_m)
        )
        return Pipeline([("scaler", StandardScaler()), ("knn", knn_obj)]) if ctrl_scaler else knn_obj

    if chosen_task == "amount_reg":
        Xr_tr, Xr_te, yr_tr, yr_te = get_cached_reg_splits()
        mdl = _build_live_model(ctrl_k, is_reg=True).fit(Xr_tr, yr_tr)
        yp_tr = mdl.predict(Xr_tr)
        yp_te = mdl.predict(Xr_te)
        rmse_tr = float(root_mean_squared_error(yr_tr, yp_tr))
        rmse_te = float(root_mean_squared_error(yr_te, yp_te))
        mae_te = float(mean_absolute_error(yr_te, yp_te))
        r2_te = float(r2_score(yr_te, yp_te))

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Train RMSE", f"{rmse_tr:.2f} บาท")
        m2.metric("Test RMSE (24 ใบ)", f"{rmse_te:.2f} บาท")
        m3.metric("Test MAE", f"{mae_te:.2f} บาท")
        m4.metric("R² Score", f"{r2_te:.3f}")

        k_axis = [1, 3, 5, 7, 9, 11, 13, 15]
        cv5 = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        cv_rmses = [
            float(-cross_val_score(_build_live_model(kv, True), Xr_tr, yr_tr, cv=cv5, scoring="neg_root_mean_squared_error").mean())
            for kv in k_axis
        ]
        cl, cr = st.columns([1.0, 1.35])
        with cl:
            render_live_reg_scatter(yr_te.to_numpy(dtype=float), yp_te, f"ยอดจริง vs พยากรณ์ (k={ctrl_k})")
        with cr:
            render_live_k_curve(k_axis, cv_rmses, ctrl_k, "5-Fold CV RMSE (บาท)", "กราฟเลือกค่า k (RMSE ยิ่งต่ำยิ่งดี)", is_rmse=True)
    elif chosen_task == "behavior":
        X_full = full_beh_df[BEH_FEATURES].copy()
        y_full = full_beh_df["Cluster"].copy()
        mdl = _build_live_model(ctrl_k, is_reg=False).fit(X_full, y_full)
        train_acc = float(accuracy_score(y_full, mdl.predict(X_full)))
        cv4 = StratifiedKFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE)
        y_oof = cross_val_predict(_build_live_model(ctrl_k, False), X_full, y_full, cv=cv4)
        metrics = compute_metrics(y_full.to_numpy(), y_oof)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Train Accuracy", f"{train_acc * 100:.2f}%")
        m2.metric("4-Fold OOF Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
        m3.metric("Macro F1-score", f"{metrics['f1_macro']:.4f}")
        m4.metric("ปรับสเกล StandardScaler", "เปิด" if ctrl_scaler else "ปิด")
        st.info("หมายเหตุ: นักเรียนเลขที่ 22 (`payment_count == 0`, กลุ่ม `C3`) ถูกแยกออกก่อนเพราะมีเพียง 1 คน จึงไม่นำเข้า `StratifiedKFold`")

        k_axis = [1, 2, 3, 4, 5, 7, 9, 11]
        cv_f1s = [
            float(cross_val_score(_build_live_model(kv, False), X_full, y_full, cv=cv4, scoring="f1_macro").mean())
            for kv in k_axis
        ]
        cl, cr = st.columns([1.0, 1.35])
        with cl:
            spec = TASK_SPECS["behavior"]
            render_interactive_cm(y_full.to_numpy(), y_oof, spec["class_values"], ["C0", "C1", "C2"], "Confusion Matrix (4-Fold OOF, 25 คน)")
        with cr:
            render_live_k_curve(k_axis, cv_f1s, ctrl_k, "4-Fold CV Macro F1", "กราฟเลือกค่า k — พฤติกรรมผู้โอน")
    else:
        spec = TASK_SPECS[chosen_task]
        X_tr, X_te, y_tr, y_te = get_cached_task_splits(chosen_task)
        mdl = _build_live_model(ctrl_k, is_reg=False).fit(X_tr, y_tr)
        train_acc = float(accuracy_score(y_tr, mdl.predict(X_tr)))
        y_pred = mdl.predict(X_te)
        metrics = compute_metrics(y_te.to_numpy(), y_pred)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Train Accuracy", f"{train_acc * 100:.2f}%")
        m2.metric(f"Test Accuracy ({len(y_te)} แถว)", f"{metrics['accuracy'] * 100:.2f}%")
        m3.metric("Macro F1-score", f"{metrics['f1_macro']:.4f}")
        m4.metric("ปรับสเกล StandardScaler", "เปิด" if ctrl_scaler else "ปิด")

        k_axis = [1, 3, 5, 7, 9, 11, 13, 15]
        cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        cv_f1s = [
            float(cross_val_score(_build_live_model(kv, False), X_tr, y_tr, cv=cv5, scoring="f1_macro").mean())
            for kv in k_axis
        ]
        cl, cr = st.columns([1.0, 1.35])
        with cl:
            render_interactive_cm(y_te.to_numpy(), y_pred, spec["class_values"], spec["class_names"], f"Confusion Matrix — {spec['short_label']}")
        with cr:
            render_live_k_curve(k_axis, cv_f1s, ctrl_k, "5-Fold CV Macro F1", f"กราฟเลือกค่า k — {spec['short_label']}")


# ------------------------------------------------------------------------------
# แท็บที่ 4: ผลการประเมิน เทียบ KNN กับ Decision Tree (ML_HW2) และกราฟทั้ง 11 ภาพ
# ------------------------------------------------------------------------------
with tab4:
    st.subheader("ผลการประเมินและเทียบกับ Decision Tree (ML_HW2)")

    h1, h2, h3 = st.columns(3)
    with h1:
        st.info(
            "**1. ข้อมูลที่ใช้ (ต่อยอดจาก ML_HW1 & ML_HW2)**\n\n"
            "นำโครงสร้างตารางข้อมูลเชิงเวลาจาก "
            "[Household Electric Power Consumption (Kaggle)](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set) "
            "และ [Smart Meters in London (Kaggle)](https://www.kaggle.com/datasets/jeanmidev/smart-meters-in-london) "
            "มาประยุกต์กับข้อมูลสลิปเงินห้อง 26 คน"
        )
    with h2:
        beh_knn_acc = float(summary_json["tasks"]["behavior"]["tuned"]["accuracy"]) * 100
        bank_oof_acc = float(
            [r["accuracy"] for r in summary_json["robustness"] if r["task"] == "bank" and "Out-of-Fold" in r["check_name"]][0]
        ) * 100
        st.success(
            "**2. จุดเด่นของ KNN ในข้อมูลชุดนี้**\n\n"
            f"จำแนกกลุ่มพฤติกรรมผู้โอน (4-Fold OOF) ได้ **{beh_knn_acc:.1f}%** (ชนะ Decision Tree 88.0%) "
            f"และจำแนกธนาคาร 5-Fold OOF 117 ใบได้ **{bank_oof_acc:.2f}%** (ชนะ Decision Tree 88.89%)"
        )
    with h3:
        reg_row = [r for r in summary_json["regression"]["holdout"] if r["model"] == "tuned_knn"][0]
        dum_row = [r for r in summary_json["regression"]["holdout"] if r["model"] == "dummy_mean"][0]
        st.warning(
            "**3. งานพยากรณ์ยอดโอน (Regression)**\n\n"
            f"KNN Regressor (`k=5`, Scaled) ลดค่า RMSE จาก **{dum_row['rmse']:.2f} บ.** (Dummy Mean) "
            f"เหลือ **{reg_row['rmse']:.2f} บ.** (`MAE={reg_row['mae']:.2f} บ.`, `R²={reg_row['r2']:.3f}`)"
        )

    st.markdown("#### ตารางเทียบ Dummy vs KNN (ML_HW3) vs Decision Tree (ML_HW2)")
    st.dataframe(tables["knn_vs_dt"], width="stretch", hide_index=True)

    st.markdown("#### ผลทดสอบเพิ่มเติม (GroupKFold, แบ่งตามเวลา, LOOCV, สลิปที่ไม่มี QR Code)")
    st.dataframe(tables["robust"], width="stretch", hide_index=True)

    c_l, c_r = st.columns(2)
    with c_l:
        st.markdown("#### เทียบผลก่อนและหลัง StandardScaler (`k=5`)")
        st.dataframe(tables["scale_cmp"], width="stretch", hide_index=True)
    with c_r:
        st.markdown("#### สรุปผลพยากรณ์ยอดโอนเป็นบาท (RMSE / MAE / R²)")
        st.dataframe(tables["reg_summary"], width="stretch", hide_index=True)

    ec1, ec2, ec3 = st.columns(3)
    with ec1:
        with st.expander("ตารางเทียบ Dummy / Baseline / Tuned KNN"):
            st.dataframe(tables["compare"], width="stretch", hide_index=True)
    with ec2:
        with st.expander("พารามิเตอร์ที่เลือกจาก GridSearchCV"):
            st.dataframe(tables["best_params"], width="stretch", hide_index=True)
    with ec3:
        with st.expander("ผลประเมินรายคลาส (Precision / Recall / F1)"):
            st.dataframe(tables["report_all"], width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### กราฟและผังงานผลลัพธ์ทั้งหมด (`outputs/figures/`)")
    png_files = sorted(PLOT_DIR.glob("*.png"))
    if not png_files:
        st.warning("ไม่พบไฟล์รูปภาพใน outputs/figures/ กรุณารัน python main.py ก่อน")
    else:
        for i in range(0, len(png_files), 2):
            row_cols = st.columns(2)
            for j, col in enumerate(row_cols):
                if i + j < len(png_files):
                    img_path = png_files[i + j]
                    caption = FIGURE_CAPTIONS.get(img_path.name, img_path.stem.replace("_", " "))
                    with col:
                        st.markdown(f"**{caption}**")
                        st.image(str(img_path), caption=img_path.name, width="stretch")
