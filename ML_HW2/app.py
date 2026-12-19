"""
เว็บแอปพลิเคชันจำแนกสลิปเงินห้องและพฤติกรรมการจ่ายเงิน (Streamlit Dashboard)

ส่วนประกอบหลักของไฟล์นี้:
- แท็บ 1: อัปโหลดรูปสลิปเพื่อจำแนกธนาคารจากสีภาพ และทำนายรูปแบบการโอน/กลุ่มพฤติกรรม
- แท็บ 2: ดูตารางประวัติการโอนจาก ML_HW1 ข้อมูลสรุปรายคน ค้นหา กรอง และดาวน์โหลด CSV
- แท็บ 3: ทดลองปรับค่าพารามิเตอร์ของ Decision Tree แบบโต้ตอบ พร้อมดูกราฟและตัวชี้วัด
- แท็บ 4: ดูตารางผลการประเมินทั้งหมด กฎการตัดสินใจ และกราฟผลลัพธ์ทั้งหมด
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
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

# เพิ่มโฟลเดอร์ ML_HW2 เข้า sys.path เพื่อให้เรียกใช้โมดูลใน src/ ได้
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
    TREE_RULES_TXT,
    setup_thai_matplotlib,
)
from src.data_loader import extract_single_slip_visual_features
from src.evaluate_model import compute_metrics
from src.prepare_data import load_task_splits


# ==============================================================================
# ส่วนที่ 2: ตั้งค่าหน้าเว็บและฟังก์ชันโหลดข้อมูล (พร้อมแคชเพื่อความเร็ว)
# ==============================================================================
st.set_page_config(
    page_title="ระบบจำแนกสลิปเงินห้อง - Decision Tree",
    page_icon="🌳",
    layout="wide",
)
setup_thai_matplotlib()


@st.cache_resource
def load_trained_models() -> Dict[str, Any]:
    """โหลดไฟล์โมเดล Decision Tree (.pkl) ที่บันทึกไว้ใน outputs/models/"""
    return {
        "bin": joblib.load(MODEL_DIR / "dt_best_bin.pkl"),
        "behavior": joblib.load(MODEL_DIR / "dt_best_behavior.pkl"),
        "behavior_full": joblib.load(MODEL_DIR / "dt_best_behavior_full.pkl"),
        "bank": joblib.load(MODEL_DIR / "dt_best_bank.pkl"),
    }


@st.cache_data
def load_project_tables() -> Dict[str, pd.DataFrame]:
    """โหลดตารางข้อมูลจาก ML_HW1 และผลลัพธ์จาก outputs/tables/"""
    tx_df = pd.read_csv(TRANSACTIONS_CSV, encoding="utf-8-sig", dtype={"Bank_Code": str, "Ref_ID": str})
    summary_df = pd.read_csv(SUMMARY_CSV, encoding="utf-8-sig")
    img_feat_df = pd.read_csv(IMAGE_FEATURES_CSV, encoding="utf-8-sig")
    full_bin_df = pd.read_csv(CSV_DIR / "full_bin.csv", encoding="utf-8-sig")
    full_beh_df = pd.read_csv(CSV_DIR / "full_behavior.csv", encoding="utf-8-sig")
    beh_cv4_df = pd.read_csv(CSV_DIR / "06_predictions_behavior_cv4.csv", encoding="utf-8-sig")
    compare_df = pd.read_csv(CSV_DIR / "06_compare_models.csv", encoding="utf-8-sig")
    robust_df = pd.read_csv(CSV_DIR / "06_robustness_checks.csv", encoding="utf-8-sig")
    report_all_df = pd.read_csv(CSV_DIR / "06_report_all.csv", encoding="utf-8-sig")
    best_params_df = pd.read_csv(CSV_DIR / "05_best_params.csv", encoding="utf-8-sig")
    preproc_df = pd.read_csv(CSV_DIR / "03_preprocessing_summary.csv", encoding="utf-8-sig")

    return {
        "tx": tx_df,
        "summary": summary_df,
        "img_feat": img_feat_df,
        "full_bin": full_bin_df,
        "full_beh": full_beh_df,
        "beh_cv4": beh_cv4_df,
        "compare": compare_df,
        "robust": robust_df,
        "report_all": report_all_df,
        "best_params": best_params_df,
        "preproc": preproc_df,
    }


@st.cache_data
def load_summary_artifacts() -> Tuple[Dict[str, Any], str]:
    """โหลดไฟล์สรุป JSON และข้อความกฎการตัดสินใจ"""
    summary_json = json.loads(EVAL_SUMMARY_JSON.read_text(encoding="utf-8"))
    tree_rules_txt = TREE_RULES_TXT.read_text(encoding="utf-8")
    return summary_json, tree_rules_txt


@st.cache_data
def get_cached_task_splits(task_id: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """โหลดชุด Train/Test ของแต่ละโจทย์"""
    return load_task_splits(task_id)


# ==============================================================================
# ส่วนที่ 3: คำอธิบายภาพผลลัพธ์ทั้ง 16 รูป และฟังก์ชันช่วยวาดกราฟบนหน้าเว็บ
# ==============================================================================
FIGURE_CAPTIONS: Dict[str, str] = {
    "00_system_flowchart.png": "ผังงานการทำงานของระบบ (ML_HW2)",
    "02_eda_binary_payment.png": "สำรวจข้อมูล: รูปแบบการโอนปกติ 40 บ. vs รวบยอด",
    "02_eda_behavior_clusters.png": "สำรวจข้อมูล: กลุ่มพฤติกรรมรายคน C0–C3 (จาก ML_HW1)",
    "02_eda_multiclass_bank.png": "สำรวจข้อมูล: จำนวนสลิปตามธนาคาร 5 กลุ่มและค่าสีหลัก",
    "04_baseline_tree_bin.png": "Decision Tree ค่าเริ่มต้น — รูปแบบการโอน (4 ชั้นแรก)",
    "04_baseline_tree_bank.png": "Decision Tree ค่าเริ่มต้น — ธนาคาร 5 กลุ่ม (4 ชั้นแรก)",
    "05_depth_curve_bin.png": "กราฟเทียบคะแนนตามความลึกต้นไม้ — รูปแบบการโอน",
    "05_depth_curve_bank.png": "กราฟเทียบคะแนนตามความลึกต้นไม้ — ธนาคารจากภาพ",
    "05_best_feature_importance.png": "ความสำคัญของตัวแปรหลังปรับค่าทั้ง 3 โจทย์",
    "05_best_tree_bin.png": "Decision Tree หลังปรับค่า — รูปแบบการโอน (max_depth=2)",
    "05_best_tree_behavior.png": "Decision Tree หลังปรับค่า — กลุ่มพฤติกรรม (max_depth=2)",
    "05_best_tree_bank.png": "Decision Tree หลังปรับค่า — ธนาคาร 5 กลุ่ม (max_depth=4)",
    "06_confusion_matrix_bin.png": "Confusion Matrix — รูปแบบการโอน (Test 24 ใบ)",
    "06_confusion_matrix_behavior.png": "Confusion Matrix — กลุ่มพฤติกรรม (4-Fold CV, 25 คน)",
    "06_confusion_matrix_bank.png": "Confusion Matrix — ธนาคารจากภาพ (Test 24 ใบ)",
    "06_compare_models.png": "เปรียบเทียบคะแนนและขนาดต้นไม้ Baseline vs Tuned",
}


def render_bank_probability_chart(classes: List[str], probs: np.ndarray, title: str) -> None:
    """วาดกราฟแท่งแนวนอนแสดงความน่าจะเป็นรายธนาคาร"""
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


def render_interactive_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: List[Any],
    display_names: List[str],
    title: str,
) -> None:
    """วาด Confusion Matrix สำหรับหน้าทดลองปรับค่า Decision Tree"""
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


def render_interactive_tree_plot(
    clf: DecisionTreeClassifier,
    feature_names: List[str],
    class_names: List[str],
    title: str,
) -> None:
    """วาดแผนภาพต้นไม้ตัดสินใจ (แสดงสูงสุด 4 ชั้นแรกบนหน้าจอ)"""
    actual_depth = clf.get_depth()
    display_depth = min(4, max(1, actual_depth))
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=130)
    try:
        plot_tree(
            clf,
            feature_names=feature_names,
            class_names=class_names,
            filled=True,
            rounded=True,
            max_depth=display_depth,
            fontsize=9,
            impurity=True,
            proportion=False,
            ax=ax,
        )
        suffix = f" (แสดง 4/{actual_depth} ชั้นแรก)" if actual_depth > 4 else ""
        ax.set_title(f"{title}{suffix}", fontsize=11, fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig)
    finally:
        plt.close(fig)


# ==============================================================================
# ส่วนที่ 4: โหลดข้อมูลและสร้างแถบนำทาง 4 แท็บหลักของระบบ
# ==============================================================================
models = load_trained_models()
tables = load_project_tables()
summary_json, tree_rules_txt = load_summary_artifacts()

tx_df = tables["tx"].copy()
summary_df = tables["summary"].copy()
img_feat_df = tables["img_feat"].copy()
full_bin_df = tables["full_bin"].copy()
full_beh_df = tables["full_beh"].copy()
beh_cv4_df = tables["beh_cv4"].copy()

st.title("🌳 ระบบจำแนกสลิปเงินห้องและพฤติกรรมการจ่ายเงิน (ML_HW2)")
st.caption(
    "ต่อยอดข้อมูลสลิปและพฤติกรรมผู้โอนจาก ML_HW1 (117 สลิป · 26 คน) "
    "มาฝึก Decision Tree เพื่อทำนายรูปแบบการโอน กลุ่มพฤติกรรม และธนาคารจากสีภาพ"
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1️⃣ ทำนายสลิปและพฤติกรรม",
        "2️⃣ ตารางประวัติการโอนและข้อมูลรายคน",
        "3️⃣ ทดลองปรับค่า Decision Tree",
        "4️⃣ ผลการประเมินและกราฟทั้งหมด",
    ]
)


# ------------------------------------------------------------------------------
# แท็บที่ 1: อัปโหลดสลิปทำนายธนาคาร และทำนายรูปแบบการโอน/พฤติกรรมผู้โอน
# ------------------------------------------------------------------------------
with tab1:
    st.subheader("จำแนกธนาคารจากภาพสลิป (ดูจากสีและขอบภาพ)")
    st.caption(
        "โมเดลใช้ค่าสี RGB/HSV และความหนาแน่นขอบภาพ 28 ค่า โดยไม่อ่าน QR Code หรือข้อความในสลิป "
        "จึงช่วยทำนายธนาคารได้แม้เป็นสลิปที่ไม่มี QR"
    )

    col_up, col_pred = st.columns([1.0, 1.35])
    with col_up:
        uploaded_file = st.file_uploader(
            "เลือกรูปภาพสลิปโอนเงิน (.jpg, .jpeg, .png, .webp)",
            type=["jpg", "jpeg", "png", "webp"],
            key="hw2_slip_uploader",
        )
        if uploaded_file is not None:
            raw_bytes = uploaded_file.getvalue()
            st.image(raw_bytes, caption=uploaded_file.name, width="stretch")
        else:
            st.info(
                "อัปโหลดรูปสลิปด้านบนเพื่อลองให้โมเดลทายธนาคารจากสีภาพ "
                "หรือกดเปิดเมนูทดสอบสลิปที่ไม่มี QR Code ด้านล่างได้ทันที"
            )

    with col_pred:
        if uploaded_file is not None:
            raw_bytes = uploaded_file.getvalue()
            extracted = extract_single_slip_visual_features(io.BytesIO(raw_bytes))
            X_visual = pd.DataFrame([[extracted[col] for col in BANK_FEATURES]], columns=BANK_FEATURES)
            bank_clf = models["bank"]
            pred_bank = str(bank_clf.predict(X_visual)[0])
            bank_probs = bank_clf.predict_proba(X_visual)[0]
            top_conf = float(np.max(bank_probs)) * 100.0

            m_b1, m_b2 = st.columns(2)
            m_b1.metric("ธนาคารที่ทำนายได้", pred_bank)
            m_b2.metric("ความมั่นใจ", f"{top_conf:.1f}%")

            render_bank_probability_chart(
                list(bank_clf.classes_),
                bank_probs,
                f"ผลความน่าจะเป็นรายธนาคาร: {uploaded_file.name}",
            )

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
                key="hw2_no_qr_demo_select",
            )
            sample_row = no_qr_df[no_qr_df["Slip_No"] == chosen_slip_no].iloc[0]
            X_sample = pd.DataFrame([[float(sample_row[c]) for c in BANK_FEATURES]], columns=BANK_FEATURES)
            bank_clf = models["bank"]
            demo_pred = str(bank_clf.predict(X_sample)[0])
            demo_probs = bank_clf.predict_proba(X_sample)[0]
            demo_conf = float(np.max(demo_probs)) * 100.0
            actual_cls = str(sample_row["Bank_Class"])

            dc1, dc2, dc3 = st.columns(3)
            dc1.metric("ธนาคารจริง", actual_cls)
            dc2.metric("โมเดลทำนาย", demo_pred)
            dc3.metric("ความมั่นใจ / ผลลัพธ์", f"{demo_conf:.1f}% ({'ถูก' if demo_pred == actual_cls else 'ผิด'})")
            render_bank_probability_chart(
                list(bank_clf.classes_),
                demo_probs,
                f"ผลทำนายสลิปไม่มี QR (เลขที่สลิป {chosen_slip_no})",
            )

    st.divider()
    st.subheader("ทำนายการโอนรวบยอดและกลุ่มพฤติกรรม")

    student_options = [int(s) for s in summary_df["Student_ID"].tolist()]
    student_name_map = {
        int(row["Student_ID"]): f"เลขที่ {int(row['Student_ID']):02d}: {row['Student_Name']} (กลุ่มจริงใน ML_HW1: {row['Cluster_Label']})"
        for _, row in summary_df.iterrows()
    }
    selected_sid = st.selectbox(
        "เลือกนักเรียนจากรายชื่อใน ML_HW1 เพื่อดึงค่าเริ่มต้น (สามารถแก้ตัวเลขด้านล่างเพื่อลองจำลองได้)",
        options=student_options,
        format_func=lambda sid: student_name_map[sid],
        key="hw2_predict_student_selector",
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
        st.markdown("#### 1. รูปแบบการโอน (ปกติ 40 บ. หรือ รวบยอด)")
        st.caption(bin_notice)

        bc1, bc2 = st.columns(2)
        with bc1:
            in_expected_gap = st.number_input(
                "ยอดค้างตามรอบสัปดาห์ (บาท)",
                min_value=0.0,
                max_value=500.0,
                value=float(latest_bin["expected_due_gap"]),
                step=20.0,
                key=f"bin_gap_{selected_sid}",
            )
            in_prev_amt = st.number_input(
                "ยอดโอนครั้งก่อน (บาท)",
                min_value=0.0,
                max_value=500.0,
                value=float(latest_bin["prev_amount"]),
                step=20.0,
                key=f"bin_prev_{selected_sid}",
            )
            in_days_start = st.number_input(
                "จำนวนวันจากวันเริ่มเก็บเงิน",
                min_value=0,
                max_value=120,
                value=int(latest_bin["days_from_start"]),
                step=1,
                key=f"bin_dfs_{selected_sid}",
            )
            in_slip_seq = st.number_input(
                "ครั้งที่โอน",
                min_value=1,
                max_value=20,
                value=int(latest_bin["slip_seq"]),
                step=1,
                key=f"bin_seq_{selected_sid}",
            )
            in_days_prev = st.number_input(
                "ห่างจากครั้งก่อน (วัน)",
                min_value=0.0,
                max_value=120.0,
                value=float(latest_bin["days_since_prev"]),
                step=1.0,
                key=f"bin_dsp_{selected_sid}",
            )
        with bc2:
            in_cum_before = st.number_input(
                "ยอดสะสมก่อนหน้า (บาท)",
                min_value=0.0,
                max_value=1000.0,
                value=float(latest_bin["cum_before"]),
                step=40.0,
                key=f"bin_cum_{selected_sid}",
            )
            in_hour = st.slider(
                "เวลาที่โอน (ชั่วโมง)",
                min_value=0.0,
                max_value=23.99,
                value=float(latest_bin["hour"]),
                step=0.25,
                key=f"bin_hr_{selected_sid}",
            )
            in_dow = st.slider(
                "วันในสัปดาห์ (0=จ. ... 6=อา.)",
                min_value=0,
                max_value=6,
                value=int(latest_bin["day_of_week"]),
                key=f"bin_dow_{selected_sid}",
            )
            in_dom = st.slider(
                "วันที่",
                min_value=1,
                max_value=31,
                value=int(latest_bin["day_of_month"]),
                key=f"bin_dom_{selected_sid}",
            )
            in_qr = st.selectbox(
                "สถานะ QR Code",
                options=[1, 0],
                index=0 if int(latest_bin["qr_valid"]) == 1 else 1,
                format_func=lambda v: "1 (มี QR ผ่านตรวจ)" if v == 1 else "0 (ไม่มี QR / ตรวจไม่ได้)",
                key=f"bin_qr_{selected_sid}",
            )

        bin_row_dict = {
            "hour": float(in_hour),
            "day_of_week": int(in_dow),
            "day_of_month": int(in_dom),
            "is_friday": int(in_dow == 4),
            "is_weekend": int(in_dow >= 5),
            "is_night": int(in_hour >= 18.0 or in_hour < 6.0),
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
        bin_clf = models["bin"]
        bin_pred = int(bin_clf.predict(X_bin_in)[0])
        bin_prob = float(bin_clf.predict_proba(X_bin_in)[0][bin_pred]) * 100.0

        st.success(f"ผลการทำนาย: **{BIN_CLASS_NAMES[bin_pred]}** (ความมั่นใจ {bin_prob:.1f}%)")
        if in_expected_gap > 60.0:
            st.caption("เงื่อนไขที่ใช้ตัดสินใจ: `expected_due_gap > 60.00` -> ทำนายเป็น **รวบยอด (>40 บ.)**")
        elif in_prev_amt <= 60.0:
            st.caption("เงื่อนไขที่ใช้ตัดสินใจ: `expected_due_gap <= 60.00` และ `prev_amount <= 60.00` -> ทำนายเป็น **ปกติ (40 บ.)**")
        else:
            st.caption("เงื่อนไขที่ใช้ตัดสินใจ: `expected_due_gap <= 60.00` และ `prev_amount > 60.00` -> ทำนายเป็น **รวบยอด (>40 บ.)**")

    with col_right:
        st.markdown("#### 2. กลุ่มพฤติกรรมผู้โอน (C0–C3)")
        st.caption(
            f"กลุ่มจริงจาก K-Means (ML_HW1): **{selected_stu_row['Cluster_Label']}** | "
            "ใช้เงื่อนไขกรณีค้างชำระ (`payment_count == 0 -> C3`) ร่วมกับโมเดล `dt_best_behavior_full.pkl`"
        )

        bh1, bh2 = st.columns(2)
        with bh1:
            beh_count = st.number_input(
                "จำนวนครั้งที่โอน (payment_count)",
                min_value=0,
                max_value=20,
                value=int(selected_stu_row["payment_count"]),
                step=1,
                key=f"beh_cnt_{selected_sid}",
            )
            beh_total = st.number_input(
                "ยอดเงินรวม (total_amount, บาท)",
                min_value=0.0,
                max_value=2000.0,
                value=float(selected_stu_row["total_amount"]),
                step=40.0,
                key=f"beh_tot_{selected_sid}",
            )
            beh_avg = st.number_input(
                "ยอดเฉลี่ยต่อครั้ง (avg_amount, บาท)",
                min_value=0.0,
                max_value=500.0,
                value=float(selected_stu_row["avg_amount"]),
                step=10.0,
                key=f"beh_avg_{selected_sid}",
            )
            beh_std = st.number_input(
                "ส่วนเบี่ยงเบนยอดโอน (std_amount)",
                min_value=0.0,
                max_value=300.0,
                value=float(selected_stu_row["std_amount"]),
                step=5.0,
                key=f"beh_std_{selected_sid}",
            )
        with bh2:
            beh_hr = st.slider(
                "เวลาโอนเฉลี่ย (avg_payment_hour)",
                min_value=0.0,
                max_value=23.99,
                value=float(selected_stu_row["avg_payment_hour"]),
                step=0.25,
                key=f"beh_hr_{selected_sid}",
            )
            beh_span = st.number_input(
                "ช่วงวันสลิปแรก-ล่าสุด (active_span_days)",
                min_value=0,
                max_value=120,
                value=int(selected_stu_row["active_span_days"]),
                step=1,
                key=f"beh_span_{selected_sid}",
            )
            beh_qr_rate = st.slider(
                "อัตราส่วนสลิป QR ผ่าน (qr_valid_rate)",
                min_value=0.0,
                max_value=1.0,
                value=float(selected_stu_row["qr_valid_rate"]),
                step=0.05,
                key=f"beh_qrr_{selected_sid}",
            )

        if beh_count == 0:
            st.warning(
                "ผลการทำนายพฤติกรรม: **C3: ยังไม่ชำระ / ค้างติดตาม** "
                "(แยกตามเงื่อนไขกรณีค้างชำระ: `payment_count == 0`)"
            )
        else:
            X_beh_in = pd.DataFrame(
                [
                    [
                        float(beh_count),
                        float(beh_total),
                        float(beh_avg),
                        float(beh_std),
                        float(beh_hr),
                        float(beh_span),
                        float(beh_qr_rate),
                    ]
                ],
                columns=BEH_FEATURES,
            )
            beh_clf = models["behavior_full"]
            beh_pred = int(beh_clf.predict(X_beh_in)[0])
            beh_probs = beh_clf.predict_proba(X_beh_in)[0]
            prob_map = {BEH_CLASS_NAMES[int(cls)]: float(p) * 100.0 for cls, p in zip(beh_clf.classes_, beh_probs)}
            pred_label = BEH_CLASS_NAMES[beh_pred]
            st.success(f"ผลการทำนายพฤติกรรม: **{pred_label}** (ความมั่นใจ {prob_map[pred_label]:.1f}%)")
            st.dataframe(
                pd.DataFrame([{"กลุ่มพฤติกรรม": k, "ความน่าจะเป็น (%)": round(v, 1)} for k, v in prob_map.items()]),
                width="stretch",
                hide_index=True,
            )


# ------------------------------------------------------------------------------
# แท็บที่ 2: ตารางประวัติการโอนและข้อมูลรายบุคคล (ต่อจาก ML_HW1)
# ------------------------------------------------------------------------------
with tab2:
    st.subheader("ตารางประวัติการโอนและสรุปรายคน (ต่อจาก ML_HW1)")
    st.markdown(
        "ดึงข้อมูลตั้งต้นจากงานที่ 1 (`data/slip_transactions.csv` และ `data/student_payment_summary.csv`) "
        "ร่วมกับตารางค่าสี/ขอบภาพที่คำนวณเพิ่มใน `data/slip_image_features.csv`"
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("สลิปทั้งหมด (ML_HW1)", f"{len(tx_df)} ใบ", "ใช้ในโจทย์ Binary 116 ใบ (ตัดสลิป #91 ขาดข้อมูล)")
    k2.metric("จำนวนนักเรียน", f"{len(summary_df)} คน", f"ชำระแล้ว {int((summary_df['has_paid'] == 1).sum())} / ค้าง 1 คน")
    k3.metric("ยอดเงินรวมทั้งหมด", f"{summary_df['total_amount'].sum():,.0f} บาท", "เกณฑ์ห้อง 40 บ./สัปดาห์")
    k4.metric("สลิปที่เก็บค่าสี/ขอบภาพ", f"{len(img_feat_df)} ใบ", f"{len(BANK_FEATURES)} ฟีเจอร์ (รวม 3 ใบไม่มี QR)")

    st.markdown("#### 1) ตารางประวัติการโอนรายสลิป (`data/slip_transactions.csv`)")
    fc1, fc2, fc3 = st.columns([1.4, 1.0, 1.0])
    with fc1:
        search_text = st.text_input("ค้นหาชื่อนักเรียน ธนาคาร หรือเลขที่อ้างอิง", value="", key="hw2_tx_search")
    with fc2:
        bank_opts = ["ทั้งหมด"] + sorted(tx_df["Bank"].dropna().astype(str).unique().tolist())
        chosen_bank = st.selectbox("กรองตามธนาคาร", options=bank_opts, key="hw2_tx_bank")
    with fc3:
        cluster_opts = ["ทั้งหมด"] + sorted(tx_df["Tx_Cluster_Label"].dropna().astype(str).unique().tolist())
        chosen_tx_cluster = st.selectbox("กรองตามกลุ่มรายการจาก ML_HW1", options=cluster_opts, key="hw2_tx_cluster")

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
        "Slip_No",
        "Student_ID",
        "Student_Name",
        "Date",
        "Time",
        "Amount",
        "Bank",
        "QR_Valid",
        "Verification_Status",
        "Tx_Cluster_Label",
    ]
    st.dataframe(filtered_tx[display_tx_cols], width="stretch", hide_index=True)
    st.download_button(
        label="ดาวน์โหลดประวัติสลิปที่กรองแล้ว (.csv)",
        data=filtered_tx[display_tx_cols].to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"),
        file_name="ml_hw2_filtered_slip_transactions.csv",
        mime="text/csv",
        key="hw2_dl_tx",
    )

    st.markdown("#### 2) สรุปรายบุคคล เทียบกับผลทำนาย Decision Tree (4-Fold OOF)")
    merged_stu = summary_df.merge(
        beh_cv4_df[["Student_ID", "OOF_Pred_Baseline", "OOF_Pred_Tuned", "Correct_Tuned"]],
        on="Student_ID",
        how="left",
    )
    cluster_id_to_text = {0: BEH_CLASS_NAMES[0], 1: BEH_CLASS_NAMES[1], 2: BEH_CLASS_NAMES[2], 3: "C3: ยังไม่ชำระ / ค้างติดตาม"}
    merged_stu["ผลทำนาย (Decision Tree)"] = merged_stu.apply(
        lambda r: "C3 (ยังไม่ชำระ)"
        if int(r["payment_count"]) == 0
        else cluster_id_to_text.get(int(r["OOF_Pred_Tuned"]), "-"),
        axis=1,
    )
    merged_stu["ตรงกับ ML_HW1"] = merged_stu.apply(
        lambda r: True if int(r["payment_count"]) == 0 else bool(r["Correct_Tuned"]),
        axis=1,
    )
    stu_view_cols = [
        "Student_ID",
        "Student_Name",
        "payment_count",
        "total_amount",
        "avg_amount",
        "active_span_days",
        "qr_valid_rate",
        "Cluster_Label",
        "ผลทำนาย (Decision Tree)",
        "ตรงกับ ML_HW1",
    ]
    st.dataframe(merged_stu[stu_view_cols], width="stretch", hide_index=True)
    st.download_button(
        label="ดาวน์โหลดตารางสรุปรายคน + ผลทำนาย (.csv)",
        data=merged_stu[stu_view_cols].to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"),
        file_name="ml_hw2_student_behavior_oof.csv",
        mime="text/csv",
        key="hw2_dl_stu",
    )

    with st.expander("ดูตัวอย่างตารางค่าสีและขอบภาพ 28 ฟีเจอร์ (data/slip_image_features.csv)"):
        preview_feat_cols = [
            "Slip_No",
            "Student_ID",
            "QR_Valid",
            "Bank",
            "Bank_Class",
            "r_mean",
            "g_mean",
            "b_mean",
            "pct_green",
            "pct_blue",
            "pct_purple",
            "pct_pink",
            "edge_density",
        ]
        st.dataframe(img_feat_df[preview_feat_cols], width="stretch", hide_index=True)


# ------------------------------------------------------------------------------
# แท็บที่ 3: ทดลองปรับค่าพารามิเตอร์ Decision Tree แบบโต้ตอบ
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("ทดลองปรับค่าพารามิเตอร์ Decision Tree")
    st.caption(
        "ปรับเกณฑ์แบ่งข้อมูล, max_depth, min_samples_leaf และ min_samples_split "
        "เพื่อดูผลต่อ Train, Test/OOF, Confusion Matrix และรูปต้นไม้"
    )

    task_labels = {
        "bin": "1. ปกติ 40 บ. vs รวบยอด (Train 92 / Test 24)",
        "behavior": "2. กลุ่มพฤติกรรม C0–C2 (4-Fold CV, 25 คน + แยก C3)",
        "bank": "3. ธนาคาร 5 กลุ่มจากภาพ (Train 93 / Test 24)",
    }
    chosen_task = st.radio(
        "เลือกโจทย์ที่ต้องการทดลองปรับค่า",
        options=["bin", "behavior", "bank"],
        format_func=lambda k: task_labels[k],
        horizontal=True,
        key="hw2_interactive_task",
    )

    best_row = tables["best_params"][tables["best_params"]["task"] == chosen_task].iloc[0]
    default_crit = str(best_row["criterion"])
    default_depth = int(best_row["max_depth"]) if pd.notna(best_row["max_depth"]) else 3
    default_leaf = int(best_row["min_samples_leaf"])
    default_split = int(best_row["min_samples_split"])

    crit_choices = ["gini", "entropy", "log_loss"]
    p1, p2, p3, p4, p5 = st.columns([1.0, 1.0, 1.1, 1.0, 1.0])
    with p1:
        ctrl_crit = st.selectbox(
            "เกณฑ์การแบ่ง (criterion)",
            options=crit_choices,
            index=crit_choices.index(default_crit) if default_crit in crit_choices else 0,
            key=f"hw2_ctrl_crit_{chosen_task}",
        )
    with p2:
        ctrl_unlimited = st.checkbox(
            "ไม่จำกัดความลึก (None)",
            value=False,
            key=f"hw2_ctrl_unlim_{chosen_task}",
            help="เปิดดูกรณีต้นไม้แตกกิ่งจนสุดแบบค่าเริ่มต้น (มักเกิด Overfitting)",
        )
    with p3:
        ctrl_depth = st.slider(
            "max_depth",
            min_value=1,
            max_value=12,
            value=default_depth,
            disabled=ctrl_unlimited,
            key=f"hw2_ctrl_depth_{chosen_task}",
        )
    with p4:
        ctrl_leaf = st.slider(
            "min_samples_leaf",
            min_value=1,
            max_value=10,
            value=default_leaf,
            key=f"hw2_ctrl_leaf_{chosen_task}",
        )
    with p5:
        ctrl_split = st.slider(
            "min_samples_split",
            min_value=2,
            max_value=15,
            value=default_split,
            key=f"hw2_ctrl_split_{chosen_task}",
        )

    effective_depth = None if ctrl_unlimited else int(ctrl_depth)
    clf_params = {
        "criterion": ctrl_crit,
        "max_depth": effective_depth,
        "min_samples_leaf": int(ctrl_leaf),
        "min_samples_split": int(ctrl_split),
        "random_state": RANDOM_STATE,
    }
    live_clf = DecisionTreeClassifier(**clf_params)
    spec = TASK_SPECS[chosen_task]

    if chosen_task == "behavior":
        X_full = full_beh_df[BEH_FEATURES].copy()
        y_full = full_beh_df["Cluster"].copy()
        live_clf.fit(X_full, y_full)
        train_acc = float(accuracy_score(y_full, live_clf.predict(X_full)))

        cv4 = StratifiedKFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE)
        y_eval_pred = cross_val_predict(DecisionTreeClassifier(**clf_params), X_full, y_full, cv=cv4)
        y_eval_true = y_full.to_numpy()
        eval_metrics = compute_metrics(y_eval_true, y_eval_pred)
        eval_badge_label = "4-Fold OOF Accuracy (25 คน)"
        cm_title = "Confusion Matrix (4-Fold CV OOF, 25 คน + แยก C3)"
        tree_title = "Decision Tree กลุ่มพฤติกรรม C0–C2 (ฝึกจาก 25 คนที่ชำระแล้ว)"
    else:
        X_tr, X_te, y_tr, y_te = get_cached_task_splits(chosen_task)
        live_clf.fit(X_tr, y_tr)
        train_acc = float(accuracy_score(y_tr, live_clf.predict(X_tr)))
        y_eval_true = y_te.to_numpy()
        y_eval_pred = live_clf.predict(X_te)
        eval_metrics = compute_metrics(y_eval_true, y_eval_pred)
        eval_badge_label = f"Test Accuracy ({len(y_te)} แถว)"
        cm_title = f"Confusion Matrix — {spec['short_label']}"
        tree_title = f"Decision Tree — {spec['short_label']}"

    overfit_gap = train_acc - eval_metrics["accuracy"]
    gap_status = "เสี่ยง Overfitting สูง" if overfit_gap >= 0.12 else "สมดุลดี (ไม่จำข้อสอบ)"

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Train Accuracy", f"{train_acc * 100:.2f}%")
    m2.metric(eval_badge_label, f"{eval_metrics['accuracy'] * 100:.2f}%")
    m3.metric("Macro F1-score", f"{eval_metrics['f1_macro']:.4f}")
    m4.metric("ความลึก / จำนวนใบ", f"Depth {live_clf.get_depth()} / {live_clf.get_n_leaves()} ใบ")
    m5.metric("Train - Test Gap", f"{overfit_gap * 100:+.2f}%", gap_status, delta_color="inverse")

    if chosen_task == "behavior":
        st.info(
            "หมายเหตุ: นักเรียนเลขที่ 22 (`payment_count == 0`, กลุ่ม `C3`) "
            "ถูกแยกออกก่อนเพราะมีเพียง 1 คน จึงไม่นำเข้า `StratifiedKFold`"
        )

    col_cm, col_tree = st.columns([1.0, 1.55])
    with col_cm:
        render_interactive_confusion_matrix(
            y_eval_true,
            y_eval_pred,
            labels=spec["class_values"],
            display_names=spec["class_names"],
            title=cm_title,
        )
    with col_tree:
        render_interactive_tree_plot(
            live_clf,
            feature_names=spec["features"],
            class_names=spec["class_names"],
            title=tree_title,
        )

    with st.expander("ดูข้อความกฎ If-Else ของต้นไม้ชุดนี้"):
        st.code(export_text(live_clf, feature_names=spec["features"], decimals=2), language="text")


# ------------------------------------------------------------------------------
# แท็บที่ 4: ตารางผลการประเมิน กฎ If-Else และกราฟผลลัพธ์ทั้งหมด
# ------------------------------------------------------------------------------
with tab4:
    st.subheader("ผลการประเมินและกราฟทั้งหมด")

    h1, h2, h3 = st.columns(3)
    with h1:
        st.info(
            "**1. ข้อมูลที่ใช้ (ต่อยอดจาก ML_HW1)**\n\n"
            "นำโครงสร้างตารางข้อมูลเชิงเวลาจาก "
            "[Household Electric Power Consumption (Kaggle)](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set) "
            "และ [Smart Meters in London (Kaggle)](https://www.kaggle.com/datasets/jeanmidev/smart-meters-in-london) "
            "มาประยุกต์กับข้อมูลสลิปเงินห้อง 26 คน และตัดคอลัมน์เฉลยกับขนาดหน้าจอออก"
        )
    with h2:
        st.warning(
            "**2. ข้อมูลที่ขาด (สลิปที่ 91)**\n\n"
            "พบสลิปที่ขาดวันที่และยอดเงิน 1 ใบ (`Slip_No=91`) จึงตัดออกเฉพาะโจทย์รูปแบบการโอน (`N=116`) "
            "ส่วนโจทย์จำแนกธนาคารจากภาพยังใช้ครบทั้ง **117 ใบ**"
        )
    with h3:
        st.success(
            "**3. สลิปที่ไม่มี QR Code (3/3)**\n\n"
            "สลิปที่ไม่มี QR Code ทั้ง 3 ใบ (`Slip_No 12, 95, 97` — Krungthai) "
            "ถูกจำแนกถูกทั้งหมด **100%** จากค่าสีและขอบภาพล้วน"
        )

    st.markdown("#### ตารางเปรียบเทียบ Baseline vs Tuned (`outputs/tables/06_compare_models.csv`)")
    st.dataframe(tables["compare"], width="stretch", hide_index=True)

    st.markdown("#### ผลทดสอบเพิ่มเติม (GroupKFold, แบ่งตามเวลา, LOOCV, สลิปไม่มี QR)")
    st.dataframe(tables["robust"], width="stretch", hide_index=True)

    ec1, ec2, ec3 = st.columns(3)
    with ec1:
        with st.expander("พารามิเตอร์ที่เหมาะสมจาก GridSearchCV"):
            st.dataframe(tables["best_params"], width="stretch", hide_index=True)
    with ec2:
        with st.expander("ผลประเมินรายคลาส (Precision / Recall / F1)"):
            st.dataframe(tables["report_all"], width="stretch", hide_index=True)
    with ec3:
        with st.expander("ข้อความกฎการตัดสินใจทั้งหมด (outputs/tree_rules.txt)"):
            st.code(tree_rules_txt, language="text")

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
