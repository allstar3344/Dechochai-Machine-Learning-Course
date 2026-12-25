"""
เว็บแอปพลิเคชันตรวจสอบสลิปเงินห้องและวิเคราะห์จัดกลุ่มพฤติกรรม (Streamlit Dashboard)

ส่วนประกอบหลักของไฟล์นี้:
- แท็บ 1: อัปโหลดรูปสลิปใหม่ ตรวจสอบ QR/OCR/ผู้รับ/สลิปซ้ำ แก้ไขยืนยัน และบันทึกลงไฟล์ CSV
- แท็บ 2: ดูตารางประวัติการโอนทั้งหมด ตารางสรุปรายบุคคล 26 คน ค้นหา กรอง และดาวน์โหลด CSV
- แท็บ 3: ทดลองปรับค่า K สำหรับ K-Means Clustering แบบโต้ตอบ พร้อมดูกราฟและตัวชี้วัด ML
"""

# ==============================================================================
# ส่วนที่ 1: นำเข้าไลบรารีและโมดูลภายในโปรเจกต์
# ==============================================================================
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from PIL import Image

# เพิ่มโฟลเดอร์ ML_HW1 เข้าสู่ sys.path เพื่อให้เรียกใช้โมดูลใน src/ ได้
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.batch_extract import rebuild_student_summary
from src.clustering_analysis import (
    run_full_analysis,
    run_student_clustering,
)
from src.config import (
    EVAL_SUMMARY_JSON,
    FIGURES_DIR,
    SUMMARY_CSV,
    TRANSACTIONS_CSV,
    ensure_project_dirs,
    setup_thai_matplotlib,
)
from src.slip_reader import load_roster, verify_single_slip


# ==============================================================================
# ส่วนที่ 2: ตั้งค่าหน้าเว็บและฟังก์ชันช่วยโหลดข้อมูลจาก CSV
# ==============================================================================
st.set_page_config(
    page_title="ระบบตรวจสอบสลิปเงินห้อง & ML Clustering",
    page_icon="💳",
    layout="wide",
)
ensure_project_dirs()
setup_thai_matplotlib()


def load_dataframes() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """โหลดข้อมูลทะเบียนนักเรียน ประวัติการโอน และตารางสรุปยอดรายบุคคล"""
    roster_df = load_roster()
    tx_df = (
        pd.read_csv(TRANSACTIONS_CSV, encoding="utf-8-sig", dtype={"Bank_Code": str})
        if TRANSACTIONS_CSV.exists()
        else pd.DataFrame()
    )
    summary_df = (
        pd.read_csv(SUMMARY_CSV, encoding="utf-8-sig")
        if SUMMARY_CSV.exists()
        else pd.DataFrame()
    )
    return roster_df, tx_df, summary_df


roster_df, tx_df, summary_df = load_dataframes()

st.title("💳 ระบบตรวจสอบสลิปเงินห้อง และจัดกลุ่มพฤติกรรมการชำระเงิน (ML_HW1)")
st.caption(
    "อ่านสลิปด้วย Mini-QR (EMVCo + CRC-16) และ Tesseract OCR (ไทย+อังกฤษ) "
    "พร้อมบันทึกตาราง CSV และวิเคราะห์จัดกลุ่มพฤติกรรมด้วย K-Means / Agglomerative / DBSCAN"
)


# ==============================================================================
# ส่วนที่ 3: สร้าง 3 แท็บหลักของระบบ
# ==============================================================================
tab1, tab2, tab3 = st.tabs(
    [
        "1️⃣ ตรวจสอบและบันทึกสลิปใหม่",
        "2️⃣ ตารางประวัติการโอนและยอดเงินห้อง",
        "3️⃣ วิเคราะห์จัดกลุ่ม (ML Clustering) และผลประเมิน",
    ]
)


# ------------------------------------------------------------------------------
# แท็บ 1: อัปโหลดรูปสลิป ตรวจสอบอัตโนมัติ และบันทึกลงตาราง CSV
# ------------------------------------------------------------------------------
with tab1:
    st.subheader("อัปโหลดรูปภาพสลิปเพื่อตรวจสอบและบันทึกลงตาราง CSV")
    uploaded_files = st.file_uploader(
        "เลือกรูปสลิปโอนเงิน (.jpg, .jpeg, .png, .webp) สามารถเลือกได้หลายไฟล์",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        student_options = [
            f"{int(r['Student_ID']):02d} - {r['Full_Name']}"
            for _, r in roster_df.sort_values("Student_ID").iterrows()
        ]

        for idx, up_file in enumerate(uploaded_files):
            st.markdown("---")
            col_img, col_info = st.columns([1, 2])
            raw_bytes = up_file.getvalue()

            with col_img:
                st.image(Image.open(up_file), caption=up_file.name, width="stretch")

            # รันตัวตรวจสอบสลิป (เก็บผลไว้ใน session_state เพื่อไม่ต้อง OCR ซ้ำทุกครั้งที่กดแก้ฟอร์ม)
            cache_key = f"scan_{up_file.name}_{len(raw_bytes)}"
            if cache_key not in st.session_state:
                with st.spinner(f"กำลังสแกน QR และ OCR สำหรับ {up_file.name}..."):
                    st.session_state[cache_key] = verify_single_slip(
                        raw_bytes,
                        roster_df=roster_df,
                        existing_df=tx_df,
                        file_name=up_file.name,
                    )
            res = st.session_state[cache_key]

            with col_info:
                # แสดงป้ายสถานะผลการตรวจสอบ
                if res["Is_Duplicate"]:
                    st.error(f"⚠️ สถานะ: {res['Verification_Status']}")
                elif not res["Receiver_Valid"]:
                    st.warning(f"⚠️ สถานะ: {res['Verification_Status']}")
                elif res["QR_Valid"]:
                    st.success(f"✅ สถานะ: {res['Verification_Status']}")
                else:
                    st.info(f"ℹ️ สถานะ: {res['Verification_Status']}")

                m1, m2, m3 = st.columns(3)
                m1.metric("QR Code", "ผ่าน (CRC OK)" if res["CRC_Valid"] else ("พบ QR" if res["QR_Found"] else "ไม่พบ QR"))
                m2.metric("ผู้รับเงินห้อง", "ถูกต้อง (พรรวษา)" if res["Receiver_Valid"] else "ไม่ชัดเจน")
                m3.metric("ความมั่นใจชื่อ", f"{res['Match_Confidence']*100:.1f}%")

                # ฟอร์มให้ผู้ใช้ตรวจสอบและแก้ไขข้อมูลก่อนบันทึกลง CSV
                with st.form(key=f"save_form_{idx}_{cache_key}"):
                    default_idx = 0
                    if res["OCR_Predicted_Student_ID"] is not None:
                        target_prefix = f"{int(res['OCR_Predicted_Student_ID']):02d} - "
                        for opt_i, opt in enumerate(student_options):
                            if opt.startswith(target_prefix):
                                default_idx = opt_i
                                break

                    selected_stu = st.selectbox("ชื่อผู้โอน (เทียบทะเบียนห้อง)", student_options, index=default_idx)
                    c1, c2, c3 = st.columns(3)
                    in_date = c1.text_input("วันที่ (YYYY-MM-DD)", value=res["Date"] or "")
                    in_time = c2.text_input("เวลา (HH:MM)", value=res["Time"] or "")
                    in_amt = c3.number_input(
                        "จำนวนเงิน (บาท)",
                        min_value=0.0,
                        value=float(res["Amount"] if res["Amount"] is not None else 40.0),
                        step=10.0,
                    )
                    c4, c5 = st.columns(2)
                    in_bank = c4.text_input("ธนาคาร/แอป", value=res["Bank"] or "")
                    in_ref = c5.text_input("เลขที่อ้างอิง", value=res["Ref_ID"] or "")

                    submitted = st.form_submit_button("💾 บันทึกรายการนี้ลงตาราง CSV")
                    if submitted:
                        sid = int(selected_stu.split(" - ")[0])
                        sname = selected_stu.split(" - ", 1)[1]
                        hour_val = None
                        if ":" in in_time:
                            try:
                                hh, mm = in_time.split(":")[:2]
                                hour_val = round(int(hh) + int(mm) / 60.0, 2)
                            except Exception:
                                hour_val = None

                        next_no = int(tx_df["Slip_No"].max()) + 1 if not tx_df.empty else 1
                        new_row = {
                            "Slip_No": next_no,
                            "Student_ID": sid,
                            "Student_Name": sname,
                            "Date": in_date.strip(),
                            "Time": in_time.strip(),
                            "Hour": hour_val,
                            "Amount": float(in_amt),
                            "Bank": in_bank.strip(),
                            "Bank_Code": res["Bank_Code"],
                            "Ref_ID": in_ref.strip(),
                            "QR_Found": res["QR_Found"],
                            "QR_Valid": res["QR_Valid"],
                            "CRC_Valid": res["CRC_Valid"],
                            "Receiver_Valid": res["Receiver_Valid"],
                            "Is_Duplicate": res["Is_Duplicate"],
                            "Verification_Status": res["Verification_Status"],
                            "OCR_Predicted_Student_ID": res["OCR_Predicted_Student_ID"],
                            "OCR_Predicted_Name": res["OCR_Predicted_Name"],
                            "OCR_Match_Correct": res["OCR_Predicted_Student_ID"] == sid,
                            "Match_Confidence": res["Match_Confidence"],
                            "Raw_Sender_Text": res["Raw_Sender_Text"],
                            "File_Name": up_file.name,
                            "Image_SHA256": res["Image_SHA256"],
                        }
                        updated_tx = pd.concat([tx_df, pd.DataFrame([new_row])], ignore_index=True)
                        updated_tx.to_csv(TRANSACTIONS_CSV, index=False, encoding="utf-8-sig")
                        rebuild_student_summary(updated_tx, roster_df)
                        run_full_analysis()
                        st.success(f"บันทึกสลิปของ {sname} ยอด {in_amt:.2f} บาท เรียบร้อยแล้ว!")
                        st.rerun()
    else:
        st.info("อัปโหลดรูปสลิปด้านบนเพื่อทดสอบระบบอ่าน QR Code / OCR และบันทึกลงฐานข้อมูล CSV")


# ------------------------------------------------------------------------------
# แท็บ 2: ตารางประวัติการโอนทั้งหมดและสรุปยอดรายบุคคล 26 คน
# ------------------------------------------------------------------------------
with tab2:
    st.subheader("ตารางบันทึกการโอนเงินห้องและสรุปยอดรายบุคคล")
    if tx_df.empty or summary_df.empty:
        st.warning("ยังไม่มีข้อมูลตาราง CSV กรุณารัน `python src/batch_extract.py` ก่อน")
    else:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("จำนวนสลิปทั้งหมด", f"{len(tx_df):,} ใบ")
        k2.metric("ยอดเงินรวมทั้งหมด", f"{pd.to_numeric(tx_df['Amount'], errors='coerce').sum():,.2f} บาท")
        k3.metric("นักเรียนที่ชำระแล้ว", f"{int(summary_df['has_paid'].sum())}/{len(summary_df)} คน")
        k4.metric("อัตรา QR ผ่านตรวจ", f"{tx_df['QR_Valid'].mean()*100:.1f}%")

        st.markdown("#### 🔍 ค้นหาประวัติสลิปรายรายการ (คล้ายตารางรายเวลาในชุดข้อมูลอ้างอิง)")
        f1, f2, f3 = st.columns(3)
        search_name = f1.text_input("ค้นหาชื่อผู้โอน / เลขที่อ้างอิง", "")
        bank_list = ["ทั้งหมด"] + sorted(tx_df["Bank"].dropna().astype(str).unique().tolist())
        sel_bank = f2.selectbox("กรองตามธนาคาร", bank_list)
        date_list = ["ทั้งหมด"] + sorted([d for d in tx_df["Date"].dropna().astype(str).unique() if d])
        sel_date = f3.selectbox("กรองตามวันที่โอน", date_list)

        filtered_tx = tx_df.copy()
        if search_name.strip():
            q = search_name.strip()
            filtered_tx = filtered_tx[
                filtered_tx["Student_Name"].astype(str).str.contains(q, case=False, na=False)
                | filtered_tx["Ref_ID"].astype(str).str.contains(q, case=False, na=False)
            ]
        if sel_bank != "ทั้งหมด":
            filtered_tx = filtered_tx[filtered_tx["Bank"] == sel_bank]
        if sel_date != "ทั้งหมด":
            filtered_tx = filtered_tx[filtered_tx["Date"] == sel_date]

        display_cols = [
            "Slip_No", "Student_ID", "Student_Name", "Date", "Time",
            "Amount", "Bank", "Ref_ID", "QR_Valid", "Receiver_Valid",
            "Verification_Status",
        ]
        avail_cols = [c for c in display_cols if c in filtered_tx.columns]
        st.dataframe(filtered_tx[avail_cols], width="stretch", height=340)

        st.download_button(
            "⬇️ ดาวน์โหลดตารางประวัติการโอน (slip_transactions.csv)",
            data=TRANSACTIONS_CSV.read_bytes(),
            file_name="slip_transactions.csv",
            mime="text/csv",
        )

        st.markdown("#### 👥 ตารางสรุปยอดเงินสะสมรายคน (ครบทั้ง 26 คน)")
        st.dataframe(summary_df, width="stretch", height=340)
        st.download_button(
            "⬇️ ดาวน์โหลดตารางสรุปรายคน (student_payment_summary.csv)",
            data=SUMMARY_CSV.read_bytes(),
            file_name="student_payment_summary.csv",
            mime="text/csv",
        )


# ------------------------------------------------------------------------------
# แท็บ 3: วิเคราะห์จัดกลุ่มพฤติกรรมการชำระเงิน (ML Clustering) และผลประเมิน
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("จัดกลุ่มพฤติกรรมผู้โอนด้วย Machine Learning และประเมินประสิทธิภาพ")
    if summary_df.empty:
        st.warning("ยังไม่มีข้อมูลสำหรับจัดกลุ่ม กรุณารัน `python src/batch_extract.py` ก่อน")
    else:
        col_ctrl, col_info = st.columns([1, 3])
        with col_ctrl:
            k_choice = st.slider("เลือกจำนวนกลุ่ม K (K-Means)", min_value=2, max_value=6, value=4)
            reclustered_df, k_eval_df, meta = run_student_clustering(summary_df, k_override=k_choice)
            chosen_row = k_eval_df[k_eval_df["K"] == k_choice].iloc[0]
            st.metric("Silhouette Score", f"{chosen_row['Silhouette']:.4f}")
            st.metric("Davies-Bouldin Index", f"{chosen_row['Davies_Bouldin']:.4f}")
            st.metric("Calinski-Harabasz", f"{chosen_row['Calinski_Harabasz']:.2f}")

        with col_info:
            fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
            palette = sns.color_palette("tab10", k_choice)
            for idx, cid in enumerate(sorted(reclustered_df["Cluster"].unique())):
                sub = reclustered_df[reclustered_df["Cluster"] == cid]
                lbl = sub["Cluster_Label"].iloc[0]
                axes[0].scatter(sub["PCA_1"], sub["PCA_2"], s=95, color=palette[idx], edgecolor="black", label=f"C{cid}: {lbl}")
                for _, r in sub.iterrows():
                    axes[0].text(r["PCA_1"] + 0.07, r["PCA_2"] + 0.05, f"{int(r['Student_ID']):02d}", fontsize=8)
                axes[1].scatter(sub["payment_count"], sub["total_amount"], s=95, color=palette[idx], edgecolor="black", label=f"C{cid}: {lbl}")
                for _, r in sub.iterrows():
                    axes[1].text(r["payment_count"] + 0.08, r["total_amount"] + 2, f"{int(r['Student_ID']):02d}", fontsize=8)
            axes[0].set_title(f"PCA 2D Clusters (K={k_choice})")
            axes[0].set_xlabel("PCA 1")
            axes[0].set_ylabel("PCA 2")
            axes[0].legend(fontsize=7.5)
            axes[1].set_title("จำนวนครั้งที่โอน vs ยอดเงินรวม")
            axes[1].set_xlabel("จำนวนครั้ง (ใบ)")
            axes[1].set_ylabel("ยอดรวม (บาท)")
            axes[1].legend(fontsize=7.5)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        st.markdown("#### 📊 ตารางเปรียบเทียบอัลกอริทึมจัดกลุ่ม (K-Means vs Agglomerative vs DBSCAN)")
        st.dataframe(pd.DataFrame(meta["algorithm_comparison"]), width="stretch")

        st.markdown("#### 👥 สรุปสมาชิกและค่าเฉลี่ยในแต่ละกลุ่มพฤติกรรม")
        st.dataframe(pd.DataFrame(meta["cluster_profiles"]), width="stretch")

        if EVAL_SUMMARY_JSON.exists():
            eval_data = json.loads(EVAL_SUMMARY_JSON.read_text(encoding="utf-8"))
            st.markdown("#### ✅ ผลการประเมินความแม่นยำระบบตรวจสลิป (Accuracy, Precision, Recall, F1-score)")
            sid_m = eval_data["slip_verification"]["sender_identification"]
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("Accuracy (ระบุชื่อผู้โอน)", f"{sid_m['accuracy']*100:.2f}%")
            e2.metric("Precision (Weighted)", f"{sid_m['precision_weighted']*100:.2f}%")
            e3.metric("Recall (Weighted)", f"{sid_m['recall_weighted']*100:.2f}%")
            e4.metric("F1-score (Weighted)", f"{sid_m['f1_weighted']*100:.2f}%")

        st.markdown("#### 🖼️ แผนภาพสรุปผลการทดลองทั้งหมด")
        fig_files = sorted(FIGURES_DIR.glob("*.png"))
        if fig_files:
            cols = st.columns(2)
            for i, fpath in enumerate(fig_files):
                with cols[i % 2]:
                    st.image(str(fpath), caption=fpath.name, width="stretch")
