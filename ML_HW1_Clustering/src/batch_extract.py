"""
สคริปต์ประมวลผลสลิปเงินห้องแบบยกชุด (Batch Slip Extraction)

หน้าที่หลักของไฟล์นี้:
1. สแกนโฟลเดอร์สลิปจริงทั้ง 26 โฟลเดอร์ (117 รูป) และสร้าง data/student_roster.csv
2. อ่านข้อมูลจากสลิปแต่ละใบด้วย QR + OCR (ไม่แอบใช้ชื่อโฟลเดอร์ในการทายชื่อ เพื่อวัดความแม่นยำจริง)
3. บันทึกตารางรายการโอนทั้งหมดลง data/slip_transactions.csv (คล้ายโครงสร้างตารางรายเวลาใน Kaggle)
4. สรุปยอดสะสมรายคนครบทั้ง 26 คน ลง data/student_payment_summary.csv
5. รายงานสถิติความแม่นยำของการอ่าน QR, จำนวนเงิน, วันที่, และชื่อผู้โอน
"""

# ==============================================================================
# ส่วนที่ 1: นำเข้าไลบรารีและโมดูลภายในโปรเจกต์
# ==============================================================================
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

# เพิ่มโฟลเดอร์ ML_HW1 เข้าสู่ sys.path เพื่อให้รันไฟล์นี้ได้โดยตรงจากทุกที่
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DEFAULT_SLIP_FOLDER,
    SUMMARY_CSV,
    TRANSACTIONS_CSV,
    ensure_project_dirs,
)
from src.slip_reader import (
    SUPPORTED_IMAGE_EXTS,
    build_roster_from_folder,
    verify_single_slip,
)


# ==============================================================================
# ส่วนที่ 2: ฟังก์ชันสร้างตารางสรุปรายคน (รวมคนที่ยังไม่เคยโอน)
# ==============================================================================
def rebuild_student_summary(
    transactions_df: pd.DataFrame, roster_df: pd.DataFrame
) -> pd.DataFrame:
    """
    รวมยอดการโอนเงินจากตาราง slip_transactions.csv แยกตามรายชื่อนักเรียนทั้ง 26 คน
    (รักษาคนที่ยังไม่เคยโอนไว้ด้วย 0 ครั้ง, 0 บาท เพื่อให้ครบทั้งห้อง)
    """
    df = transactions_df.copy()
    if not df.empty:
        df["Amount_Num"] = pd.to_numeric(df["Amount"], errors="coerce").fillna(0.0)
        df["Hour_Num"] = pd.to_numeric(df["Hour"], errors="coerce")
        df["Date_Parsed"] = pd.to_datetime(df["Date"], errors="coerce")
        df["QR_Valid_Num"] = df["QR_Valid"].astype(bool).astype(float)

    summary_rows: List[Dict[str, Any]] = []
    for _, stu in roster_df.sort_values("Student_ID").iterrows():
        sid = int(stu["Student_ID"])
        sub = df[df["Student_ID"] == sid] if not df.empty else pd.DataFrame()

        if sub.empty:
            summary_rows.append(
                {
                    "Student_ID": sid,
                    "Student_Name": stu["Full_Name"],
                    "payment_count": 0,
                    "total_amount": 0.0,
                    "avg_amount": 0.0,
                    "std_amount": 0.0,
                    "min_amount": 0.0,
                    "max_amount": 0.0,
                    "avg_payment_hour": None,
                    "first_payment_date": "",
                    "last_payment_date": "",
                    "active_span_days": 0,
                    "qr_valid_rate": 0.0,
                    "banks_used": "",
                    "has_paid": 0,
                }
            )
            continue

        valid_dates = sub["Date_Parsed"].dropna()
        first_dt = valid_dates.min().strftime("%Y-%m-%d") if not valid_dates.empty else ""
        last_dt = valid_dates.max().strftime("%Y-%m-%d") if not valid_dates.empty else ""
        span_days = int((valid_dates.max() - valid_dates.min()).days) if len(valid_dates) >= 2 else 0

        amounts = sub["Amount_Num"]
        std_amt = float(amounts.std(ddof=0)) if len(amounts) > 1 else 0.0
        avg_hour = sub["Hour_Num"].dropna().mean()
        banks_str = ", ".join(sorted(sub["Bank"].dropna().astype(str).unique()))

        summary_rows.append(
            {
                "Student_ID": sid,
                "Student_Name": stu["Full_Name"],
                "payment_count": int(len(sub)),
                "total_amount": round(float(amounts.sum()), 2),
                "avg_amount": round(float(amounts.mean()), 2),
                "std_amount": round(std_amt, 2),
                "min_amount": round(float(amounts.min()), 2),
                "max_amount": round(float(amounts.max()), 2),
                "avg_payment_hour": round(float(avg_hour), 2) if pd.notna(avg_hour) else None,
                "first_payment_date": first_dt,
                "last_payment_date": last_dt,
                "active_span_days": span_days,
                "qr_valid_rate": round(float(sub["QR_Valid_Num"].mean()), 3),
                "banks_used": banks_str,
                "has_paid": 1,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(SUMMARY_CSV, index=False, encoding="utf-8-sig")
    return summary_df


# ==============================================================================
# ส่วนที่ 3: สแกนโฟลเดอร์สลิปจริงทั้งหมดและบันทึกผลเป็นไฟล์ CSV
# ==============================================================================
def run_batch_extraction(slip_folder: Path = DEFAULT_SLIP_FOLDER) -> pd.DataFrame:
    """
    อ่านรูปสลิปทั้งหมดในโฟลเดอร์อ้างอิง ตรวจสอบทีละใบ และบันทึกผลเป็นตาราง CSV
    """
    ensure_project_dirs()
    if not slip_folder.exists():
        raise FileNotFoundError(f"ไม่พบโฟลเดอร์สลิป: {slip_folder}")

    # สร้าง/อัปเดตทะเบียนรายชื่อ 26 คนจากโฟลเดอร์ย่อย
    roster_df = build_roster_from_folder(slip_folder, save_csv=True)
    print(f"พบรายชื่อนักเรียนในทะเบียนทั้งหมด: {len(roster_df)} คน")

    # รวบรวมไฟล์ภาพทั้งหมดเรียงตามเลขที่นักเรียนและชื่อไฟล์
    image_tasks: List[tuple[int, str, Path]] = []
    for _, stu in roster_df.sort_values("Student_ID").iterrows():
        stu_dir = slip_folder / str(stu["Folder_Name"])
        if not stu_dir.exists():
            continue
        files = sorted(
            [
                f
                for f in stu_dir.iterdir()
                if f.is_file() and f.suffix.lower() in SUPPORTED_IMAGE_EXTS
            ],
            key=lambda p: p.name,
        )
        for f in files:
            image_tasks.append((int(stu["Student_ID"]), str(stu["Full_Name"]), f))

    print(f"พบรูปภาพสลิปทั้งหมด: {len(image_tasks)} ใบ กำลังเริ่มสแกน QR และ OCR...")
    t0 = time.time()

    records: List[Dict[str, Any]] = []
    seen_refs: set[str] = set()
    seen_hashes: set[str] = set()

    for idx, (true_sid, true_name, img_path) in enumerate(image_tasks, start=1):
        res = verify_single_slip(img_path, roster_df=roster_df, file_name=img_path.name)

        # ตรวจสลิปซ้ำภายในชุดข้อมูลเดียวกัน
        ref = res["Ref_ID"]
        ihash = res["Image_SHA256"]
        is_dup = (bool(ref) and ref in seen_refs) or (ihash in seen_hashes)
        if ref:
            seen_refs.add(ref)
        seen_hashes.add(ihash)

        pred_sid = res["OCR_Predicted_Student_ID"]
        ocr_correct = pred_sid == true_sid

        records.append(
            {
                "Slip_No": idx,
                "Student_ID": true_sid,
                "Student_Name": true_name,
                "Date": res["Date"],
                "Time": res["Time"],
                "Hour": res["Hour"],
                "Amount": res["Amount"],
                "Bank": res["Bank"],
                "Bank_Code": res["Bank_Code"],
                "Ref_ID": ref,
                "QR_Found": res["QR_Found"],
                "QR_Valid": res["QR_Valid"],
                "CRC_Valid": res["CRC_Valid"],
                "Receiver_Valid": res["Receiver_Valid"],
                "Is_Duplicate": is_dup,
                "Verification_Status": "สลิปซ้ำ (พบประวัติแล้ว)" if is_dup else res["Verification_Status"],
                "OCR_Predicted_Student_ID": pred_sid,
                "OCR_Predicted_Name": res["OCR_Predicted_Name"],
                "OCR_Match_Correct": bool(ocr_correct),
                "Match_Confidence": res["Match_Confidence"],
                "Raw_Sender_Text": res["Raw_Sender_Text"],
                "File_Name": img_path.name,
                "Image_SHA256": ihash,
            }
        )

        if idx % 20 == 0 or idx == len(image_tasks):
            elapsed = time.time() - t0
            print(f"  ประมวลผลแล้ว {idx}/{len(image_tasks)} ใบ ({elapsed:.1f} วินาที)")

    tx_df = pd.DataFrame(records)
    tx_df.to_csv(TRANSACTIONS_CSV, index=False, encoding="utf-8-sig")

    # สร้างตารางสรุปรายคน
    summary_df = rebuild_student_summary(tx_df, roster_df)

    # พิมพ์สรุปความแม่นยำในการดึงข้อมูล
    n = len(tx_df)
    qr_rate = tx_df["QR_Valid"].mean() * 100
    amt_rate = tx_df["Amount"].notna().mean() * 100
    date_rate = (tx_df["Date"].fillna("") != "").mean() * 100
    time_rate = (tx_df["Time"].fillna("") != "").mean() * 100
    recv_rate = tx_df["Receiver_Valid"].mean() * 100
    name_acc = tx_df["OCR_Match_Correct"].mean() * 100

    print("\n=== สรุปผลการสกัดข้อมูลสลิปทั้งหมด ===")
    print(f"จำนวนสลิปทั้งหมด       : {n} ใบ (จากผู้โอน {summary_df['has_paid'].sum()}/{len(roster_df)} คน)")
    print(f"ยอดเงินรวมที่ตรวจพบ    : {tx_df['Amount'].fillna(0).sum():,.2f} บาท")
    print(f"QR Code ผ่านการตรวจ    : {tx_df['QR_Valid'].sum()}/{n} ({qr_rate:.2f}%)")
    print(f"อ่านจำนวนเงินสำเร็จ    : {tx_df['Amount'].notna().sum()}/{n} ({amt_rate:.2f}%)")
    print(f"อ่านวันที่สำเร็จ       : {(tx_df['Date'].fillna('') != '').sum()}/{n} ({date_rate:.2f}%)")
    print(f"อ่านเวลาสำเร็จ         : {(tx_df['Time'].fillna('') != '').sum()}/{n} ({time_rate:.2f}%)")
    print(f"ตรวจผู้รับเงินถูกต้อง  : {tx_df['Receiver_Valid'].sum()}/{n} ({recv_rate:.2f}%)")
    print(f"จับคู่ชื่อผู้โอนจากภาพถูก: {tx_df['OCR_Match_Correct'].sum()}/{n} ({name_acc:.2f}%)")

    # แสดงรายการที่พลาด (ถ้ามี) เพื่อนำไปปรับปรุงต่อได้
    missed_amt = tx_df[tx_df["Amount"].isna()]
    missed_date = tx_df[tx_df["Date"].fillna("") == ""]
    missed_name = tx_df[~tx_df["OCR_Match_Correct"]]
    if not missed_amt.empty:
        print(f"\n[แจ้งเตือน] อ่านยอดเงินไม่ได้ {len(missed_amt)} ใบ:", list(missed_amt["File_Name"]))
    if not missed_date.empty:
        print(f"[แจ้งเตือน] อ่านวันที่ไม่ได้ {len(missed_date)} ใบ:", list(missed_date["File_Name"]))
    if not missed_name.empty:
        print(f"[แจ้งเตือน] จับคู่ชื่อจากภาพพลาด {len(missed_name)} ใบ:")
        for _, r in missed_name.iterrows():
            print(
                f"   - {r['File_Name']}: จริง={r['Student_ID']}({r['Student_Name']}) | "
                f"ทาย={r['OCR_Predicted_Student_ID']}({r['OCR_Predicted_Name']}) | "
                f"raw='{r['Raw_Sender_Text']}'"
            )

    return tx_df


if __name__ == "__main__":
    run_batch_extraction()
