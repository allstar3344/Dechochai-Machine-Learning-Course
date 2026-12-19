"""
ขั้นตอนที่ 1: โหลดข้อมูลจาก ML_HW1 และสกัดคุณลักษณะเชิงสี/โครงสร้างภาพ (Numeric Visual Features)
สามารถรันไฟล์นี้เดี่ยว ๆ ได้ด้วยคำสั่ง: python src/data_loader.py [--reextract]

หน้าที่หลัก:
1. คัดลอกไฟล์ CSV ต้นทางจาก ML_HW1/data (ถ้ามีในเครื่องและยังไม่มีใน ML_HW2/data)
2. หากยังไม่มี data/slip_image_features.csv (หรือระบุ --reextract) จะอ่านรูปสลิปจริงทั้ง 117 ใบ
   ด้วย Pillow (PIL) เพื่อสกัดฟีเจอร์ตัวเลขล้วน 28 ตัว (ค่าเฉลี่ยสี RGB/HSV, สีหัว-กลาง-ท้าย,
   สัดส่วนโทนสีธนาคาร และความหนาแน่นขอบภาพ) โดยไม่เก็บรูปภาพ ชื่อบุคคล หรือข้อมูลส่วนบุคคลเพิ่ม
3. บันทึกตารางสรุปภาพรวมข้อมูลลง outputs/tables/01_data_summary.csv และ 01_data_head.csv
"""

# ==============================================================================
# ส่วนที่ 1: นำเข้าไลบรารีที่จำเป็น
# ==============================================================================
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

# เพิ่มโฟลเดอร์ ML_HW2 เข้าสู่ sys.path เพื่อให้รันสคริปต์นี้โดยตรงได้
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BANK_CLASS_MAP,
    BANK_FEATURES,
    CSV_DIR,
    DATA_DIR,
    DEFAULT_SLIP_FOLDER,
    IMAGE_FEATURES_CSV,
    ML_HW1_DATA_DIR,
    ROSTER_CSV,
    SUMMARY_CSV,
    TRANSACTIONS_CSV,
    configure_console_utf8,
    ensure_dirs,
    format_bank_code,
)


# ==============================================================================
# ส่วนที่ 2: คัดลอกไฟล์ CSV ตั้งต้นและฟังก์ชันสกัดฟีเจอร์เชิงภาพ 28 ตัว
# ==============================================================================
def sync_baseline_csvs_from_hw1() -> None:
    """คัดลอกไฟล์ CSV ต้นทางจาก ML_HW1/data มายัง ML_HW2/data เมื่อยังไม่มีไฟล์"""
    base_files = ("slip_transactions.csv", "student_payment_summary.csv", "student_roster.csv")
    for fname in base_files:
        dst = DATA_DIR / fname
        src = ML_HW1_DATA_DIR / fname
        if not dst.exists() and src.exists():
            shutil.copy2(src, dst)
            print(f"[data_loader] คัดลอก {fname} จาก ML_HW1 สำเร็จ")
        if not dst.exists():
            raise FileNotFoundError(f"ไม่พบไฟล์ข้อมูลตั้งต้น: {dst}")


def extract_single_slip_visual_features(image_path: Path | Any) -> Dict[str, float]:
    """
    สกัดคุณลักษณะตัวเลขล้วน 28 ค่าจากรูปภาพสลิป 1 ใบ (รองรับทั้ง Path และ BytesIO จากเว็บ)

    หมายเหตุ:
    - ใช้ ImageOps.exif_transpose ร่วมกับ Pillow เพื่อให้เปิดพาธภาษาไทยบน Windows และไฟล์ .webp ได้สมบูรณ์
    - ย่อภาพให้ความกว้างคงที่ 120 px ก่อนคำนวณโทนสี เพื่อลดความลำเอียงด้านขนาดไฟล์และความละเอียดเครื่องผู้โอน
    """
    with Image.open(image_path) as raw_img:
        rgb_img = ImageOps.exif_transpose(raw_img).convert("RGB")
        w, h = rgb_img.size
        target_h = int(max(40, round(120.0 * h / max(w, 1))))
        small_rgb = rgb_img.resize((120, target_h), Image.Resampling.BILINEAR)
        small_hsv = small_rgb.convert("HSV")

    # แปลงเป็นอาร์เรย์ช่วง [0.0, 1.0] สำหรับคำนวณค่าสถิติสี
    arr = np.asarray(small_rgb, dtype=np.float32) / 255.0
    hsv = np.asarray(small_hsv, dtype=np.float32)
    hue = hsv[:, :, 0] * (360.0 / 255.0)
    sat = hsv[:, :, 1] / 255.0
    val = hsv[:, :, 2] / 255.0

    # แบ่งโซนแนวตั้ง 3 ส่วน: ส่วนหัว (25% บน), ส่วนกลาง (50% กลาง), ส่วนท้าย (25% ล่าง)
    sh = arr.shape[0]
    top = arr[: sh // 4]
    mid = arr[sh // 4 : (3 * sh) // 4]
    bot = arr[(3 * sh) // 4 :]

    # แปลงเป็นภาพเทาเพื่อประเมินความหนาแน่นของขอบตัวอักษร/กรอบตาราง (Edge Density)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    gx = float(np.abs(np.diff(gray, axis=1)).mean())
    gy = float(np.abs(np.diff(gray, axis=0)).mean())

    features = {
        "r_mean": float(arr[:, :, 0].mean()),
        "g_mean": float(arr[:, :, 1].mean()),
        "b_mean": float(arr[:, :, 2].mean()),
        "r_std": float(arr[:, :, 0].std()),
        "g_std": float(arr[:, :, 1].std()),
        "b_std": float(arr[:, :, 2].std()),
        "s_mean": float(sat.mean()),
        "v_mean": float(val.mean()),
        "s_std": float(sat.std()),
        "v_std": float(val.std()),
        "top_r": float(top[:, :, 0].mean()),
        "top_g": float(top[:, :, 1].mean()),
        "top_b": float(top[:, :, 2].mean()),
        "mid_r": float(mid[:, :, 0].mean()),
        "mid_g": float(mid[:, :, 1].mean()),
        "mid_b": float(mid[:, :, 2].mean()),
        "bot_r": float(bot[:, :, 0].mean()),
        "bot_g": float(bot[:, :, 1].mean()),
        "bot_b": float(bot[:, :, 2].mean()),
        "pct_green": float(((hue >= 80) & (hue <= 165) & (sat > 0.20) & (val > 0.20)).mean()),
        "pct_blue": float(((hue >= 180) & (hue <= 250) & (sat > 0.20) & (val > 0.20)).mean()),
        "pct_purple": float(((hue >= 255) & (hue <= 315) & (sat > 0.15) & (val > 0.15)).mean()),
        "pct_pink": float((((hue >= 315) | (hue <= 15)) & (sat > 0.20) & (val > 0.30)).mean()),
        "pct_white": float(((sat < 0.12) & (val > 0.85)).mean()),
        "pct_dark": float((val < 0.25).mean()),
        "edge_density": gx + gy,
        "g_minus_r": float((arr[:, :, 1] - arr[:, :, 0]).mean()),
        "b_minus_r": float((arr[:, :, 2] - arr[:, :, 0]).mean()),
    }
    return {k: round(features[k], 6) for k in BANK_FEATURES}


def build_or_load_image_features(
    tx_df: pd.DataFrame, roster_df: pd.DataFrame, reextract: bool = False
) -> pd.DataFrame:
    """
    โหลดไฟล์ data/slip_image_features.csv ที่มีอยู่แล้ว (เหมาะสำหรับผู้ที่โคลนจาก GitHub)
    หรือสกัดใหม่จากโฟลเดอร์รูปสลิปจริงในเครื่องเมื่อยังไม่มีไฟล์หรือส่งแฟล็ก --reextract
    """
    if IMAGE_FEATURES_CSV.exists() and not reextract:
        feat_df = pd.read_csv(IMAGE_FEATURES_CSV, encoding="utf-8-sig")
        print(
            f"[data_loader] โหลดฟีเจอร์ภาพสลิปสำเร็จจาก {IMAGE_FEATURES_CSV.name} "
            f"({len(feat_df)} แถว, ไม่ต้องใช้ไฟล์ภาพต้นฉบับ)"
        )
        return feat_df

    if not DEFAULT_SLIP_FOLDER.exists():
        raise FileNotFoundError(
            f"ไม่พบ {IMAGE_FEATURES_CSV} และไม่พบโฟลเดอร์ภาพต้นฉบับ {DEFAULT_SLIP_FOLDER}"
        )

    folder_map = dict(zip(roster_df["Student_ID"], roster_df["Folder_Name"]))
    records: List[Dict[str, Any]] = []
    missing_files: List[str] = []

    for _, row in tx_df.iterrows():
        folder_name = str(folder_map[row["Student_ID"]])
        img_path = DEFAULT_SLIP_FOLDER / folder_name / str(row["File_Name"])
        if not img_path.exists():
            missing_files.append(str(img_path))
            continue

        vis = extract_single_slip_visual_features(img_path)
        rec: Dict[str, Any] = {
            "Slip_No": int(row["Slip_No"]),
            "Student_ID": int(row["Student_ID"]),
            "QR_Valid": bool(row["QR_Valid"]),
            "Bank": str(row["Bank"]),
            "Bank_Class": BANK_CLASS_MAP.get(str(row["Bank"]), "Other"),
        }
        rec.update(vis)
        records.append(rec)

    if missing_files:
        raise FileNotFoundError(f"พบรูปสลิปหายไป {len(missing_files)} ไฟล์ เช่น {missing_files[:3]}")
    if len(records) != len(tx_df):
        raise AssertionError(f"จำนวนแถวที่สกัด ({len(records)}) ไม่เท่ากับตารางหลัก ({len(tx_df)})")

    feat_df = pd.DataFrame(records)
    # บันทึกเฉพาะคอลัมน์ตัวเลขและป้ายธนาคาร ไม่มีชื่อนักเรียน ชื่อไฟล์ หรือแฮชภาพ
    feat_df.to_csv(IMAGE_FEATURES_CSV, index=False, encoding="utf-8-sig")
    print(f"[data_loader] สกัดฟีเจอร์ภาพใหม่ {len(feat_df)} ใบ x {len(BANK_FEATURES)} ฟีเจอร์ -> {IMAGE_FEATURES_CSV.name}")
    return feat_df


# ==============================================================================
# ส่วนที่ 3: โหลดชุดข้อมูลทั้งหมดและสรุปรายงานโครงสร้างเบื้องต้น
# ==============================================================================
def load_all_raw_tables() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """อ่านตารางสลิป ตารางสรุปรายคน และทะเบียนนักเรียน โดยรักษาฟอร์แมตรหัสธนาคาร 3 หลัก"""
    sync_baseline_csvs_from_hw1()
    tx_df = pd.read_csv(
        TRANSACTIONS_CSV,
        encoding="utf-8-sig",
        dtype={"Bank_Code": str, "Ref_ID": str},
    )
    tx_df["Bank_Code"] = tx_df["Bank_Code"].apply(format_bank_code)
    summary_df = pd.read_csv(SUMMARY_CSV, encoding="utf-8-sig")
    roster_df = pd.read_csv(ROSTER_CSV, encoding="utf-8-sig")
    return tx_df, summary_df, roster_df


def save_data_overview(
    tx_df: pd.DataFrame, summary_df: pd.DataFrame, feat_df: pd.DataFrame
) -> pd.DataFrame:
    """สร้างไฟล์สรุปจำนวนแถว คอลัมน์ และค่าว่าง (outputs/tables/01_data_summary.csv) พร้อมตัวอย่าง 10 แถว"""
    summary_rows: List[Dict[str, Any]] = []
    datasets = [
        ("slip_transactions", tx_df),
        ("student_payment_summary", summary_df),
        ("slip_image_features", feat_df),
    ]
    for ds_name, df in datasets:
        for col in df.columns:
            miss = int(df[col].isna().sum())
            summary_rows.append(
                {
                    "dataset": ds_name,
                    "n_rows": int(len(df)),
                    "n_cols": int(len(df.columns)),
                    "column_name": str(col),
                    "dtype": str(df[col].dtype),
                    "missing_count": miss,
                    "missing_pct": round(miss * 100.0 / max(len(df), 1), 2),
                }
            )

    summary_out = pd.DataFrame(summary_rows)
    summary_out.to_csv(CSV_DIR / "01_data_summary.csv", index=False, encoding="utf-8-sig")

    # บันทึกตัวอย่าง 10 แถวแรก (เลือกเฉพาะคอลัมน์ปลอดภัยสำหรับอ่านทำความเข้าใจ)
    safe_cols = [
        c
        for c in (
            "Slip_No",
            "Student_ID",
            "Date",
            "Time",
            "Hour",
            "Amount",
            "Bank",
            "Bank_Code",
            "QR_Found",
            "QR_Valid",
            "CRC_Valid",
            "Receiver_Valid",
            "Verification_Status",
            "DayOfWeek",
        )
        if c in tx_df.columns
    ]
    tx_df[safe_cols].head(10).to_csv(CSV_DIR / "01_data_head.csv", index=False, encoding="utf-8-sig")
    return summary_out


def main(reextract: bool = False) -> None:
    """จุดเริ่มต้นการทำงานของขั้นตอนที่ 1 (โหลดข้อมูลและสกัดฟีเจอร์ภาพ)"""
    configure_console_utf8()
    ensure_dirs()

    tx_df, summary_df, roster_df = load_all_raw_tables()
    feat_df = build_or_load_image_features(tx_df, roster_df, reextract=reextract)
    overview_df = save_data_overview(tx_df, summary_df, feat_df)

    missing_only = overview_df[overview_df["missing_count"] > 0]
    print("=== ขั้นตอนที่ 1: โหลดข้อมูลและสกัดฟีเจอร์ภาพ (Data Loader) ===")
    print(f"จำนวนรายการสลิป : {len(tx_df)} แถว x {len(tx_df.columns)} คอลัมน์")
    print(f"จำนวนนักเรียน   : {len(summary_df)} คน x {len(summary_df.columns)} คอลัมน์")
    print(f"ฟีเจอร์ภาพสลิป   : {len(feat_df)} ใบ x {len(BANK_FEATURES)} ฟีเจอร์")
    print(f"คอลัมน์ที่มีค่าว่าง ({len(missing_only)} รายการ):")
    for _, r in missing_only.iterrows():
        print(f"  - {r['dataset']}.{r['column_name']}: {int(r['missing_count'])} แถว ({r['missing_pct']}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="โหลดข้อมูลและสกัดฟีเจอร์ภาพสลิปสำหรับ ML_HW2")
    parser.add_argument(
        "--reextract",
        action="store_true",
        help="บังคับอ่านรูปสลิปจริงใหม่เพื่อสร้าง data/slip_image_features.csv ใหม่ทั้งหมด",
    )
    args = parser.parse_args()
    main(reextract=args.reextract)
