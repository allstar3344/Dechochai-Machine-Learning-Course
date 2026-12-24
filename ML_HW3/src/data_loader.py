"""
ขั้นตอนที่ 1: โหลดข้อมูลตั้งต้นจาก ML_HW2 และเตรียมตารางค่าสี/ขอบภาพสลิป 28 ค่า
สามารถรันไฟล์นี้เดี่ยว ๆ ได้ด้วยคำสั่ง: python src/data_loader.py [--reextract]

หน้าที่หลัก:
1. คัดลอกไฟล์ CSV 4 ไฟล์จาก ML_HW2/data มายัง ML_HW3/data (ถ้ายังไม่มีในโฟลเดอร์)
2. ให้ฟังก์ชัน extract_single_slip_visual_features สำหรับดึงค่าสี RGB/HSV และขอบภาพ 28 ค่า
   (รองรับทั้งไฟล์บนเครื่องและ io.BytesIO จากหน้าเว็บ Streamlit)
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BANK_CLASS_MAP,
    BANK_FEATURES,
    CSV_DIR,
    DEFAULT_SLIP_FOLDER,
    IMAGE_FEATURES_CSV,
    ML_HW2_DATA_DIR,
    ROSTER_CSV,
    SUMMARY_CSV,
    TRANSACTIONS_CSV,
    configure_console_utf8,
    ensure_dirs,
    format_bank_code,
)


# ==============================================================================
# ส่วนที่ 2: คัดลอกไฟล์ CSV จาก ML_HW2 และฟังก์ชันดึงค่าสี/ขอบภาพสลิป
# ==============================================================================
def sync_baseline_csvs_from_hw2() -> None:
    """คัดลอกไฟล์ CSV ทั้ง 4 ไฟล์จาก ML_HW2/data หากยังไม่มีใน ML_HW3/data"""
    DATA_FILES = (
        "slip_transactions.csv",
        "student_payment_summary.csv",
        "student_roster.csv",
        "slip_image_features.csv",
    )
    for fname in DATA_FILES:
        dst = TRANSACTIONS_CSV.parent / fname
        src = ML_HW2_DATA_DIR / fname
        if not dst.exists() and src.exists():
            shutil.copy2(src, dst)
            print(f"[data_loader] คัดลอก {fname} จาก ML_HW2 สำเร็จ")
        if not dst.exists():
            raise FileNotFoundError(f"ไม่พบไฟล์ข้อมูลตั้งต้น: {dst}")


def extract_single_slip_visual_features(image_path: Path | Any) -> Dict[str, float]:
    """
    ดึงค่าสี RGB/HSV และความหนาแน่นขอบภาพ 28 ค่าจากรูปสลิป 1 ใบ
    (รองรับทั้ง Path และ io.BytesIO จากการอัปโหลดบนหน้าเว็บ)
    """
    with Image.open(image_path) as raw_img:
        rgb_img = ImageOps.exif_transpose(raw_img).convert("RGB")
        w, h = rgb_img.size
        target_h = int(max(40, round(120.0 * h / max(w, 1))))
        small_rgb = rgb_img.resize((120, target_h), Image.Resampling.BILINEAR)
        small_hsv = small_rgb.convert("HSV")

    arr = np.asarray(small_rgb, dtype=np.float32) / 255.0
    hsv = np.asarray(small_hsv, dtype=np.float32)
    hue = hsv[:, :, 0] * (360.0 / 255.0)
    sat = hsv[:, :, 1] / 255.0
    val = hsv[:, :, 2] / 255.0

    # แบ่งภาพแนวตั้ง 3 โซน: หัว 25%, กลาง 50%, ท้าย 25%
    sh = arr.shape[0]
    top = arr[: sh // 4]
    mid = arr[sh // 4 : (3 * sh) // 4]
    bot = arr[(3 * sh) // 4 :]

    # แปลงภาพเป็นขาวดำเพื่อคำนวณความหนาแน่นของขอบตัวอักษรและเส้นตาราง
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
    """โหลด slip_image_features.csv ที่มีอยู่แล้ว หรือสกัดใหม่จากรูปสลิปจริงเมื่อระบุ --reextract"""
    if IMAGE_FEATURES_CSV.exists() and not reextract:
        feat_df = pd.read_csv(IMAGE_FEATURES_CSV, encoding="utf-8-sig")
        print(
            f"[data_loader] โหลดค่าสี/ขอบภาพสำเร็จจาก {IMAGE_FEATURES_CSV.name} "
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
    feat_df.to_csv(IMAGE_FEATURES_CSV, index=False, encoding="utf-8-sig")
    print(f"[data_loader] สกัดค่าสี/ขอบภาพใหม่ {len(feat_df)} ใบ x {len(BANK_FEATURES)} ค่า")
    return feat_df


# ==============================================================================
# ส่วนที่ 3: โหลดตารางข้อมูลทั้งหมดและบันทึกรายงานโครงสร้างข้อมูล
# ==============================================================================
def load_all_raw_tables() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """อ่านตารางสลิป ตารางสรุปรายคน และทะเบียนนักเรียน โดยรักษารหัสธนาคาร 3 หลัก"""
    sync_baseline_csvs_from_hw2()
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
    """บันทึกจำนวนแถว คอลัมน์ และค่าว่าง (01_data_summary.csv) กับตัวอย่าง 10 แถวแรก"""
    summary_rows: List[Dict[str, Any]] = []
    for ds_name, df in (
        ("slip_transactions", tx_df),
        ("student_payment_summary", summary_df),
        ("slip_image_features", feat_df),
    ):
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
    """จุดเริ่มต้นขั้นตอนที่ 1: โหลดข้อมูลและเตรียมตารางค่าสี/ขอบภาพ"""
    configure_console_utf8()
    ensure_dirs()

    tx_df, summary_df, roster_df = load_all_raw_tables()
    feat_df = build_or_load_image_features(tx_df, roster_df, reextract=reextract)
    overview_df = save_data_overview(tx_df, summary_df, feat_df)

    missing_only = overview_df[overview_df["missing_count"] > 0]
    print("=== ขั้นตอนที่ 1: โหลดข้อมูลและเตรียมค่าสีภาพ ===")
    print(f"จำนวนรายการสลิป : {len(tx_df)} แถว x {len(tx_df.columns)} คอลัมน์")
    print(f"จำนวนนักเรียน   : {len(summary_df)} คน x {len(summary_df.columns)} คอลัมน์")
    print(f"ค่าสี/ขอบภาพสลิป: {len(feat_df)} ใบ x {len(BANK_FEATURES)} ตัวแปร")
    print(f"คอลัมน์ที่มีค่าว่าง ({len(missing_only)} รายการ):")
    for _, r in missing_only.iterrows():
        print(f"  - {r['dataset']}.{r['column_name']}: {int(r['missing_count'])} แถว ({r['missing_pct']}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="โหลดข้อมูลและค่าสีภาพสลิปสำหรับ ML_HW3")
    parser.add_argument("--reextract", action="store_true", help="บังคับอ่านรูปสลิปจริงเพื่อสร้าง CSV ใหม่")
    args = parser.parse_args()
    main(reextract=args.reextract)
