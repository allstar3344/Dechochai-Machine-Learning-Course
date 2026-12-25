"""
ไฟล์ตั้งค่ากลางของโครงงาน ML_HW3 (การจำแนกและพยากรณ์ข้อมูลสลิปเงินห้องด้วย KNN)

ส่วนประกอบหลักของไฟล์นี้:
1. พาธของโฟลเดอร์ข้อมูล (data/) และผลลัพธ์มาตรฐาน (outputs/tables/, outputs/figures/, outputs/models/)
2. รายชื่อตัวแปร ป้ายคลาส และพจนานุกรมกลุ่มธนาคาร (ชุดเดียวกับ ML_HW2 เพื่อเทียบผลอย่างเป็นธรรม)
3. ค่าอ้างอิงสำรองจากโมเดล Decision Tree (ML_HW2) กรณีโคลนโฟลเดอร์ ML_HW3 ไปรันแยกเดี่ยว
4. ฟังก์ชันช่วยจัดรูปแบบรหัสธนาคาร ตั้งค่า Console UTF-8 และฟอนต์ภาษาไทยสำหรับ Matplotlib
"""

# ==============================================================================
# ส่วนที่ 1: นำเข้าไลบรารีและกำหนดพาธหลักของโปรเจกต์ ML_HW3
# ==============================================================================
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
CSV_DIR = OUTPUT_DIR / "tables"
PLOT_DIR = OUTPUT_DIR / "figures"
MODEL_DIR = OUTPUT_DIR / "models"

EVAL_SUMMARY_JSON = OUTPUT_DIR / "evaluation_summary.json"

# พาธข้อมูลและผลสรุปจากงานก่อนหน้า (ML_HW2) สำหรับดึงตารางและเทียบคะแนน
ML_HW2_DIR = BASE_DIR.parent / "ML_HW2_Classification"
ML_HW2_DATA_DIR = ML_HW2_DIR / "data"
ML_HW2_SUMMARY_JSON = ML_HW2_DIR / "outputs" / "evaluation_summary.json"
DEFAULT_SLIP_FOLDER = Path(r"C:\Users\patch\OneDrive\Desktop\สลิปเงินห้อง")

# พาธไฟล์ CSV หลักของโปรเจกต์
TRANSACTIONS_CSV = DATA_DIR / "slip_transactions.csv"
SUMMARY_CSV = DATA_DIR / "student_payment_summary.csv"
ROSTER_CSV = DATA_DIR / "student_roster.csv"
IMAGE_FEATURES_CSV = DATA_DIR / "slip_image_features.csv"

# ค่าสุ่มตั้งต้นเพื่อให้การแบ่งข้อมูลและการทดลองซ้ำได้ตรงกันทุกครั้ง
RANDOM_STATE = 42


# ==============================================================================
# ส่วนที่ 2: ตัวแปรและเป้าหมายของทั้ง 4 โจทย์ (จำแนก 3 โจทย์ + พยากรณ์ยอดโอน 1 โจทย์)
# ==============================================================================
# โจทย์ที่ 1 (Binary Classification): ปกติ 40 บ. vs รวบยอด >40 บ.
BIN_FEATURES = [
    "hour",              # เวลาโอนเป็นชั่วโมงทศนิยม (แทนค่าว่างด้วย Median ของชุด Train)
    "day_of_week",       # วันในสัปดาห์ (0=จันทร์ .. 6=อาทิตย์)
    "day_of_month",      # วันที่ของเดือน (1..31)
    "is_friday",         # ตรงกับวันศุกร์ซึ่งเป็นวันเก็บเงินประจำสัปดาห์หรือไม่ (0/1)
    "is_weekend",        # ตรงกับวันเสาร์-อาทิตย์หรือไม่ (0/1)
    "is_night",          # โอนในช่วงกลางคืน (20:00-05:59 น.) หรือไม่ (0/1)
    "days_from_start",   # จำนวนวันนับจากวันแรกที่เริ่มเก็บเงิน (2026-10-13)
    "slip_seq",          # ลำดับสลิปที่เท่าไรของนักเรียนคนนั้น (1, 2, 3, ...)
    "is_first_slip",     # เป็นการโอนครั้งแรกของนักเรียนคนนั้นหรือไม่ (0/1)
    "days_since_prev",   # จำนวนวันห่างจากการโอนครั้งก่อนหน้าของตนเอง (ใบแรก=0)
    "prev_amount",       # ยอดเงินที่โอนในครั้งก่อนหน้าของตนเอง (ใบแรก=0)
    "cum_before",        # ยอดเงินสะสมก่อนหน้าสลิปใบนี้ของตนเอง (บาท)
    "expected_due_gap",  # ยอดค้างคาดการณ์เทียบเกณฑ์ 40 บาท/สัปดาห์ ก่อนจ่ายใบนี้
    "qr_valid",          # สลิปมี Mini-QR Code ที่อ่านและตรวจ CRC-16 ผ่านหรือไม่ (0/1)
]
BIN_CLASS_NAMES = ["ปกติ (40 บ.)", "รวบยอด (>40 บ.)"]

# โจทย์ที่ 2 (Multi-class): กลุ่มพฤติกรรมผู้โอนจาก ML_HW1 (25 คนที่จ่ายแล้ว)
BEH_FEATURES = [
    "payment_count",     # จำนวนครั้งที่โอนเงินเข้าห้อง
    "total_amount",      # ยอดเงินรวมที่ชำระทั้งหมด (บาท)
    "avg_amount",        # ยอดเงินเฉลี่ยต่อสลิป (บาท)
    "std_amount",        # ส่วนเบี่ยงเบนมาตรฐานของยอดโอน (บาท)
    "avg_payment_hour",  # เวลาที่โอนเฉลี่ย (0-24 น.)
    "active_span_days",  # ระยะห่างระหว่างสลิปแรกกับสลิปล่าสุด (วัน)
    "qr_valid_rate",     # อัตราส่วนสลิปที่มี QR ถูกต้อง (0.0-1.0)
]
BEH_CLASS_NAMES = ["C0: จ่ายสม่ำเสมอ", "C1: กึ่งรวบยอด", "C2: รวบยอด"]

# โจทย์ที่ 3 (Multi-class): ธนาคารจากค่าสีและขอบภาพสลิป 28 ตัวแปร (5 กลุ่ม)
BANK_FEATURES = [
    "r_mean", "g_mean", "b_mean",         # ค่าเฉลี่ยสีแดง เขียว น้ำเงินทั้งภาพ
    "r_std", "g_std", "b_std",            # ส่วนเบี่ยงเบนมาตรฐานสี RGB
    "s_mean", "v_mean", "s_std", "v_std", # ค่าความอิ่มตัวสี (Saturation) และความสว่าง (Value)
    "top_r", "top_g", "top_b",            # สีเฉลี่ยส่วนหัวสลิป (25% บน)
    "mid_r", "mid_g", "mid_b",            # สีเฉลี่ยส่วนกลางสลิป (50% กลาง)
    "bot_r", "bot_g", "bot_b",            # สีเฉลี่ยส่วนท้ายสลิป (25% ล่าง)
    "pct_green",                          # สัดส่วนพิกเซลโทนสีเขียว (ธีม KBank / MAKE)
    "pct_blue",                           # สัดส่วนพิกเซลโทนสีน้ำเงิน-ฟ้า (ธีม Krungthai)
    "pct_purple",                         # สัดส่วนพิกเซลโทนสีม่วง (ธีม SCB)
    "pct_pink",                           # สัดส่วนพิกเซลโทนสีชมพู-แดง (ธีม GSB / MAKE ไฮไลต์)
    "pct_white",                          # สัดส่วนพื้นหลังสีขาวสว่าง
    "pct_dark",                           # สัดส่วนพื้นที่สีเข้ม/พื้นหลังโหมดมืด
    "edge_density",                       # ความหนาแน่นขอบตัวอักษรและองค์ประกอบในภาพ
    "g_minus_r",                          # ดัชนีความเด่นสีเขียวเทียบสีแดง
    "b_minus_r",                          # ดัชนีความเด่นสีน้ำเงินเทียบสีแดง
]

BANK_CLASS_MAP: Dict[str, str] = {
    "ธนาคารกสิกรไทย (KBank)": "KBank",
    "ธนาคารกรุงไทย (Krungthai)": "Krungthai",
    "ธนาคารไทยพาณิชย์ (SCB)": "SCB",
    "ธนาคารกสิกรไทย (MAKE by KBank)": "MAKE",
    "ธนาคารออมสิน (GSB)": "Other",
    "ธนาคารทหารไทยธนชาต (ttb)": "Other",
    "ธนาคารกรุงเทพ (BBL)": "Other",
    "TrueMoney Wallet (ผ่านรหัส 025)": "Other",
}
BANK_CLASSES = ["KBank", "Krungthai", "MAKE", "Other", "SCB"]

TASK_SPECS: Dict[str, Dict[str, Any]] = {
    "bin": {
        "task_id": "bin",
        "title": "Binary: รูปแบบการโอน (ปกติ 40 บ. vs รวบยอด >40 บ.)",
        "short_label": "ปกติ vs รวบยอด",
        "features": BIN_FEATURES,
        "target_col": "y_bin",
        "class_values": [0, 1],
        "class_names": BIN_CLASS_NAMES,
        "train_file": "train_bin.csv",
        "test_file": "test_bin.csv",
        "full_file": "full_bin.csv",
    },
    "behavior": {
        "task_id": "behavior",
        "title": "Multi-class: กลุ่มพฤติกรรมผู้โอน (3 กลุ่มที่จ่ายแล้ว)",
        "short_label": "พฤติกรรมผู้โอน",
        "features": BEH_FEATURES,
        "target_col": "Cluster",
        "class_values": [0, 1, 2],
        "class_names": BEH_CLASS_NAMES,
        "train_file": "train_behavior.csv",
        "test_file": "test_behavior.csv",
        "full_file": "full_behavior.csv",
    },
    "bank": {
        "task_id": "bank",
        "title": "Multi-class: ธนาคารจากสีภาพสลิป (5 กลุ่ม)",
        "short_label": "ธนาคารจากภาพ",
        "features": BANK_FEATURES,
        "target_col": "Bank_Class",
        "class_values": BANK_CLASSES,
        "class_names": BANK_CLASSES,
        "train_file": "train_bank.csv",
        "test_file": "test_bank.csv",
        "full_file": "full_bank.csv",
    },
}

# โจทย์ที่ 4 (Regression): พยากรณ์ยอดเงินที่จะโอน (บาท) ด้วย KNeighborsRegressor
REG_SPEC: Dict[str, Any] = {
    "task_id": "amount_reg",
    "title": "Regression: พยากรณ์ยอดเงินที่จะโอน (บาท)",
    "short_label": "พยากรณ์ยอดโอน (บาท)",
    "features": BIN_FEATURES,
    "target_col": "Amount",
    "train_file": "train_bin.csv",
    "test_file": "test_bin.csv",
    "full_file": "full_bin.csv",
}

# ค่าอ้างอิงที่วัดไว้แล้วจาก ML_HW2 (ใช้สำรองเมื่อไม่มีโฟลเดอร์ ML_HW2 อยู่ข้างกัน)
ML_HW2_DT_FALLBACK: Dict[str, Dict[str, float]] = {
    "bin": {
        "accuracy": 0.8750,
        "precision_macro": 0.8250,
        "recall_macro": 0.7737,
        "f1_macro": 0.7949,
        "group_acc": 0.8890,
        "chrono_acc": 0.9167,
    },
    "behavior": {
        "accuracy": 0.8800,
        "precision_macro": 0.8111,
        "recall_macro": 0.8214,
        "f1_macro": 0.8120,
        "loocv_acc": 0.8000,
    },
    "bank": {
        "accuracy": 1.0000,
        "precision_macro": 1.0000,
        "recall_macro": 1.0000,
        "f1_macro": 1.0000,
        "group_acc": 0.8111,
        "oof_acc": 0.8889,
        "no_qr_acc": 1.0000,
    },
}


# ==============================================================================
# ส่วนที่ 3: ฟังก์ชันช่วยทั่วไป (สร้างโฟลเดอร์, UTF-8, ฟอนต์ไทย, รหัสธนาคาร)
# ==============================================================================
def ensure_dirs() -> None:
    """สร้างโฟลเดอร์ย่อยที่จำเป็นของโปรเจกต์ ML_HW3 หากยังไม่มี"""
    for folder in (DATA_DIR, OUTPUT_DIR, CSV_DIR, PLOT_DIR, MODEL_DIR, BASE_DIR / "notebooks"):
        folder.mkdir(parents=True, exist_ok=True)


def configure_console_utf8() -> None:
    """ตั้งค่า stdout/stderr ให้พิมพ์ภาษาไทยบน Windows Console ได้ไม่เพี้ยน"""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")


def setup_thai_matplotlib() -> None:
    """ตั้งค่าฟอนต์ภาษาไทยให้กราฟ Matplotlib และ Seaborn"""
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = [
        "Tahoma",
        "Leelawadee UI",
        "Cordia New",
        "Angsana New",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 140


def format_bank_code(val: Any) -> str:
    """แปลงรหัสธนาคารเป็นข้อความ 3 หลัก (เช่น '004', '006')"""
    if val is None or (isinstance(val, float) and val != val):
        return ""
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return ""
    if s.endswith(".0"):
        s = s[:-2]
    return s.zfill(3) if s.isdigit() else s
