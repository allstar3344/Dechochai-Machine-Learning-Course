"""
ไฟล์ตั้งค่ากลางของโครงงาน ML_HW1: ระบบตรวจสอบสลิปเงินห้องและการจัดกลุ่มพฤติกรรมผู้โอน

ส่วนประกอบหลักของไฟล์นี้:
1. พาธของโฟลเดอร์ข้อมูล ไฟล์ตาราง CSV และโฟลเดอร์กราฟผลลัพธ์
2. การตั้งค่าโปรแกรม Tesseract OCR และดาวน์โหลดไฟล์ภาษาไทยอัตโนมัติ (ถ้ายังไม่มี)
3. พจนานุกรมอ้างอิงสำหรับรหัสธนาคาร ชื่อธนาคาร ชื่อผู้รับเงินห้อง และเดือนภาษาไทย
4. ฟังก์ชันตั้งค่าฟอนต์ภาษาไทยสำหรับ Matplotlib เพื่อไม่ให้กราฟแสดงผลเป็นสี่เหลี่ยม
"""

# ==============================================================================
# ส่วนที่ 1: นำเข้าไลบรารีมาตรฐานและกำหนดพาธหลักของโปรเจกต์
# ==============================================================================
from __future__ import annotations

import os
import shutil
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt

# พาธของโปรเจกต์ ML_HW1 (คำนวณจากตำแหน่งไฟล์นี้ขึ้นไป 2 ระดับ)
SRC_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SRC_DIR.parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"

# พาธไฟล์ CSV และไฟล์ผลลัพธ์มาตรฐานของโครงงาน
ROSTER_CSV = DATA_DIR / "student_roster.csv"
TRANSACTIONS_CSV = DATA_DIR / "slip_transactions.csv"
SUMMARY_CSV = DATA_DIR / "student_payment_summary.csv"
EVAL_SUMMARY_JSON = OUTPUT_DIR / "evaluation_summary.json"

# โฟลเดอร์รูปสลิปเงินห้องอ้างอิงบนเครื่องผู้ใช้ (ไม่อัปโหลดขึ้น GitHub)
DEFAULT_SLIP_FOLDER = Path(r"C:\Users\patch\OneDrive\Desktop\สลิปเงินห้อง")


# ==============================================================================
# ส่วนที่ 2: การตั้งค่า Tesseract OCR และจัดการไฟล์ภาษาไทย (tessdata)
# ==============================================================================
# หมายเหตุ: เก็บ tessdata ไว้ในโฟลเดอร์ที่มีเฉพาะตัวอักษรภาษาอังกฤษ (ASCII)
# เพื่อป้องกันปัญหา Tesseract C++ อ่านพาธภาษาไทย ("เอกสาร") ไม่ได้บน Windows
TESSDATA_DIR = Path.home() / ".slip_ocr_tessdata"
THA_TRAINEDDATA_URL = (
    "https://github.com/tesseract-ocr/tessdata_best/raw/main/tha.traineddata"
)
THA_FAST_URL = (
    "https://github.com/tesseract-ocr/tessdata_fast/raw/main/tha.traineddata"
)

# รายชื่อพาธที่เป็นไปได้ของโปรแกรม tesseract.exe บน Windows
TESSERACT_CANDIDATES = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    shutil.which("tesseract") or "",
]


def find_tesseract_cmd() -> str:
    """ค้นหาพาธของโปรแกรม tesseract.exe ที่ติดตั้งอยู่ในเครื่อง"""
    for candidate in TESSERACT_CANDIDATES:
        if candidate and Path(candidate).exists():
            return str(candidate)
    return "tesseract"


def ensure_tessdata(auto_download: bool = True) -> Path:
    """
    ตรวจสอบให้แน่ใจว่าโฟลเดอร์ ~/.slip_ocr_tessdata มีไฟล์ tha.traineddata และ eng.traineddata

    พารามิเตอร์:
        auto_download (bool): หากเป็น True จะดาวน์โหลด tha.traineddata ให้อัตโนมัติถ้ายังไม่มี
    คืนค่า:
        Path: พาธของโฟลเดอร์ tessdata ที่พร้อมใช้งาน
    """
    TESSDATA_DIR.mkdir(parents=True, exist_ok=True)
    eng_dest = TESSDATA_DIR / "eng.traineddata"
    tha_dest = TESSDATA_DIR / "tha.traineddata"

    # คัดลอก eng.traineddata จากโฟลเดอร์ติดตั้งหลักของ Tesseract หากยังไม่มี
    if not eng_dest.exists():
        tess_cmd = find_tesseract_cmd()
        system_tessdata = Path(tess_cmd).parent / "tessdata"
        if (system_tessdata / "eng.traineddata").exists():
            shutil.copy2(system_tessdata / "eng.traineddata", eng_dest)
        if (system_tessdata / "tha.traineddata").exists() and not tha_dest.exists():
            shutil.copy2(system_tessdata / "tha.traineddata", tha_dest)

    # ดาวน์โหลดไฟล์ภาษาไทย tha.traineddata ถ้ายังไม่มีในเครื่อง
    if not tha_dest.exists() and auto_download:
        for url in (THA_TRAINEDDATA_URL, THA_FAST_URL):
            try:
                urllib.request.urlretrieve(url, tha_dest)
                if tha_dest.exists() and tha_dest.stat().st_size > 100_000:
                    break
            except Exception:
                continue

    return TESSDATA_DIR


# ==============================================================================
# ส่วนที่ 3: พจนานุกรมรหัสธนาคาร ข้อมูลเหรัญญิก และเดือนภาษาไทย
# ==============================================================================
# แผนที่รหัสธนาคาร 3 หลักมาตรฐานธนาคารแห่งประเทศไทย (BOT) ใน Mini-QR Code สลิปโอนเงิน
BANK_CODE_MAP = {
    "002": "ธนาคารกรุงเทพ (BBL)",
    "004": "ธนาคารกสิกรไทย (KBank)",
    "006": "ธนาคารกรุงไทย (Krungthai)",
    "011": "ธนาคารทหารไทยธนชาต (ttb)",
    "014": "ธนาคารไทยพาณิชย์ (SCB)",
    "017": "ซิตี้แบงก์ (Citibank)",
    "020": "สแตนดาร์ดชาร์เตอร์ด (SCBT)",
    "022": "ธนาคารซีไอเอ็มบี ไทย (CIMB)",
    "024": "ธนาคารยูโอบี (UOB)",
    "025": "ธนาคารกรุงศรีอยุธยา (Krungsri)",
    "030": "ธนาคารออมสิน (GSB)",
    "033": "ธนาคารอาคารสงเคราะห์ (GHB)",
    "034": "ธ.ก.ส. (BAAC)",
    "065": "ธนาคารธนชาต (TBANK)",
    "067": "ธนาคารทิสโก้ (TISCO)",
    "069": "ธนาคารเกียรตินาคินภัทร (KKP)",
    "071": "ธนาคารไทยเครดิต (TCRB)",
    "073": "ธนาคารแลนด์ แอนด์ เฮ้าส์ (LH Bank)",
}

# คีย์เวิร์ดสำรองสำหรับระบุชื่อธนาคารจากข้อความ OCR (ใช้เมื่อสลิปไม่มี QR Code)
BANK_KEYWORD_RULES = [
    (["make by kbank", "make"], "ธนาคารกสิกรไทย (MAKE by KBank)"),
    (["k+", "k plus", "กสิกรไทย", "kbank"], "ธนาคารกสิกรไทย (KBank)"),
    (["krungthai", "กรุงไทย"], "ธนาคารกรุงไทย (Krungthai)"),
    (["scb", "ไทยพาณิชย์", "เติมเงินพร้อมเพย์"], "ธนาคารไทยพาณิชย์ (SCB)"),
    (["mymo", "ออมสิน", "gsb"], "ธนาคารออมสิน (GSB)"),
    (["กรุงเทพ", "bualuang", "bangkok bank"], "ธนาคารกรุงเทพ (BBL)"),
    (["กรุงศรี", "krungsri", "kma"], "ธนาคารกรุงศรีอยุธยา (Krungsri)"),
    (["ttb", "ทหารไทย", "ธนชาต", "ttb touch"], "ธนาคารทหารไทยธนชาต (ttb)"),
]

# คำสำคัญของเหรัญญิก/ผู้รับเงินห้อง (ใช้ตรวจสอบว่าโอนเข้าบัญชีห้องถูกคนหรือไม่)
TREASURER_KEYWORDS = [
    "พรรวษา",
    "แว่นแก้ว",
    "2844",
    "8654",
    "004666026718654",
]

# ตารางแปลงชื่อเดือนย่อภาษาไทยเป็นเลขเดือน (1-12)
THAI_MONTHS = {
    "ม.ค.": 1, "มค": 1, "มกราคม": 1,
    "ก.พ.": 2, "กพ": 2, "กุมภาพันธ์": 2,
    "มี.ค.": 3, "มีค": 3, "มีนาคม": 3,
    "เม.ย.": 4, "เมย": 4, "เมษายน": 4,
    "พ.ค.": 5, "พค": 5, "พฤษภาคม": 5,
    "มิ.ย.": 6, "มิย": 6, "มิถุนายน": 6,
    "ก.ค.": 7, "กค": 7, "กรกฎาคม": 7,
    "ส.ค.": 8, "สค": 8, "สิงหาคม": 8,
    "ก.ย.": 9, "กย": 9, "กันยายน": 9,
    "ต.ค.": 10, "ตค": 10, "ตุลาคม": 10,
    "พ.ย.": 11, "พย": 11, "พฤศจิกายน": 11,
    "ธ.ค.": 12, "ธค": 12, "ธันวาคม": 12,
}

# รายชื่อฟีเจอร์หลักที่ใช้ในการจัดกลุ่มพฤติกรรมนักเรียน
CLUSTERING_FEATURES = [
    "payment_count",       # จำนวนครั้งที่โอนเงินเข้าห้อง
    "total_amount",        # ยอดเงินรวมที่ชำระทั้งหมด (บาท)
    "avg_amount",          # ยอดเงินเฉลี่ยต่อสลิป (บาท)
    "std_amount",          # ส่วนเบี่ยงเบนมาตรฐานของยอดโอน
    "avg_payment_hour",    # เวลาที่โอนเฉลี่ย (0-24 นาฬิกา)
    "active_span_days",    # ช่วงระยะเวลาห่างระหว่างการโอนครั้งแรกกับล่าสุด (วัน)
    "qr_valid_rate",       # สัดส่วนสลิปที่มี QR Code ผ่านการตรวจสอบ (0.0-1.0)
]


# ==============================================================================
# ส่วนที่ 4: ฟังก์ชันเตรียมโฟลเดอร์และตั้งค่าฟอนต์ภาษาไทยสำหรับกราฟ Matplotlib
# ==============================================================================
def ensure_project_dirs() -> None:
    """สร้างโฟลเดอร์ย่อยที่จำเป็นของโปรเจกต์หากยังไม่มีอยู่"""
    for folder in (DATA_DIR, OUTPUT_DIR, FIGURES_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def setup_thai_matplotlib() -> None:
    """ตั้งค่าฟอนต์ภาษาไทยให้ Matplotlib และ Seaborn แสดงผลอักษรไทยได้สมบูรณ์"""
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
    # ป้องกันข้อความเตือนของ pytesseract เมื่อสลับใช้งานหลายเธรด
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
