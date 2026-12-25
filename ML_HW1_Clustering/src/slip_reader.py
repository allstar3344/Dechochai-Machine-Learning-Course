"""
โมดูลอ่านข้อความ OCR และดึงข้อมูลสำคัญจากสลิปโอนเงิน (ชื่อผู้โอน วันที่ เวลา จำนวนเงิน ธนาคาร)

ส่วนประกอบหลักของไฟล์นี้:
1. การตั้งค่า Tesseract OCR และฟังก์ชันปรับข้อความภาษาไทยให้เป็นมาตรฐาน Unicode เดียวกัน
2. build_roster_from_folder() / load_roster() : สร้างและโหลดทะเบียนรายชื่อนักเรียน 26 คน
3. extract_ocr_texts()   : รัน OCR สองรอบ (--psm 6 และ --psm 11) เพื่อเก็บทั้งข้อความเรียงบรรทัดและตัวเลขขนาดใหญ่
4. parse_slip_fields()   : ดึงธนาคาร, เลขที่อ้างอิง, วันที่, เวลา, จำนวนเงิน, ผู้รับ, และจับคู่ชื่อผู้โอน
5. verify_single_slip()  : รวมการตรวจสอบ QR Code + OCR + เช็กสลิปซ้ำสำหรับสลิป 1 ใบ
"""

# ==============================================================================
# ส่วนที่ 1: นำเข้าไลบรารี ตั้งค่า OCR และฟังก์ชันทำความสะอาดข้อความภาษาไทย
# ==============================================================================
from __future__ import annotations

import hashlib
import os
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import pytesseract

from src.config import (
    BANK_KEYWORD_RULES,
    DEFAULT_SLIP_FOLDER,
    ROSTER_CSV,
    THAI_MONTHS,
    TREASURER_KEYWORDS,
    ensure_project_dirs,
    ensure_tessdata,
    find_tesseract_cmd,
)
from src.qr_parser import ImageSource, detect_and_decode_qr, load_image_bgr

# กำหนดตำแหน่งโปรแกรม Tesseract และโฟลเดอร์ tessdata (พาธ ASCII ล้วน)
pytesseract.pytesseract.tesseract_cmd = find_tesseract_cmd()
_TESSDATA_DIR = ensure_tessdata(auto_download=True)
os.environ["TESSDATA_PREFIX"] = _TESSDATA_DIR.as_posix()

SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def normalize_thai_text(text: str) -> str:
    """
    ปรับรูปแบบสระภาษาไทยจากผลลัพธ์ OCR ให้เป็นมาตรฐานเดียวกัน
    เช่น แปลง นิคหิต + สระอา ('สําเร็จ') เป็น สระอำ ('สำเร็จ') เพื่อให้จับคำสำคัญได้แม่นยำ
    """
    if not text:
        return ""
    # แทนที่ Nikhahit + Sara Aa (\u0e4d\u0e32) ด้วย Sara Am (\u0e33)
    cleaned = text.replace("\u0e4d\u0e32", "\u0e33")
    # ลบช่องว่างซ้ำซ้อนแต่ยังคงขึ้นบรรทัดใหม่ไว้
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in cleaned.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def strip_thai_marks(text: str) -> str:
    """ตัดวรรณยุกต์และสระลอยบน/ล่างออกชั่วคราว เพื่อใช้เปรียบเทียบความคล้ายของชื่อที่ OCR อ่านเพี้ยน"""
    return "".join(ch for ch in text if unicodedata.category(ch) != "Mn")


def compute_image_sha256(image_source: ImageSource) -> str:
    """คำนวณแฮช SHA-256 ของไฟล์ภาพเพื่อตรวจจับสลิปซ้ำแบบไฟล์เดียวกันเป๊ะ"""
    if isinstance(image_source, (str, Path)):
        data = Path(image_source).read_bytes()
    elif isinstance(image_source, (bytes, bytearray)):
        data = bytes(image_source)
    elif hasattr(image_source, "read"):
        data = image_source.read()
        if hasattr(image_source, "seek"):
            image_source.seek(0)
    else:
        img = load_image_bgr(image_source)
        ok, buf = cv2.imencode(".png", img)
        data = buf.tobytes() if ok else img.tobytes()
    return hashlib.sha256(data).hexdigest()


# ==============================================================================
# ส่วนที่ 2: สร้างและโหลดทะเบียนรายชื่อนักเรียนทั้งห้อง (Student Roster)
# ==============================================================================
def _split_student_name(raw_name: str) -> Tuple[str, str, str]:
    """แยกคำนำหน้า ชื่อจริง และนามสกุล ออกจากชื่อเต็มของนักเรียน"""
    text = re.sub(r"\s+", " ", raw_name).strip()
    title = ""
    for prefix in ("นางสาว", "น.ส.", "เด็กหญิง", "ด.ญ.", "เด็กชาย", "ด.ช.", "นาย"):
        if text.startswith(prefix):
            title = prefix
            text = text[len(prefix) :].strip()
            break
    parts = text.split(" ")
    first_name = parts[0] if parts else text
    last_name = " ".join(parts[1:]) if len(parts) > 1 else ""
    return title, first_name, last_name


def build_roster_from_folder(
    slip_folder: Path = DEFAULT_SLIP_FOLDER, save_csv: bool = True
) -> pd.DataFrame:
    """
    สแกนชื่อโฟลเดอร์ย่อย (01 .. 26) เพื่อสร้างตารางทะเบียนรายชื่อนักเรียน
    โดยเก็บเลขที่, คำนำหน้า, ชื่อจริง, นามสกุล, ชื่อเต็ม, และชื่อโฟลเดอร์
    """
    rows: List[Dict[str, Any]] = []
    if slip_folder.exists():
        subdirs = sorted([p for p in slip_folder.iterdir() if p.is_dir()], key=lambda p: p.name)
        for idx, subdir in enumerate(subdirs, start=1):
            m = re.match(r"^(\d+)\s+(.+)$", subdir.name.strip())
            student_id = int(m.group(1)) if m else idx
            full_name = m.group(2).strip() if m else subdir.name.strip()
            title, first_name, last_name = _split_student_name(full_name)
            rows.append(
                {
                    "Student_ID": student_id,
                    "Title": title,
                    "First_Name": first_name,
                    "Last_Name": last_name,
                    "Full_Name": full_name,
                    "Short_Name": f"{first_name} {last_name}".strip(),
                    "Folder_Name": subdir.name,
                }
            )

    roster_df = pd.DataFrame(rows)
    if save_csv and not roster_df.empty:
        ensure_project_dirs()
        roster_df.to_csv(ROSTER_CSV, index=False, encoding="utf-8-sig")
    return roster_df


def load_roster() -> pd.DataFrame:
    """โหลดทะเบียนรายชื่อนักเรียนจาก data/student_roster.csv (หรือสร้างใหม่จากโฟลเดอร์สลิป)"""
    if ROSTER_CSV.exists():
        return pd.read_csv(ROSTER_CSV, encoding="utf-8-sig")
    return build_roster_from_folder(DEFAULT_SLIP_FOLDER, save_csv=True)


# ==============================================================================
# ส่วนที่ 3: อ่านข้อความจากภาพสลิปด้วย Tesseract OCR แบบ 2 รอบ (--psm 6 และ --psm 11)
# ==============================================================================
def extract_ocr_texts(img_bgr: np.ndarray) -> Tuple[str, str]:
    """
    รัน OCR ภาษาไทย+อังกฤษ สองโหมดควบคู่กันเพื่อให้ได้ข้อมูลครบทุกส่วนของสลิป:
    - text_psm6  : รักษาโครงสร้างบรรทัดบน-ล่าง (ดีที่สุดสำหรับแยกชื่อผู้โอน/ผู้รับ)
    - text_psm11 : ย่อภาพให้กว้าง 700px แล้วอ่านแบบ Sparse Text (จับตัวเลขยอดเงินตัวใหญ่
                   เช่น 40.00 / 120.00 และวันที่ด้านบนของ ttb, GSB, MAKE, TrueMoney ได้แม่นมาก)
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]

    # รอบที่ 1: ขยายภาพเล็กน้อยหากความกว้างน้อยกว่า 900px แล้วอ่านแบบ --psm 6
    if w < 900:
        scale_up = 950.0 / w
        img_p6 = cv2.resize(
            gray, (950, int(h * scale_up)), interpolation=cv2.INTER_CUBIC
        )
    else:
        img_p6 = gray

    cfg_p6 = f"--tessdata-dir {_TESSDATA_DIR.as_posix()} --oem 1 --psm 6"
    raw_p6 = pytesseract.image_to_string(img_p6, lang="tha+eng", config=cfg_p6)

    # รอบที่ 2: ย่อภาพความกว้าง 700px แล้วอ่านแบบ --psm 11 เพื่อเก็บตัวเลขยอดเงินขนาดใหญ่
    scale_p11 = 700.0 / w
    img_p11 = cv2.resize(gray, (700, max(1, int(h * scale_p11))), interpolation=cv2.INTER_AREA)
    cfg_p11 = f"--tessdata-dir {_TESSDATA_DIR.as_posix()} --oem 1 --psm 11"
    raw_p11 = pytesseract.image_to_string(img_p11, lang="tha+eng", config=cfg_p11)

    return normalize_thai_text(raw_p6), normalize_thai_text(raw_p11)


def _extract_ocr_otsu(img_bgr: np.ndarray) -> Tuple[str, str]:
    """
    OCR รอบเสริมแบบปรับความต่างขาวดำอัตโนมัติ (Otsu Thresholding)
    ใช้เฉพาะเมื่อรอบปกติอ่านวันที่/ยอดเงินไม่ได้ หรือความมั่นใจชื่อผู้โอนต่ำ (เช่น พื้นหลังมีลวดลายเข้ม)
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    target_w = 850.0
    resized = cv2.resize(gray, (850, max(1, int(h * (target_w / w)))), interpolation=cv2.INTER_CUBIC)
    _, otsu = cv2.threshold(resized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    cfg_p6 = f"--tessdata-dir {_TESSDATA_DIR.as_posix()} --oem 1 --psm 6"
    cfg_p11 = f"--tessdata-dir {_TESSDATA_DIR.as_posix()} --oem 1 --psm 11"
    raw_p6 = pytesseract.image_to_string(otsu, lang="tha+eng", config=cfg_p6)
    raw_p11 = pytesseract.image_to_string(otsu, lang="tha+eng", config=cfg_p11)
    return normalize_thai_text(raw_p6), normalize_thai_text(raw_p11)


# ==============================================================================
# ส่วนที่ 4: ดึงข้อมูลธนาคาร เลขที่อ้างอิง วันที่ เวลา จำนวนเงิน ผู้รับ และจับคู่ชื่อผู้โอน
# ==============================================================================
def _detect_bank(text_all: str, qr_info: Dict[str, Any]) -> str:
    """ระบุชื่อธนาคาร/แอปโอนเงิน โดยใช้รหัสจาก QR Code เป็นหลักและเสริมด้วยคีย์เวิร์ด OCR"""
    low = text_all.lower()
    bank_code = qr_info.get("bank_code", "")
    bank_name = qr_info.get("bank_name", "")

    if bank_code == "025" and ("truemoney" in low or "ทรูมันนี่" in low):
        return "TrueMoney Wallet (ผ่านรหัส 025)"
    if bank_code == "004" and "make" in low:
        return "ธนาคารกสิกรไทย (MAKE by KBank)"
    if bank_name:
        return bank_name

    for keywords, label in BANK_KEYWORD_RULES:
        if any(kw in low for kw in keywords):
            return label
    return "ไม่ระบุธนาคาร"


def _extract_ref_id(text_all: str, qr_info: Dict[str, Any]) -> str:
    """ดึงเลขที่รายการ/รหัสอ้างอิง (ใช้ค่าจาก QR Code ก่อน ถ้าไม่มีให้ดึงจาก OCR)"""
    if qr_info.get("ref_id"):
        return str(qr_info["ref_id"]).strip()

    for line in text_all.splitlines():
        if any(k in line for k in ("รหัสอ้างอิง", "เลขที่รายการ", "เลขที่อ้างอิง", "Ref")):
            matches = re.findall(r"[A-Za-z0-9]{10,30}", line)
            if matches:
                # เลือกสตริงที่ยาวที่สุด (หลีกเลี่ยงคำว่า Ref หรือเลขสั้น)
                return max(matches, key=len)
    return ""


def _resolve_thai_month(token: str) -> Optional[int]:
    """แปลงชื่อเดือนภาษาไทย (รวมถึงกรณีที่ OCR อ่านตัวอักษรคล้ายกันเพี้ยน) เป็นเลขเดือน 1-12"""
    tok = token.strip().lower().replace(",", "").replace(" ", "")
    if tok in THAI_MONTHS:
        return THAI_MONTHS[tok]

    # ตัดวรรณยุกต์/สระบนล่างออกแล้วลองจับคู่ใหม่ (เช่น 'พ.ุย.' -> 'พ.ย.')
    tok_clean = strip_thai_marks(tok).replace("..", ".")
    if tok_clean in THAI_MONTHS:
        return THAI_MONTHS[tok_clean]

    # กฎแก้คำเพี้ยนของ Tesseract ที่พบบ่อยในสลิปไทย
    fuzzy_map = {
        "ม.ค": 1, "มค": 1,
        "ก.พ": 2, "กพ": 2,
        "มี.ค": 3, "มีค": 3,
        "เม.ย": 4, "เมย": 4,
        "พ.ค": 5, "พค": 5,
        "มิ.ย": 6, "มิย": 6,
        "ก.ค": 7, "กค": 7,
        "ส.ค": 8, "สค": 8,
        "ก.ย": 9, "กย": 9, "n.u.": 9, "n.u": 9,
        "ต.ค": 10, "ตค": 10, "๓.ค.": 10, "๓.ค": 10, "๓ค": 10, "ต.ศ": 10,
        "o.a.": 10, "o.a": 10, "a.a.": 10, "a.a": 10, "o.c.": 10, "g.a.": 10, "g.a": 10,
        "ต.ค.": 10, "ศ.ค.": 10, "ศ.ค": 10,
        "พ.ย": 11, "พย": 11, "w.u.": 11, "w.u": 11, "w.y.": 11, "w.y": 11, "พ.ย.": 11,
        "ธ.ค": 12, "ธค": 12, "s.a.": 12, "s.a": 12, "ธ.ค.": 12,
    }
    tok_nodot = tok_clean.rstrip(".")
    if tok_clean in fuzzy_map:
        return fuzzy_map[tok_clean]
    if tok_nodot in fuzzy_map:
        return fuzzy_map[tok_nodot]
    return None


def _extract_datetime(
    text_p6: str, text_p11: str, ref_id: str = ""
) -> Tuple[str, str, Optional[float], str]:
    """
    ดึงวันที่และเวลาทำรายการจากข้อความ OCR (ข้ามบรรทัดบันทึกช่วยจำ)
    คืนค่า: (วันที่ YYYY-MM-DD, เวลา HH:MM, ชั่วโมงแบบทศนิยม, ข้อความวันที่ไทยต้นฉบับ)
    """
    # รวมบรรทัดโดยให้ text_p11 อยู่ก่อนเพราะมักอ่านวันที่/เวลาแยกบรรทัดได้คมกว่า
    candidate_lines: List[str] = []
    for block in (text_p11, text_p6):
        for ln in block.splitlines():
            if any(skip in ln for skip in ("บันทึกช่วยจำ", "เงินห้องประจำเดือน", "ค่ากิจห้อง")):
                continue
            candidate_lines.append(ln)

    # รูปแบบ: วัน(1-2หลัก) + เดือนไทย/เพี้ยน (รองรับไม่มีช่องว่าง เช่น 13 พ.ย.2569) + ปี(69 หรือ 2569) + เวลา
    date_pattern = re.compile(
        r"(\d{1,2})\s*([ก-ฮa-zA-Z0-9\.\u0e30-\u0e4e]{2,10}?)\s*(\d{2,4})"
        r"(?:[,\s\-–—]+(\d{1,2})[:.](\d{2})(?:[:.]\d{2})?)?"
    )

    best_date = ""
    best_time = ""
    best_hour: Optional[float] = None
    best_raw = ""

    for ln in candidate_lines:
        for m in date_pattern.finditer(ln):
            day = int(m.group(1))
            month_tok = m.group(2)
            year_raw = int(m.group(3))
            month = _resolve_thai_month(month_tok)
            if month is None or not (1 <= day <= 31):
                continue

            # แปลงปี พ.ศ. เป็น ค.ศ. (รองรับทั้ง 2569 และ 69)
            if 2500 <= year_raw <= 2600:
                year_ad = year_raw - 543
            elif 60 <= year_raw <= 99:
                year_ad = 2500 + year_raw - 543
            elif 2020 <= year_raw <= 2035:
                year_ad = year_raw
            else:
                continue

            date_str = f"{year_ad:04d}-{month:02d}-{day:02d}"
            hh = m.group(4)
            mm = m.group(5)
            time_str = ""
            hour_val: Optional[float] = None
            if hh is not None and mm is not None:
                h_int, m_int = int(hh), int(mm)
                if 0 <= h_int <= 23 and 0 <= m_int <= 59:
                    time_str = f"{h_int:02d}:{m_int:02d}"
                    hour_val = round(h_int + m_int / 60.0, 2)

            # ถ้าเจอทั้งวันที่และเวลา ให้ถือว่าครบถ้วนและส่งกลับได้ทันที
            if date_str and time_str:
                return date_str, time_str, hour_val, m.group(0).strip()

            if not best_date:
                best_date = date_str
                best_raw = m.group(0).strip()

    # หากเจอด้านวันที่แล้วแต่เวลายังไม่เจอ ลองหาเวลา HH:MM ในบรรทัดใกล้เคียง
    if best_date and not best_time:
        for ln in candidate_lines:
            tm = re.search(r"\b([01]?\d|2[0-3]):([0-5]\d)(?::[0-5]\d)?\b", ln)
            if tm:
                h_int, m_int = int(tm.group(1)), int(tm.group(2))
                best_time = f"{h_int:02d}:{m_int:02d}"
                best_hour = round(h_int + m_int / 60.0, 2)
                break

    # ตัวช่วยสำรอง: บางธนาคาร (SCB/BBL/ttb/TrueMoney) ฝัง YYYYMMDD หรือ YYMMDD ไว้ต้น Ref_ID
    if not best_date and ref_id:
        m_full = re.match(r"^(202[4-9])(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])", ref_id)
        m_short = re.match(r"^(?:APF)?(2[4-9])(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])(\d{2})(\d{2})?", ref_id)
        if m_full:
            best_date = f"{m_full.group(1)}-{m_full.group(2)}-{m_full.group(3)}"
        elif m_short:
            best_date = f"20{m_short.group(1)}-{m_short.group(2)}-{m_short.group(3)}"
            if not best_time and m_short.group(5):
                h_int, m_int = int(m_short.group(4)), int(m_short.group(5))
                if 0 <= h_int <= 23 and 0 <= m_int <= 59:
                    best_time = f"{h_int:02d}:{m_int:02d}"
                    best_hour = round(h_int + m_int / 60.0, 2)

    return best_date, best_time, best_hour, best_raw


def _extract_amount(text_p6: str, text_p11: str) -> Optional[float]:
    """
    ดึงจำนวนเงินที่โอน (บาท) จากผลลัพธ์ OCR ทั้ง 2 รอบ
    ลำดับความสำคัญ:
    1. ตัวเลขทศนิยม 2 ตำแหน่งที่อยู่บรรทัดเดียวกับหรือถัดจากคำว่า 'จำนวนเงิน'/'จำนวน' (ข้าม 'ค่าธรรมเนียม')
    2. ตัวเลขทศนิยม 2 ตำแหน่งพร้อมหน่วย 'บาท'/'THB'/'฿'/'B' (ที่ไม่ใช่ 0.00 และไม่ใช่ค่าธรรมเนียม)
    3. ตัวเลขทศนิยม 2 ตำแหน่ง > 0 ตัวแรกในข้อความ (สำหรับสลิป ttb/GSB/TrueMoney ที่ไม่มีคำนำหน้า)
    """
    amt_regex = re.compile(r"(?<!\d)(\d{1,3}(?:,\d{3})*\.\d{2}|\d{1,5}\.\d{2})(?!\d)")

    def _valid_amounts_in_line(line: str) -> List[float]:
        # ข้ามบรรทัดค่าธรรมเนียมหรือเลขที่บัญชี
        if "ค่าธรรมเนียม" in line or "fee" in line.lower():
            return []
        vals = []
        for raw in amt_regex.findall(line):
            try:
                val = float(raw.replace(",", ""))
                if 0 < val <= 100_000:
                    vals.append(val)
            except ValueError:
                continue
        return vals

    for text in (text_p11, text_p6):
        lines = text.splitlines()
        # รอบ 1: ใกล้คำว่า จำนวน / จำนวนเงิน
        for idx, ln in enumerate(lines):
            if "จำนวน" in ln and "ค่าธรรมเนียม" not in ln:
                window = [ln] + lines[idx + 1 : idx + 3]
                for wln in window:
                    vals = _valid_amounts_in_line(wln)
                    if vals:
                        return vals[0]

        # รอบ 2: มีหน่วยเงินชัดเจน (บาท, THB, ฿, B 40.00)
        for ln in lines:
            if any(u in ln for u in ("บาท", "THB", "฿")) or re.match(r"^[B฿]\s*\d+\.\d{2}", ln):
                vals = _valid_amounts_in_line(ln)
                if vals:
                    return vals[0]

    # รอบ 3: ตัวเลขทศนิยม 2 ตำแหน่ง > 0 ตัวแรกใน text_p11 แล้วค่อย text_p6
    for text in (text_p11, text_p6):
        for ln in text.splitlines():
            vals = _valid_amounts_in_line(ln)
            if vals:
                return vals[0]

    return None


def _check_receiver_valid(text_all: str) -> bool:
    """ตรวจสอบว่าสลิปมีชื่อหรือเลขบัญชี/พร้อมเพย์ของเหรัญญิกห้อง (พรรวษา แว่นแก้ว) หรือไม่"""
    compact = re.sub(r"[\s\-]", "", text_all)
    # ตรวจคำสำคัญหลักและเลขบัญชีลงท้าย (รวมกรณี OCR อ่าน 8654 เป็น B654/G54)
    if any(kw in compact for kw in TREASURER_KEYWORDS):
        return True
    if re.search(r"แว่น[*]+", compact) or re.search(r"พรรวษา", compact):
        return True
    if re.search(r"(?:2844|8654|B654)", compact, re.IGNORECASE):
        return True
    return False


def _isolate_sender_block(text_ocr: str) -> str:
    """
    ตัดเฉพาะช่วงข้อความที่เป็น 'ผู้โอน (Sender)' เพื่อป้องกันไม่ให้สับสนกับชื่อ 'น.ส. พรรวษา แว่นแก้ว'
    ซึ่งเป็นผู้รับเงินห้องในทุกสลิป

    หลักการ:
    1. ถ้ามีคำว่า 'จาก' ให้เริ่มจากบรรทัดที่มี 'จาก'
    2. หยุดทันทีเมื่อพบบรรทัดเลขบัญชีผู้โอนตัวแรก (เช่น xxx-x-x, 0203xxxx, ***-***-)
       หรือเมื่อพบคำสำคัญของฝั่งผู้รับ ('ไปยัง', 'ไปที่', 'ถึง', 'พร้อมเพย์', 'แว่น', '2844', '8654')
       วิธีนี้ทำให้ชื่อผู้รับด้านล่างไม่สามารถปะปนเข้ามาในบล็อกผู้โอนได้ในทุกธนาคาร
    """
    lines = text_ocr.splitlines()
    start_idx = 0
    for i, ln in enumerate(lines):
        if re.search(r"(?:^|\s)จาก(?:\s|$)", ln):
            start_idx = i
            break

    account_mask_pat = re.compile(
        r"(?:[xX*]{2,}[-.\s]*[xX\d*]{2,}|0\d{2,3}[xX*]{3,}\d*|\d{3}[-.\s]*[xX*]{3,})"
    )
    receiver_stop_patterns = [
        r"(?:^|\s)(?:ไปยัง|ไปที่|ถึง)(?:\s|$)",
        r"พร้อมเพย์",
        r"e-?wallet",
        r"เติมเงินพร้อมเพย์",
        r"แว่น",
        r"พรรวษา\s+แ[วอ]",
        r"2844",
        r"8654",
        r"B654",
        r"จำนวนเงิน",
        r"ค่าธรรมเนียม",
    ]
    end_idx = len(lines)
    saw_non_empty = False
    for i in range(start_idx, len(lines)):
        ln = lines[i]
        # หากเห็นข้อความฝั่งผู้โอนแล้วอย่างน้อย 1 บรรทัด และเจอเลขบัญชีผู้โอนตัวแรก -> หยุดทันที
        if i > start_idx and saw_non_empty and account_mask_pat.search(ln):
            end_idx = i
            break
        if i > start_idx and any(re.search(pat, ln, re.IGNORECASE) for pat in receiver_stop_patterns):
            end_idx = i
            break
        # เก็บสถานะว่าพบข้อความที่ไม่ใช่แค่คำหัวเรื่อง/เวลา/รหัสอ้างอิงแล้ว
        if (
            not re.search(r"(?:สำเร็จ|รหัสอ้างอิง|เลขที่รายการ|\d{1,2}:\d{2}|^\s*จาก\s*$)", ln)
            and len(strip_thai_marks(ln).strip()) >= 3
        ):
            saw_non_empty = True

    if start_idx > 0 and end_idx == len(lines):
        end_idx = min(len(lines), start_idx + 4)

    return "\n".join(lines[start_idx:end_idx])


def _clean_person_tokens(block: str) -> List[str]:
    """ล้างคำนำหน้า คำว่าธนาคาร เครื่องหมายดอกจัน และเลขบัญชี ออกจากส่วนข้อความผู้โอน"""
    noise_words = [
        "โอนเงินสำเร็จ", "โอนเงินสำเรือ", "เติมเงินสำเร็จ", "รายการสำเร็จ", "รายการเติมเงินสำเร็จ",
        "ธนาคารกสิกรไทย", "ธ.กสิกรไทย", "กสิกรไทย", "ธนาคารกรุงไทย", "กรุงไทย",
        "ธนาคารออมสิน", "ออมสิน", "ธนาคารกรุงเทพ", "กรุงเทพ", "ไทยพาณิชย์",
        "บัญชีทรูมันนี่", "ทรูมันนี่", "จากวอลเล็ท", "truemoney", "krungthai",
        "bangkok bank", "kbank", "make by kbank", "by kbank", "scb", "ttb",
        "ไทยพร้อมเป็นเจ้าภาพ", "การประชุมประจำปี", "สภาผู้ว่าการ",
        "จาก", "จำนวนเงิน", "จำนวน", "รหัสอ้างอิง", "เลขที่รายการ",
        "นางสาว", "น.ส.", "นส.", "นาย", "เด็กหญิง", "ด.ญ.", "เด็กชาย", "ด.ช.",
    ]
    cleaned_lines: List[str] = []
    for ln in block.splitlines():
        cur = ln
        # ข้ามบรรทัดที่เป็นวันที่, เลขบัญชี XXX, หรือรหัสอ้างอิง
        if re.search(r"[xX*]{3,}[-.\s]*[xX\d*]{2,}", cur):
            continue
        if re.search(r"\d{1,2}\s*[ก-ฮa-zA-Z\.\u0e30-\u0e4e]{2,10}\s*\d{2,4}", cur):
            continue
        for nw in noise_words:
            cur = re.sub(re.escape(nw), " ", cur, flags=re.IGNORECASE)
        # คงเฉพาะพยัญชนะและสระภาษาไทย (ไม่รวมเลขไทย ๐-๙)
        cur = re.sub(r"[^ก-ฮะ-์\s]", " ", cur)
        cur = re.sub(r"\s+", " ", cur).strip()
        if len(strip_thai_marks(cur).replace(" ", "")) >= 2:
            cleaned_lines.append(cur)
    return cleaned_lines


def match_sender_to_roster(
    text_p6: str, text_p11: str, roster_df: pd.DataFrame
) -> Tuple[Optional[int], str, float, str]:
    """
    จับคู่ชื่อผู้โอนจากสลิปเข้ากับรายชื่อนักเรียนทั้ง 26 คนในทะเบียนห้อง
    โดยทดสอบทั้งผลลัพธ์จาก --psm 6 และ --psm 11 เพื่อรองรับตัวหนาและพื้นหลังมีลวดลาย
    """
    if roster_df.empty:
        return None, "", 0.0, ""

    lines_p6 = _clean_person_tokens(_isolate_sender_block(text_p6))
    lines_p11 = _clean_person_tokens(_isolate_sender_block(text_p11))
    all_lines = lines_p6 + [ln for ln in lines_p11 if ln not in lines_p6]

    if not all_lines:
        return None, "", 0.0, ""

    candidates = list(all_lines)
    if lines_p6:
        candidates.append(" ".join(lines_p6))
    if lines_p11:
        candidates.append(" ".join(lines_p11))
    raw_preview = all_lines[0]

    best_score = 0.0
    best_row = None

    for _, row in roster_df.iterrows():
        first_name = str(row["First_Name"]).strip()
        last_name = str(row["Last_Name"]).strip()
        first_base = strip_thai_marks(first_name)
        last_base = strip_thai_marks(last_name)

        row_best = 0.0
        for cand in candidates:
            cand_tokens = cand.split()
            if not cand_tokens:
                continue

            for idx_t, tok in enumerate(cand_tokens):
                tok_base = strip_thai_marks(tok)
                if len(tok_base) < 2:
                    continue
                if first_name in tok or first_base in tok_base:
                    s_first = 1.0
                else:
                    s_first = max(
                        SequenceMatcher(None, tok, first_name).ratio(),
                        SequenceMatcher(None, tok_base, first_base).ratio(),
                    )

                bonus = 0.0
                rest = "".join(cand_tokens[idx_t + 1 :])
                if not rest and len(tok) > len(first_name):
                    rest = tok.replace(first_name, "")
                if rest and last_name:
                    rest_base = strip_thai_marks(rest)
                    if last_base and rest_base.startswith(last_base[:1]):
                        bonus += 0.08
                    if len(rest_base) >= 3 and SequenceMatcher(None, rest_base, last_base).ratio() >= 0.65:
                        bonus += 0.12

                score = min(1.0, s_first + bonus)
                if score > row_best:
                    row_best = score

        if row_best > best_score:
            best_score = row_best
            best_row = row

    if best_row is not None and best_score >= 0.62:
        return (
            int(best_row["Student_ID"]),
            str(best_row["Full_Name"]),
            round(float(best_score), 3),
            raw_preview,
        )

    return None, "", round(float(best_score), 3), raw_preview


# ==============================================================================
# ส่วนที่ 5: ฟังก์ชันตรวจสอบสลิป 1 ใบแบบครบวงจร (QR + OCR + ตรวจผู้รับ + เช็กสลิปซ้ำ)
# ==============================================================================
def _analyze_orientation(
    img_bgr: np.ndarray, roster_df: pd.DataFrame
) -> Dict[str, Any]:
    """วิเคราะห์สลิป 1 ทิศทาง พร้อม Otsu OCR เสริมเมื่อข้อมูลยังไม่ครบ"""
    qr_info = detect_and_decode_qr(img_bgr)
    text_p6, text_p11 = extract_ocr_texts(img_bgr)
    text_all = f"{text_p6}\n{text_p11}"

    bank = _detect_bank(text_all, qr_info)
    ref_id = _extract_ref_id(text_all, qr_info)
    date_str, time_str, hour_val, date_th = _extract_datetime(text_p6, text_p11, ref_id)
    amount = _extract_amount(text_p6, text_p11)
    receiver_valid = _check_receiver_valid(text_all)
    pred_id, pred_name, match_conf, raw_sender = match_sender_to_roster(
        text_p6, text_p11, roster_df
    )

    # หากยังมีฟิลด์สำคัญขาดหรือความมั่นใจชื่อผู้โอนต่ำ ให้รัน Otsu OCR เสริม 1 รอบ
    if amount is None or not date_str or not receiver_valid or match_conf < 0.78:
        o_p6, o_p11 = _extract_ocr_otsu(img_bgr)
        o_all = f"{o_p6}\n{o_p11}"
        if not ref_id:
            ref_id = _extract_ref_id(o_all, qr_info)
        if bank == "ไม่ระบุธนาคาร":
            bank = _detect_bank(o_all, qr_info)
        if not date_str:
            date_str, time_str2, hour_val2, date_th2 = _extract_datetime(o_p6, o_p11, ref_id)
            if not time_str:
                time_str, hour_val = time_str2, hour_val2
            if not date_th:
                date_th = date_th2
        elif not time_str:
            _, time_str2, hour_val2, _ = _extract_datetime(o_p6, o_p11, ref_id)
            if time_str2:
                time_str, hour_val = time_str2, hour_val2
        if amount is None:
            amount = _extract_amount(o_p6, o_p11)
        if not receiver_valid:
            receiver_valid = _check_receiver_valid(o_all)
        if match_conf < 0.78:
            o_id, o_name, o_conf, o_raw = match_sender_to_roster(o_p6, o_p11, roster_df)
            if o_conf > match_conf and o_id is not None:
                pred_id, pred_name, match_conf, raw_sender = o_id, o_name, o_conf, o_raw

    return {
        "qr_info": qr_info,
        "bank": bank,
        "ref_id": ref_id,
        "date_str": date_str,
        "time_str": time_str,
        "hour_val": hour_val,
        "date_th": date_th,
        "amount": amount,
        "receiver_valid": receiver_valid,
        "pred_id": pred_id,
        "pred_name": pred_name,
        "match_conf": match_conf,
        "raw_sender": raw_sender,
    }


def verify_single_slip(
    image_source: ImageSource,
    roster_df: Optional[pd.DataFrame] = None,
    existing_df: Optional[pd.DataFrame] = None,
    file_name: str = "",
) -> Dict[str, Any]:
    """
    ตรวจสอบสลิปโอนเงิน 1 ใบแบบครบขั้นตอนตั้งแต่ต้นจนจบ:
    1. โหลดภาพและคำนวณ SHA-256
    2. สแกนและตรวจสอบ Mini-QR Code (พร้อม CRC-16)
    3. อ่านข้อความด้วย Tesseract OCR (ไทย+อังกฤษ) และ Otsu Fallback
    4. รองรับภาพสลิปที่ถูกถ่ายหมุนแนวนอน 90° โดยอัตโนมัติ
    5. ดึงข้อมูล: ธนาคาร, เลขที่อ้างอิง, วันที่, เวลา, จำนวนเงิน, ผู้รับเงิน
    6. จับคู่ชื่อผู้โอนกับทะเบียนนักเรียน 26 คน และตรวจสอบสลิปซ้ำ
    """
    if roster_df is None:
        roster_df = load_roster()

    img_bgr = load_image_bgr(image_source)
    img_hash = compute_image_sha256(image_source)

    best = _analyze_orientation(img_bgr, roster_df)

    # หากอ่านไม่สำเร็จเลยในแนวตั้งปกติ (เช่น ภาพถ่ายหน้าจอที่หมุน 90 องศา) ให้ลองหมุน 90°/270°
    if not best["qr_info"].get("qr_found") and best["amount"] is None and not best["date_str"]:
        def _score(r: Dict[str, Any]) -> float:
            return (
                (2.0 if r["qr_info"].get("qr_found") else 0.0)
                + (1.5 if r["amount"] is not None else 0.0)
                + (1.0 if r["date_str"] else 0.0)
                + (1.0 if r["receiver_valid"] else 0.0)
                + r["match_conf"]
            )

        best_score = _score(best)
        for rot in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
            cand = _analyze_orientation(cv2.rotate(img_bgr, rot), roster_df)
            if _score(cand) > best_score:
                best = cand
                best_score = _score(cand)

    qr_info = best["qr_info"]
    bank = best["bank"]
    ref_id = best["ref_id"]
    date_str = best["date_str"]
    time_str = best["time_str"]
    hour_val = best["hour_val"]
    date_th = best["date_th"]
    amount = best["amount"]
    receiver_valid = best["receiver_valid"]
    pred_id = best["pred_id"]
    pred_name = best["pred_name"]
    match_conf = best["match_conf"]
    raw_sender = best["raw_sender"]

    # ตรวจสอบสลิปซ้ำเทียบกับตารางข้อมูลเดิม (เช็กจาก Ref_ID และ Image_SHA256)
    is_duplicate = False
    if existing_df is not None and not existing_df.empty:
        if ref_id and "Ref_ID" in existing_df.columns:
            existing_refs = existing_df["Ref_ID"].fillna("").astype(str).str.strip()
            if ref_id in set(existing_refs):
                is_duplicate = True
        if not is_duplicate and "Image_SHA256" in existing_df.columns:
            existing_hashes = existing_df["Image_SHA256"].fillna("").astype(str)
            if img_hash in set(existing_hashes):
                is_duplicate = True

    # สรุปสถานะผลการตรวจสอบสลิป
    if is_duplicate:
        status = "สลิปซ้ำ (พบประวัติแล้ว)"
    elif not receiver_valid:
        status = "ไม่พบชื่อ/บัญชีผู้รับเงินห้อง"
    elif amount is None or not date_str:
        status = "ต้องตรวจสอบเพิ่มเติม (ข้อมูลบางส่วนไม่ครบ)"
    elif qr_info.get("qr_valid"):
        status = "ผ่านการตรวจสอบ (QR + ผู้รับถูกต้อง)"
    else:
        status = "ผ่านการตรวจสอบ (OCR - ไม่มี QR)"

    return {
        "File_Name": file_name,
        "OCR_Predicted_Student_ID": pred_id,
        "OCR_Predicted_Name": pred_name,
        "Match_Confidence": match_conf,
        "Raw_Sender_Text": raw_sender,
        "Date": date_str,
        "Time": time_str,
        "Hour": hour_val,
        "Date_TH": date_th,
        "Amount": amount,
        "Bank": bank,
        "Bank_Code": qr_info.get("bank_code", ""),
        "Ref_ID": ref_id,
        "QR_Found": bool(qr_info.get("qr_found")),
        "QR_Valid": bool(qr_info.get("qr_valid")),
        "CRC_Valid": bool(qr_info.get("crc_valid")),
        "QR_Strategy": qr_info.get("strategy_used", ""),
        "Receiver_Valid": bool(receiver_valid),
        "Is_Duplicate": bool(is_duplicate),
        "Verification_Status": status,
        "Image_SHA256": img_hash,
    }
