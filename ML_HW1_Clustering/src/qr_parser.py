"""
โมดูลสำหรับอ่านภาพสลิปและถอดรหัส Mini-QR Code มาตรฐาน EMVCo / ธนาคารแห่งประเทศไทย

ส่วนประกอบหลักของไฟล์นี้:
1. load_image_bgr()      : โหลดไฟล์รูปภาพสลิป (.jpg, .png, .webp) รองรับพาธภาษาไทย
2. verify_emvco_crc16()  : คำนวณค่า Checksum CRC-16/CCITT-FALSE เพื่อตรวจความถูกต้องของ QR
3. parse_thai_mini_qr()  : แยกข้อมูลโครงสร้าง TLV (รหัสธนาคาร 3 หลัก + เลขที่อ้างอิงรายการ)
4. detect_and_decode_qr(): ค้นหาและสแกน QR Code แบบหลายกลยุทธ์ (ภาพเต็ม, ครอปมุม, ขยาย, Otsu)
"""

# ==============================================================================
# ส่วนที่ 1: นำเข้าไลบรารีสำหรับประมวลผลภาพและการถอดรหัส QR
# ==============================================================================
from __future__ import annotations

import io
from pathlib import Path
from typing import Any, BinaryIO, Dict, Tuple, Union

import cv2
import numpy as np
from PIL import Image

from src.config import BANK_CODE_MAP

ImageSource = Union[str, Path, bytes, BinaryIO, np.ndarray, Image.Image]


# ==============================================================================
# ส่วนที่ 2: โหลดภาพสลิปแบบปลอดภัยกับพาธภาษาไทยและไฟล์หลายสกุล (.webp/.png/.jpg)
# ==============================================================================
def load_image_bgr(image_source: ImageSource) -> np.ndarray:
    """
    โหลดภาพจากพาธไฟล์, ไบต์, อ็อบเจ็กต์ไฟล์ หรือ PIL Image แล้วแปลงเป็น OpenCV BGR array

    เหตุผลที่ใช้ PIL แทน cv2.imread():
    cv2.imread() บน Windows มักอ่านพาธที่มีภาษาไทย (เช่น 'สลิปเงินห้อง') หรือไฟล์ .webp ไม่ได้
    """
    if isinstance(image_source, np.ndarray):
        if image_source.ndim == 2:
            return cv2.cvtColor(image_source, cv2.COLOR_GRAY2BGR)
        return image_source.copy()

    if isinstance(image_source, Image.Image):
        rgb = np.array(image_source.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    if isinstance(image_source, (bytes, bytearray)):
        pil_img = Image.open(io.BytesIO(image_source)).convert("RGB")
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    if isinstance(image_source, (str, Path)):
        pil_img = Image.open(Path(image_source)).convert("RGB")
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    # กรณีเป็น File-like object เช่น st.file_uploader ของ Streamlit
    if hasattr(image_source, "read"):
        raw_bytes = image_source.read()
        if hasattr(image_source, "seek"):
            image_source.seek(0)
        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    raise TypeError(f"ไม่รองรับประเภทข้อมูลรูปภาพ: {type(image_source)}")


# ==============================================================================
# ส่วนที่ 3: ตรวจสอบความถูกต้องของข้อมูล QR ด้วย CRC-16/CCITT-FALSE (มาตรฐาน EMVCo)
# ==============================================================================
def crc16_ccitt_false(data: bytes) -> int:
    """คำนวณค่า CRC-16/CCITT-FALSE (Polynomial 0x1021, Initial Value 0xFFFF)"""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def verify_emvco_crc16(payload: str) -> bool:
    """
    ตรวจสอบ 4 ตัวอักษรฐาน 16 ท้ายสุดของ QR Payload (Tag 9104XXXX)
    ว่าตรงกับค่า CRC-16 ที่คำนวณได้จริงหรือไม่ เพื่อป้องกัน QR ปลอมแปลงหรืออ่านเพี้ยน
    """
    if not payload or len(payload) < 8:
        return False

    # ตามมาตรฐาน Mini-QR สลิปไทย Tag 91 ความยาว 04 จะอยู่ท้ายสุด เช่น ...9104ABCD
    crc_tag_pos = payload.rfind("9104")
    if crc_tag_pos != -1 and crc_tag_pos + 8 == len(payload):
        body_with_tag = payload[: crc_tag_pos + 4]
        expected_hex = payload[crc_tag_pos + 4 :].upper()
        computed_hex = f"{crc16_ccitt_false(body_with_tag.encode('ascii', errors='ignore')):04X}"
        return computed_hex == expected_hex

    return False


# ==============================================================================
# ส่วนที่ 4: แยกโครงสร้าง TLV (Tag-Length-Value) ของ Mini-QR สลิปโอนเงิน
# ==============================================================================
def parse_tlv(text: str) -> Dict[str, str]:
    """แยกสตริงรูปแบบ EMVCo TLV (Tag 2 หลัก + Length 2 หลัก + Value) เป็น Dictionary"""
    result: Dict[str, str] = {}
    idx = 0
    n = len(text)
    while idx + 4 <= n:
        tag = text[idx : idx + 2]
        length_str = text[idx + 2 : idx + 4]
        if not length_str.isdigit():
            break
        length = int(length_str)
        val_start = idx + 4
        val_end = val_start + length
        if val_end > n:
            break
        result[tag] = text[val_start:val_end]
        idx = val_end
    return result


def parse_thai_mini_qr(payload: str) -> Dict[str, Any]:
    """
    ถอดรหัสโครงสร้าง Mini-QR ของสลิปธนาคารไทย

    โครงสร้างมาตรฐาน:
    - Tag 00 -> Sub-tag 00: API ID, Sub-tag 01: รหัสธนาคาร 3 หลัก, Sub-tag 02: เลขที่อ้างอิงสลิป
    - Tag 51 -> รหัสประเทศ (เช่น TH)
    - Tag 91 -> ค่า CRC-16 Checksum
    """
    parsed = {
        "api_id": "",
        "bank_code": "",
        "bank_name": "",
        "ref_id": "",
        "country_code": "",
        "crc_valid": verify_emvco_crc16(payload),
        "raw_payload": payload,
    }

    top_tlv = parse_tlv(payload)
    if "00" in top_tlv:
        sub_tlv = parse_tlv(top_tlv["00"])
        parsed["api_id"] = sub_tlv.get("00", "")
        bank_code = sub_tlv.get("01", "")
        parsed["bank_code"] = bank_code
        parsed["bank_name"] = BANK_CODE_MAP.get(
            bank_code, f"ธนาคารรหัส {bank_code}" if bank_code else ""
        )
        parsed["ref_id"] = sub_tlv.get("02", "")

    parsed["country_code"] = top_tlv.get("51", "")

    # กรณีสำรองหากโครงสร้าง TLV แปลกกว่ามาตรฐาน แต่มีความยาวพอจะดึงรหัสธนาคารและ Ref ID ได้
    if not parsed["bank_code"] and len(payload) > 25 and payload.startswith("00"):
        candidate_code = payload[18:21]
        if candidate_code.isdigit():
            parsed["bank_code"] = candidate_code
            parsed["bank_name"] = BANK_CODE_MAP.get(candidate_code, f"ธนาคารรหัส {candidate_code}")

    return parsed


# ==============================================================================
# ส่วนที่ 5: ค้นหาและอ่าน QR Code บนสลิปแบบหลายกลยุทธ์ (รองรับพื้นหลังมีลวดลาย/ไร้ขอบขาว)
# ==============================================================================
def _add_quiet_zone(img: np.ndarray, pad: int = 36) -> np.ndarray:
    """เติมขอบสีขาวรอบภาพ (Quiet Zone) ช่วยให้อ่าน QR ที่ชิดขอบหรืออยู่บนพื้นหลังสีฟ้าได้ดีขึ้น"""
    if img.ndim == 2:
        return cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    return cv2.copyMakeBorder(
        img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )


def _try_decode(detector: cv2.QRCodeDetector, img: np.ndarray) -> str:
    """พยายามอ่าน QR Code ด้วย OpenCV ทั้งแบบปกติและแบบโค้ง"""
    try:
        text, _, _ = detector.detectAndDecode(img)
        if text:
            return text.strip()
    except Exception:
        pass
    try:
        text, _, _ = detector.detectAndDecodeCurved(img)
        if text:
            return text.strip()
    except Exception:
        pass
    return ""


def _candidate_variants(roi_bgr: np.ndarray) -> list[Tuple[str, np.ndarray]]:
    """สร้างภาพที่ปรับแต่งหลายแบบสำหรับ ROI เดียวกัน เพื่อเพิ่มอัตราการอ่าน QR Code"""
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    padded_gray = _add_quiet_zone(gray, pad=40)
    up_15x = cv2.resize(padded_gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_NEAREST)
    upscaled = cv2.resize(padded_gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    _, otsu = cv2.threshold(upscaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adapt = cv2.adaptiveThreshold(
        upscaled, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 7
    )
    return [
        ("padded_bgr", _add_quiet_zone(roi_bgr, pad=40)),
        ("nearest_1.5x", up_15x),
        ("upscaled_gray", upscaled),
        ("otsu_2x", otsu),
        ("adaptive_2x", adapt),
    ]


def detect_and_decode_qr(img_bgr: np.ndarray) -> Dict[str, Any]:
    """
    ตรวจจับและถอดรหัส QR Code จากภาพสลิปโอนเงินโดยไล่จากวิธีเร็วไปละเอียด

    กลยุทธ์ที่ใช้:
    1. อ่านจากภาพเต็ม (BGR และ Grayscale)
    2. ครอปเฉพาะบริเวณมุมที่ธนาคารมักวาง QR (มุมขวาบนสำหรับ Krungthai,
       มุมขวาล่างสำหรับ K+/SCB/MAKE/BBL/ttb, และส่วนกลางล่างสำหรับ MyMo/GSB)
       แล้วเติมขอบขาว + ขยายภาพ + ทำ Threshold แบบ Otsu และ Adaptive
    """
    detector = cv2.QRCodeDetector()
    h, w = img_bgr.shape[:2]

    # ขั้นที่ 1: ลองอ่านจากภาพเต็มก่อน (รวดเร็วที่สุด)
    for name, candidate in (
        ("full_bgr", img_bgr),
        ("full_gray", cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)),
    ):
        payload = _try_decode(detector, candidate)
        if payload:
            info = parse_thai_mini_qr(payload)
            info["qr_found"] = True
            info["qr_valid"] = bool(info["crc_valid"] or info["ref_id"])
            info["strategy_used"] = name
            return info

    # ขั้นที่ 2: กำหนดพื้นที่สนใจ (ROI) ตามตำแหน่ง QR ของสลิปแต่ละธนาคาร
    rois = [
        ("top_right", img_bgr[0 : int(h * 0.45), int(w * 0.55) : w]),
        ("bottom_right", img_bgr[int(h * 0.45) : h, int(w * 0.40) : w]),
        ("bottom_center", img_bgr[int(h * 0.50) : h, int(w * 0.15) : int(w * 0.85)]),
        ("bottom_half", img_bgr[int(h * 0.50) : h, 0:w]),
        ("top_half", img_bgr[0 : int(h * 0.50), 0:w]),
    ]

    for roi_name, roi in rois:
        if roi.size == 0:
            continue
        for var_name, img_var in _candidate_variants(roi):
            payload = _try_decode(detector, img_var)
            if payload:
                info = parse_thai_mini_qr(payload)
                info["qr_found"] = True
                info["qr_valid"] = bool(info["crc_valid"] or info["ref_id"])
                info["strategy_used"] = f"{roi_name}:{var_name}"
                return info

    # กรณีไม่พบ QR Code หรือสลิปไม่มี QR
    return {
        "qr_found": False,
        "qr_valid": False,
        "crc_valid": False,
        "api_id": "",
        "bank_code": "",
        "bank_name": "",
        "ref_id": "",
        "country_code": "",
        "raw_payload": "",
        "strategy_used": "not_found",
    }
