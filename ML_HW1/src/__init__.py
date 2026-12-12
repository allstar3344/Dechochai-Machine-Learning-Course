"""
แพ็กเกจหลักสำหรับระบบตรวจสอบสลิปเงินห้องและการจัดกลุ่มพฤติกรรมการชำระเงิน (ML_HW1)

ประกอบด้วยโมดูลย่อย:
- config.py             : การตั้งค่าพาธ พจนานุกรมธนาคาร ฟอนต์ไทย และเครื่องมือ OCR
- qr_parser.py          : การโหลดภาพ อ่าน Mini-QR Code ของสลิปไทย และตรวจสอบ CRC-16
- slip_reader.py        : การอ่านข้อความด้วย Tesseract OCR และดึงข้อมูลผู้โอน วันที่ จำนวนเงิน
- batch_extract.py      : การสแกนโฟลเดอร์สลิปจำนวนมากและสร้างไฟล์ตาราง CSV
- clustering_analysis.py: การเตรียมข้อมูล จัดกลุ่ม K-Means / Hierarchical / DBSCAN ประเมินผล และสร้างกราฟ
"""

__all__ = [
    "config",
    "qr_parser",
    "slip_reader",
    "batch_extract",
    "clustering_analysis",
]
