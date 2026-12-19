"""
แพ็กเกจหลักสำหรับระบบจำแนกสลิปเงินห้องและพฤติกรรมการจ่ายเงินด้วย Decision Tree (ML_HW2)

ประกอบด้วยโมดูลย่อย:
- config.py         : ตั้งค่าพาธ โฟลเดอร์ outputs/ รายชื่อฟีเจอร์ และฟอนต์ไทย
- data_loader.py    : โหลดตารางข้อมูลและดึงค่าสี/ขอบภาพสลิป 28 ค่า
- prepare_data.py   : เตรียมข้อมูล จัดการค่าว่างแบบ Train Median และตัดคอลัมน์เฉลย
- plot_charts.py    : วาดผังงานการทำงานและกราฟสำรวจข้อมูล
- train_model.py    : ฝึก Decision Tree ค่าเริ่มต้น (Baseline) ทั้ง 3 โจทย์
- tune_model.py     : ปรับค่าพารามิเตอร์ด้วย GridSearchCV และสร้างกราฟเทียบความลึกต้นไม้
- evaluate_model.py : ประเมินผล ทดสอบเพิ่มเติม และถอดกฎการตัดสินใจเป็นข้อความ
"""

__all__ = [
    "config",
    "data_loader",
    "prepare_data",
    "plot_charts",
    "train_model",
    "tune_model",
    "evaluate_model",
]
