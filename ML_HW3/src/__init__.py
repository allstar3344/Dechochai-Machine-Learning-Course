"""
แพ็กเกจหลักสำหรับระบบจำแนกสลิปเงินห้องและพยากรณ์ยอดโอนด้วย KNN (ML_HW3)

ประกอบด้วยโมดูลย่อย:
- config.py         : ตั้งค่าพาธ โฟลเดอร์ outputs/ รายชื่อฟีเจอร์ และฟอนต์ไทย
- data_loader.py    : โหลดตารางข้อมูลจาก ML_HW2 และดึงค่าสี/ขอบภาพสลิป 28 ค่า
- prepare_data.py   : เตรียมข้อมูล จัดการค่าว่างแบบ Train Median แบ่ง 80/20 และตรวจผล StandardScaler
- plot_charts.py    : วาดผังงานการทำงานและกราฟสำรวจข้อมูล
- train_model.py    : ฝึก Dummy baseline, KNN ก่อน/หลังปรับสเกล ทั้งจำแนกและพยากรณ์
- tune_model.py     : ปรับค่า k, weights, metric ด้วย GridSearchCV ใน Pipeline และวาด K-Curve
- evaluate_model.py : ประเมินผล ทดสอบเพิ่มเติม พยากรณ์ RMSE และเทียบผลกับ Decision Tree (ML_HW2)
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
