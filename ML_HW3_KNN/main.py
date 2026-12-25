"""
ไฟล์หลักสำหรับรันการทำงานของ ML_HW3 (KNN) ครบทั้ง 6 ขั้นตอนต่อเนื่อง
วิธีรัน: python main.py

ลำดับการทำงาน:
- STEP 1 (src/data_loader.py)    : โหลดตารางข้อมูลจาก ML_HW2 และค่าสี/ขอบภาพสลิป 28 ตัว
- STEP 2 (src/prepare_data.py)   : เตรียมข้อมูล แบ่ง Train/Test และตรวจผล StandardScaler
- STEP 3 (src/plot_charts.py)    : สร้างผังงานและกราฟสำรวจข้อมูลเบื้องต้น
- STEP 4 (src/train_model.py)    : ฝึก Dummy baseline และ KNN ค่าเริ่มต้น (ก่อน/หลังปรับสเกล)
- STEP 5 (src/tune_model.py)     : ปรับค่า k, weights, metric ด้วย GridSearchCV
- STEP 6 (src/evaluate_model.py) : ประเมินผล พยากรณ์ RMSE และเทียบผลกับ Decision Tree (ML_HW2)
"""

# ==============================================================================
# ส่วนที่ 1: นำเข้าโมดูลย่อยทั้ง 6 ขั้นตอนจากโฟลเดอร์ src
# ==============================================================================
from __future__ import annotations

import time
from typing import Callable

from src import (
    data_loader,
    evaluate_model,
    plot_charts,
    prepare_data,
    train_model,
    tune_model,
)
from src.config import configure_console_utf8


# ==============================================================================
# ส่วนที่ 2: ฟังก์ชันรันทีละขั้นตอนพร้อมจับเวลาการทำงาน
# ==============================================================================
def run_step(name: str, func: Callable[[], None]) -> None:
    """รันฟังก์ชันของแต่ละขั้นตอน พร้อมพิมพ์หัวข้อและเวลาที่ใช้เป็นวินาที"""
    print("\n" + "=" * 68)
    print(name)
    print("=" * 68)
    start = time.time()
    func()
    print(f">> เสร็จสิ้นภายใน {time.time() - start:.2f} วินาที")


def main() -> None:
    """รันขั้นตอนการทำงานทั้งหมดของ ML_HW3 (KNN จำแนกและพยากรณ์)"""
    configure_console_utf8()
    total_start = time.time()

    run_step("STEP 1 : โหลดข้อมูลและค่าสีภาพ (src/data_loader.py)", data_loader.main)
    run_step("STEP 2 : เตรียมข้อมูลและแบ่ง Train/Test (src/prepare_data.py)", prepare_data.main)
    run_step("STEP 3 : สร้างผังงานและกราฟสำรวจข้อมูล (src/plot_charts.py)", plot_charts.main)
    run_step("STEP 4 : ฝึก Dummy & KNN ค่าเริ่มต้น (src/train_model.py)", train_model.main)
    run_step("STEP 5 : ปรับค่า k/weights/metric ด้วย GridSearchCV (src/tune_model.py)", tune_model.main)
    run_step("STEP 6 : ประเมินผล พยากรณ์ RMSE และเทียบ ML_HW2 (src/evaluate_model.py)", evaluate_model.main)

    print("\n" + "=" * 68)
    print(f"รันครบทุกขั้นตอนเรียบร้อยใน {time.time() - total_start:.2f} วินาที")
    print("ดูผลลัพธ์ได้ที่: outputs/tables/, outputs/figures/, outputs/models/,")
    print("                 และ outputs/evaluation_summary.json")
    print("=" * 68)


if __name__ == "__main__":
    main()
