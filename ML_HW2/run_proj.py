"""
สคริปต์หลักสำหรับรันโปรเจกต์ ML_HW2 ครบทั้ง 6 ขั้นตอนต่อเนื่อง (Pipeline Master Runner)
วิธีรัน: python run_proj.py

ลำดับขั้นตอนการทำงาน (ออกแบบตามโครงสร้างมาตรฐาน ML-03-Classification):
- STEP 1 (load_data.py)     : โหลดตารางข้อมูลและสกัดฟีเจอร์ภาพสลิป 28 ตัว
- STEP 2 (preprocess.py)    : ทำความสะอาด ตัด Data Leakage ปรับสเกลตรวจทาน และแบ่ง Train/Test
- STEP 3 (plot_data.py)     : สร้างผังงานระบบ (Flowchart) และกราฟสำรวจข้อมูล (EDA)
- STEP 4 (decision_tree.py) : ฝึก Decision Tree พื้นฐาน (Baseline)
- STEP 5 (fine_tune.py)     : ปรับจูนพารามิเตอร์ด้วย GridSearchCV + Depth Curve
- STEP 6 (dt_test.py)       : ประเมินผล เปรียบเทียบ Baseline vs Tuned และทดสอบความทนทาน
"""

# ==============================================================================
# ส่วนที่ 1: นำเข้าโมดูลย่อยทั้ง 6 ขั้นตอน
# ==============================================================================
from __future__ import annotations

import time
from typing import Callable

import decision_tree
import dt_test
import fine_tune
import load_data
import plot_data
import preprocess
from config import configure_console_utf8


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
    """รันไปป์ไลน์การจำแนกประเภทข้อมูลสลิปเงินห้องครบทั้ง 6 ขั้นตอน"""
    configure_console_utf8()
    total_start = time.time()

    run_step("STEP 1 : โหลดข้อมูลและสกัดฟีเจอร์ภาพ (load_data.py)", load_data.main)
    run_step("STEP 2 : เตรียมข้อมูล ตัด Leakage และแบ่ง Train/Test (preprocess.py)", preprocess.main)
    run_step("STEP 3 : สร้างผังงานระบบและกราฟ EDA (plot_data.py)", plot_data.main)
    run_step("STEP 4 : ฝึก Baseline Decision Tree (decision_tree.py)", decision_tree.main)
    run_step("STEP 5 : ปรับจูนพารามิเตอร์ด้วย GridSearchCV (fine_tune.py)", fine_tune.main)
    run_step("STEP 6 : ประเมินผลและทดสอบความทนทาน (dt_test.py)", dt_test.main)

    print("\n" + "=" * 68)
    print(f"รันครบทุกขั้นตอนเรียบร้อยใน {time.time() - total_start:.2f} วินาที")
    print("ตรวจสอบผลลัพธ์ได้ที่: result_csv/, result_plot/ และ model/")
    print("=" * 68)


if __name__ == "__main__":
    main()
