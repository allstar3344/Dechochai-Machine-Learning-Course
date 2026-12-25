"""
ขั้นตอนที่ 3: สร้างผังงานระบบและกราฟสำรวจข้อมูลเบื้องต้น (EDA)
สามารถรันไฟล์นี้เดี่ยว ๆ ได้ด้วยคำสั่ง: python src/plot_charts.py

กราฟที่สร้างในโฟลเดอร์ outputs/figures/:
1. 00_system_flowchart.png     : ผังงานขั้นตอนการทำงานของระบบ ML_HW2
2. 02_eda_binary_payment.png   : สำรวจข้อมูลโจทย์ที่ 1 (ปกติ 40 บ. vs รวบยอด >40 บ.)
3. 02_eda_behavior_clusters.png: สำรวจข้อมูลโจทย์ที่ 2 (กลุ่มพฤติกรรม C0-C3 จาก ML_HW1)
4. 02_eda_multiclass_bank.png  : สำรวจข้อมูลโจทย์ที่ 3 (ธนาคาร 5 กลุ่ม ค่าสีภาพ และสหสัมพันธ์ตัวแปร)
"""

# ==============================================================================
# ส่วนที่ 1: นำเข้าไลบรารีและโหลดข้อมูลที่ผ่านการเตรียมแล้ว
# ==============================================================================
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# เพิ่มโฟลเดอร์ ML_HW2 เข้าสู่ sys.path เพื่อให้รันสคริปต์นี้โดยตรงได้
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import prepare_data
from src.config import (
    BANK_CLASSES,
    BEH_CLASS_NAMES,
    BIN_CLASS_NAMES,
    CSV_DIR,
    PLOT_DIR,
    SUMMARY_CSV,
    configure_console_utf8,
    ensure_dirs,
    setup_thai_matplotlib,
)


# ==============================================================================
# ส่วนที่ 2: วาดผังงานระบบ (System Flowchart)
# ==============================================================================
def plot_system_flowchart(out_path: Path) -> None:
    """วาดผังงานระบบ ML_HW2 (Decision Tree Classification) แบบ 2 แถวต่อเนื่อง"""
    setup_thai_matplotlib()
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(
        50,
        94.5,
        "ผังงานระบบการจำแนกประเภทข้อมูลสลิปเงินห้องด้วย Decision Tree (ML_HW2)",
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold",
        color="#1A365D",
    )

    def draw_box(x: float, y: float, w: float, h: float, title: str, desc: str, face: str, edge: str) -> None:
        box = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.6,rounding_size=2.0",
            facecolor=face,
            edgecolor=edge,
            linewidth=2.0,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center", fontsize=10.8, fontweight="bold", color="#1A202C")
        ax.text(x + w / 2, y + h * 0.28, desc, ha="center", va="center", fontsize=9.0, color="#2D3748")

    def draw_arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.5,head_length=0.8", lw=2.0, color="#4A5568"),
        )

    # แถวบน (ซ้าย -> ขวา): โหลดข้อมูล -> เตรียมข้อมูล -> นิยาม 3 โจทย์จำแนก
    draw_box(
        3,
        66,
        28,
        20,
        "1. นำเข้าข้อมูล & สกัดฟีเจอร์ภาพ",
        "ตารางจาก ML_HW1 (117 สลิป / 26 คน)\n+ สกัดสีและขอบ 28 ฟีเจอร์ (RGB/HSV)",
        "#EBF8FF",
        "#3182CE",
    )
    draw_box(
        36,
        66,
        28,
        20,
        "2. เตรียมข้อมูลและแบ่งชุด",
        "ตัดคอลัมน์เฉลยและขนาดภาพ • แทนค่าว่างด้วย Median\nตรวจ StandardScaler • แบ่ง 80/20",
        "#E6FFFA",
        "#319795",
    )
    draw_box(
        69,
        66,
        28,
        20,
        "3. แบ่งโจทย์จำแนก 3 แบบ",
        "• ปกติ (40 บ.) vs รวบยอด (>40 บ.)\n• กลุ่มพฤติกรรม C0..C2 (แยก C3)\n• ธนาคาร 5 กลุ่มจากสีภาพ",
        "#FEFCBF",
        "#D69E2E",
    )

    draw_arrow(31.8, 76, 35.2, 76)
    draw_arrow(64.8, 76, 68.2, 76)

    # แถวกลาง (ขวา -> ซ้าย): Baseline -> GridSearchCV -> ประเมินและทดสอบความทนทาน
    draw_box(
        69,
        36,
        28,
        20,
        "4. ฝึก Decision Tree พื้นฐาน",
        "พารามิเตอร์เริ่มต้น (Default Params)\nตรวจวัดอาการ Overfitting บน Train/Test",
        "#F0FFF4",
        "#38A169",
    )
    draw_box(
        36,
        36,
        28,
        20,
        "5. ปรับจูนด้วย GridSearchCV",
        "ปรับ max_depth, min_samples_leaf,\nmin_samples_split, criterion (Gini/Entropy)",
        "#FAF5FF",
        "#805AD5",
    )
    draw_box(
        3,
        36,
        28,
        20,
        "6. ประเมินผลและทดสอบเพิ่มเติม",
        "Accuracy, Precision, Recall, F1, CM\n+ GroupKFold / Chrono / LOOCV / No-QR",
        "#FFF5F5",
        "#E53E3E",
    )

    draw_arrow(83, 65.2, 83, 56.8)
    draw_arrow(68.2, 46, 64.8, 46)
    draw_arrow(35.2, 46, 31.8, 46)

    # แถวล่าง: บันทึกและแสดงผล
    draw_box(
        16,
        8,
        68,
        18,
        "7. บันทึกผลลัพธ์และแสดงผล",
        "บันทึกโมเดล (outputs/models/), ตาราง, กราฟ,\nไฟล์สรุป, Notebook และเว็บ Streamlit (app.py)",
        "#EDF2F7",
        "#2B6CB0",
    )
    draw_arrow(17, 35.2, 33, 26.8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# ส่วนที่ 3: กราฟสำรวจข้อมูลเบื้องต้น (EDA) ทั้ง 3 โจทย์ย่อย
# ==============================================================================
def plot_eda_binary_payment(full_bin: pd.DataFrame, out_path: Path) -> None:
    """วาดกราฟ EDA โจทย์ที่ 1 (Binary): สัดส่วนคลาส, Boxplot ปัจจัยสำคัญ, และการโอนรายวันในสัปดาห์"""
    setup_thai_matplotlib()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    fig.suptitle(
        "สำรวจข้อมูลโจทย์ที่ 1 (Binary): รูปแบบการโอนปกติ 40 บาท vs โอนรวบยอด (>40 บาท)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    # แผง 1: จำนวนตัวอย่างแยกตามคลาส
    ax = axes[0]
    counts = full_bin["y_bin"].value_counts().reindex([0, 1], fill_value=0)
    colors = ["#3182CE", "#DD6B20"]
    bars = ax.bar(BIN_CLASS_NAMES, counts.values, color=colors, width=0.55)
    ax.set_title("สัดส่วนคลาสเป้าหมาย (N = 116 ใบ)", fontweight="bold")
    ax.set_ylabel("จำนวนสลิป (ใบ)")
    ax.set_ylim(0, counts.max() * 1.2)
    for b in bars:
        h = b.get_height()
        pct = h * 100.0 / len(full_bin)
        ax.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{int(h)} ใบ\n({pct:.1f}%)", ha="center", fontsize=9.5, fontweight="bold")

    # แผง 2: การกระจายยอดค้างคาดการณ์ (expected_due_gap) แยกตามคลาส
    ax = axes[1]
    plot_df = full_bin.copy()
    plot_df["ประเภทการโอน"] = plot_df["y_bin"].map({0: BIN_CLASS_NAMES[0], 1: BIN_CLASS_NAMES[1]})
    sns.boxplot(
        data=plot_df,
        x="ประเภทการโอน",
        y="expected_due_gap",
        hue="ประเภทการโอน",
        palette={"ปกติ (40 บ.)": "#63B3ED", "รวบยอด (>40 บ.)": "#F6AD55"},
        legend=False,
        ax=ax,
    )
    ax.axhline(60, color="#E53E3E", linestyle="--", linewidth=1.3, label="เกณฑ์แบ่ง ~60 บาท")
    ax.set_title("ยอดค้างคาดการณ์ก่อนจ่าย (expected_due_gap)", fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("ยอดค้างคาดการณ์ (บาท)")
    ax.legend(fontsize=8.5, loc="upper left")

    # แผง 3: สัดส่วนการโอนแยกตามวันในสัปดาห์
    ax = axes[2]
    day_names = ["จ.", "อ.", "พ.", "พฤ.", "ศ.", "ส.", "อา."]
    ct = pd.crosstab(full_bin["day_of_week"], full_bin["y_bin"]).reindex(index=range(7), columns=[0, 1], fill_value=0)
    x = np.arange(7)
    ax.bar(x, ct[0].values, label=BIN_CLASS_NAMES[0], color="#3182CE")
    ax.bar(x, ct[1].values, bottom=ct[0].values, label=BIN_CLASS_NAMES[1], color="#DD6B20")
    ax.set_xticks(x)
    ax.set_xticklabels(day_names)
    ax.set_title("จำนวนการโอนแยกตามวันในสัปดาห์", fontweight="bold")
    ax.set_ylabel("จำนวนสลิป (ใบ)")
    ax.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_eda_behavior_clusters(summary_df: pd.DataFrame, out_path: Path) -> None:
    """วาดกราฟ EDA โจทย์ที่ 2: จำนวนนักเรียนในแต่ละกลุ่มพฤติกรรม ML_HW1 และการกระจายรายคน"""
    setup_thai_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    fig.suptitle(
        "สำรวจข้อมูล: กลุ่มพฤติกรรมการชำระเงิน 26 คน (จาก ML_HW1)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    # แผง 1: จำนวนคนในแต่ละกลุ่ม C0..C3
    ax = axes[0]
    labels_short = [
        "C0: จ่ายสม่ำเสมอ",
        "C1: กึ่งรวบยอด",
        "C2: รวบยอด",
        "C3: ยังไม่ชำระ",
    ]
    counts = summary_df["Cluster"].value_counts().reindex([0, 1, 2, 3], fill_value=0)
    colors = ["#38A169", "#3182CE", "#D69E2E", "#E53E3E"]
    bars = ax.bar(labels_short, counts.values, color=colors, width=0.58)
    ax.set_title("จำนวนนักเรียนในแต่ละกลุ่มพฤติกรรม (26 คน)", fontweight="bold")
    ax.set_ylabel("จำนวนนักเรียน (คน)")
    ax.set_ylim(0, counts.max() * 1.25)
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.3, f"{int(h)} คน", ha="center", fontsize=9.5, fontweight="bold")

    # แผง 2: Scatter ระหว่าง payment_count กับ active_span_days (ตัวแปรหลักที่ Decision Tree ใช้แยก)
    ax = axes[1]
    paid = summary_df[summary_df["has_paid"] == 1].copy()
    palette = {0: "#38A169", 1: "#3182CE", 2: "#D69E2E"}
    for cid, name in enumerate(BEH_CLASS_NAMES):
        sub = paid[paid["Cluster"] == cid]
        # เพิ่ม jitter เล็กน้อยเพื่อไม่ให้จุดทับกันสนิท
        rng = np.random.default_rng(42 + cid)
        jx = sub["payment_count"] + rng.uniform(-0.12, 0.12, size=len(sub))
        jy = sub["active_span_days"] + rng.uniform(-0.6, 0.6, size=len(sub))
        ax.scatter(jx, jy, s=90, color=palette[cid], label=f"{name} ({len(sub)} คน)", edgecolor="white", linewidth=0.9)

    ax.axvline(4.5, color="#2D3748", linestyle="--", linewidth=1.3, label="เส้นแบ่ง payment_count = 4.5")
    ax.axhline(27.5, color="#805AD5", linestyle=":", linewidth=1.4, label="เส้นแบ่ง span = 27.5 วัน")
    ax.set_title("ความสัมพันธ์จำนวนครั้ง vs ระยะเวลาการโอน (25 คนที่ชำระแล้ว)", fontweight="bold")
    ax.set_xlabel("จำนวนครั้งที่โอน (payment_count)")
    ax.set_ylabel("ช่วงระยะเวลาตั้งแต่ครั้งแรกถึงล่าสุด (วัน)")
    ax.legend(fontsize=8.3, loc="lower right")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_eda_multiclass_bank(full_bank: pd.DataFrame, full_bin: pd.DataFrame, out_path: Path) -> None:
    """วาดกราฟ EDA โจทย์ที่ 3: จำนวนสลิปตามกลุ่มธนาคาร, Heatmap สีภาพสลิป, และสหสัมพันธ์ฟีเจอร์"""
    setup_thai_matplotlib()
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.6))
    fig.suptitle(
        "สำรวจข้อมูล: สลิปตามธนาคาร 5 กลุ่มและความสัมพันธ์ของตัวแปร",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    # แผง 1: จำนวนสลิปแยกตาม 5 คลาสธนาคาร
    ax = axes[0]
    vc = full_bank["Bank_Class"].value_counts().reindex(BANK_CLASSES, fill_value=0)
    bank_colors = ["#38A169", "#3182CE", "#00A88F", "#718096", "#805AD5"]
    bars = ax.barh(vc.index[::-1], vc.values[::-1], color=bank_colors[::-1])
    ax.set_title("จำนวนสลิป 5 คลาสธนาคาร (N = 117)", fontweight="bold")
    ax.set_xlabel("จำนวนสลิป (ใบ)")
    ax.set_xlim(0, vc.max() * 1.25)
    for b in bars:
        w = b.get_width()
        ax.text(w + 0.5, b.get_y() + b.get_height() / 2, f"{int(w)} ใบ", va="center", fontsize=9, fontweight="bold")

    # แผง 2: ค่าเฉลี่ยฟีเจอร์สีภาพเด่นของแต่ละธนาคาร
    ax = axes[1]
    key_vis = ["r_mean", "g_mean", "b_mean", "pct_green", "pct_blue", "pct_purple", "pct_pink", "pct_white", "bot_r", "top_b"]
    vis_mean = full_bank.groupby("Bank_Class")[key_vis].mean().reindex(BANK_CLASSES)
    # ปรับสเกลรายคอลัมน์เฉพาะการแสดงสี Heatmap เพื่อเทียบโทนเด่นระหว่างธนาคาร
    vis_norm = (vis_mean - vis_mean.min()) / (vis_mean.max() - vis_mean.min() + 1e-9)
    annot_txt = np.vectorize(lambda v: f"{v:.2f}")(vis_mean.to_numpy())
    sns.heatmap(
        vis_norm.to_numpy(),
        annot=annot_txt,
        fmt="",
        cmap="YlGnBu",
        xticklabels=key_vis,
        yticklabels=BANK_CLASSES,
        cbar=False,
        linewidths=0.4,
        annot_kws={"fontsize": 7.5},
        ax=ax,
    )
    ax.set_title("โปรไฟล์ค่าเฉลี่ยสีและขอบภาพแยกตามธนาคาร", fontweight="bold")
    ax.tick_params(axis="x", rotation=35, labelsize=8)

    # แผง 3: สหสัมพันธ์ฟีเจอร์หลักของโจทย์ที่ 1
    ax = axes[2]
    corr_cols = [
        "expected_due_gap",
        "prev_amount",
        "cum_before",
        "slip_seq",
        "days_since_prev",
        "days_from_start",
        "hour",
        "y_bin",
    ]
    corr = full_bin[corr_cols].corr()
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        linewidths=0.4,
        annot_kws={"fontsize": 7.5},
        cbar=False,
        ax=ax,
    )
    ax.set_title("สหสัมพันธ์ฟีเจอร์หลัก (โจทย์ Binary)", fontweight="bold")
    ax.tick_params(axis="x", rotation=35, labelsize=8)
    ax.tick_params(axis="y", labelsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# ส่วนที่ 4: รันการสร้างภาพทั้งหมด
# ==============================================================================
def main() -> None:
    """จุดเริ่มต้นขั้นตอนที่ 3: วาดผังงานระบบและกราฟ EDA ทั้งหมด"""
    configure_console_utf8()
    ensure_dirs()

    if not (CSV_DIR / "full_bin.csv").exists() or not (CSV_DIR / "full_bank.csv").exists():
        prepare_data.main()

    full_bin = pd.read_csv(CSV_DIR / "full_bin.csv", encoding="utf-8-sig")
    full_bank = pd.read_csv(CSV_DIR / "full_bank.csv", encoding="utf-8-sig")
    summary_df = pd.read_csv(SUMMARY_CSV, encoding="utf-8-sig")

    plot_system_flowchart(PLOT_DIR / "00_system_flowchart.png")
    plot_eda_binary_payment(full_bin, PLOT_DIR / "02_eda_binary_payment.png")
    plot_eda_behavior_clusters(summary_df, PLOT_DIR / "02_eda_behavior_clusters.png")
    plot_eda_multiclass_bank(full_bank, full_bin, PLOT_DIR / "02_eda_multiclass_bank.png")

    print("=== ขั้นตอนที่ 3: สร้างผังงานและกราฟสำรวจข้อมูล ===")
    for name in (
        "00_system_flowchart.png",
        "02_eda_binary_payment.png",
        "02_eda_behavior_clusters.png",
        "02_eda_multiclass_bank.png",
    ):
        print(f"- สร้างรูป {PLOT_DIR / name} สำเร็จ")


if __name__ == "__main__":
    main()
