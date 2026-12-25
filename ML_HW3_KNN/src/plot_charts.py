"""
ขั้นตอนที่ 3: สร้างผังงานระบบและกราฟสำรวจข้อมูลเบื้องต้นสำหรับ KNN
สามารถรันไฟล์นี้เดี่ยว ๆ ได้ด้วยคำสั่ง: python src/plot_charts.py

กราฟที่สร้างในโฟลเดอร์ outputs/figures/:
1. 00_system_flowchart.png    : ผังงานขั้นตอนการทำงานของระบบ ML_HW3 (KNN)
2. 02_eda_scaling_effect.png  : เปรียบเทียบช่วงค่าตัวแปรก่อนและหลังปรับสเกลด้วย StandardScaler
3. 02_eda_pca_neighbors.png   : ภาพ PCA 2D แสดงกลุ่มเพื่อนบ้านหลังปรับสเกล (พฤติกรรมผู้โอนและธนาคาร)
"""

# ==============================================================================
# ส่วนที่ 1: นำเข้าไลบรารีและโหลดข้อมูลที่ผ่านการเตรียมแล้ว
# ==============================================================================
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import prepare_data
from src.config import (
    BANK_CLASSES,
    BANK_FEATURES,
    BEH_CLASS_NAMES,
    BEH_FEATURES,
    BIN_FEATURES,
    CSV_DIR,
    PLOT_DIR,
    RANDOM_STATE,
    configure_console_utf8,
    ensure_dirs,
    setup_thai_matplotlib,
)


# ==============================================================================
# ส่วนที่ 2: วาดผังงานระบบ ML_HW3 (KNN จำแนก + พยากรณ์)
# ==============================================================================
def plot_system_flowchart(out_path: Path) -> None:
    """วาดผังงานระบบ KNN แบบ 2 แถวต่อเนื่อง (7 กล่อง)"""
    setup_thai_matplotlib()
    fig, ax = plt.subplots(figsize=(14.5, 8.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(
        50,
        94.5,
        "ผังงานระบบจำแนกสลิปเงินห้องและพยากรณ์ยอดโอนด้วย KNN (ML_HW3)",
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
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=10.6, fontweight="bold", color="#1A202C")
        ax.text(x + w / 2, y + h * 0.28, desc, ha="center", va="center", fontsize=8.8, color="#2D3748")

    def draw_arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.5,head_length=0.8", lw=2.0, color="#4A5568"),
        )

    draw_box(
        3, 66, 28, 20,
        "1. นำเข้าข้อมูลจาก ML_HW2",
        "117 สลิป / นักเรียน 26 คน\n+ ค่าสีและขอบภาพ 28 ตัวแปร",
        "#EBF8FF", "#3182CE",
    )
    draw_box(
        36, 66, 28, 20,
        "2. เตรียมข้อมูลและ StandardScaler",
        "ตัดคอลัมน์เฉลย • แทนค่าว่าง Train Median\nแบ่ง 80/20 • ปรับสเกลเฉพาะชุด Train",
        "#E6FFFA", "#319795",
    )
    draw_box(
        69, 66, 28, 20,
        "3. แบ่ง 4 โจทย์ทดลอง (KNN)",
        "• ปกติ (40 บ.) vs รวบยอด (>40 บ.)\n• กลุ่มพฤติกรรม C0..C2 • ธนาคาร 5 กลุ่ม\n• พยากรณ์ยอดโอน (บาท, RMSE)",
        "#FEFCBF", "#D69E2E",
    )
    draw_arrow(31.8, 76, 35.2, 76)
    draw_arrow(64.8, 76, 68.2, 76)

    draw_box(
        69, 36, 28, 20,
        "4. ฝึก Dummy & KNN ค่าเริ่มต้น",
        "เทียบ Dummy, KNN ไม่ปรับสเกล\nและ KNN + StandardScaler (k=5)",
        "#F0FFF4", "#38A169",
    )
    draw_box(
        36, 36, 28, 20,
        "5. ปรับค่าด้วย GridSearchCV",
        "ปรับ k, weights (uniform/distance)\nและระยะทาง (euclidean/manhattan)",
        "#FAF5FF", "#805AD5",
    )
    draw_box(
        3, 36, 28, 20,
        "6. ประเมินผล & เทียบ ML_HW2",
        "Accuracy, F1, CM, RMSE, GroupKFold\nLOOCV, สลิปไม่มี QR vs Decision Tree",
        "#FFF5F5", "#E53E3E",
    )
    draw_arrow(83, 65.2, 83, 56.8)
    draw_arrow(68.2, 46, 64.8, 46)
    draw_arrow(35.2, 46, 31.8, 46)

    draw_box(
        16, 8, 68, 18,
        "7. บันทึกผลลัพธ์และแสดงผล",
        "บันทึกโมเดล (outputs/models/), ตาราง CSV, กราฟ 11 ภาพ,\nไฟล์ evaluation_summary.json, Notebook และเว็บ Streamlit (app.py)",
        "#EDF2F7", "#2B6CB0",
    )
    draw_arrow(17, 35.2, 33, 26.8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# ส่วนที่ 3: กราฟแสดงผลกระทบของสเกลตัวแปร และภาพ PCA 2D ของกลุ่มเพื่อนบ้าน
# ==============================================================================
def plot_scaling_effect(tr_bin: pd.DataFrame, tr_beh: pd.DataFrame, out_path: Path) -> None:
    """เปรียบเทียบช่วงค่าตัวแปรก่อนและหลังใช้ StandardScaler"""
    setup_thai_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 8.8))
    fig.suptitle(
        "เหตุผลที่ KNN ต้องใช้ StandardScaler: เปรียบเทียบช่วงค่าตัวแปรก่อนและหลังปรับสเกล (ชุด Train)",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )

    datasets = [
        (0, tr_bin[BIN_FEATURES], "โจทย์ 1 & 4: ตัวแปรรายสลิป (Train N=92)"),
        (1, tr_beh[BEH_FEATURES], "โจทย์ 2: ตัวแปรพฤติกรรมผู้โอน (Train N=20)"),
    ]
    for row_idx, df_num, label in datasets:
        ax_raw = axes[row_idx, 0]
        raw_vals = [df_num[c].to_numpy(dtype=float) for c in df_num.columns]
        ax_raw.boxplot(
            raw_vals,
            vert=False,
            tick_labels=list(df_num.columns),
            patch_artist=True,
            boxprops=dict(facecolor="#FC8181", alpha=0.75),
        )
        ax_raw.set_title(f"{label} — ก่อนปรับสเกล", fontsize=11, fontweight="bold")
        ax_raw.set_xlabel("ค่าดิบ (หน่วยต่างกันมาก เช่น บาท vs 0/1)")
        ax_raw.grid(axis="x", alpha=0.25)
        ax_raw.tick_params(axis="y", labelsize=8.5)

        ax_scl = axes[row_idx, 1]
        scaled_mat = StandardScaler().fit_transform(df_num.to_numpy(dtype=float))
        scl_vals = [scaled_mat[:, j] for j in range(df_num.shape[1])]
        ax_scl.boxplot(
            scl_vals,
            vert=False,
            tick_labels=list(df_num.columns),
            patch_artist=True,
            boxprops=dict(facecolor="#63B3ED", alpha=0.80),
        )
        ax_scl.axvline(0.0, color="#2D3748", linestyle="--", linewidth=0.9)
        ax_scl.set_title(f"{label} — หลังปรับ StandardScaler", fontsize=11, fontweight="bold")
        ax_scl.set_xlabel("ค่า Z-score (Mean = 0, Std = 1)")
        ax_scl.grid(axis="x", alpha=0.25)
        ax_scl.tick_params(axis="y", labelsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_pca_neighbors(full_beh: pd.DataFrame, full_bank: pd.DataFrame, out_path: Path) -> None:
    """วาด PCA 2D หลังปรับ StandardScaler เพื่อให้เห็นความใกล้เคียงของจุดข้อมูล (เพื่อนบ้าน KNN)"""
    setup_thai_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))
    fig.suptitle(
        "แผนภาพ PCA 2D แสดงระยะห่างของกลุ่มข้อมูลหลังปรับสเกล (พื้นที่เพื่อนบ้านของ KNN)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )

    ax = axes[0]
    X_beh_s = StandardScaler().fit_transform(full_beh[BEH_FEATURES].to_numpy(dtype=float))
    pca_beh = PCA(n_components=2, random_state=RANDOM_STATE)
    Z_beh = pca_beh.fit_transform(X_beh_s)
    var_beh = pca_beh.explained_variance_ratio_ * 100.0
    beh_colors = {0: "#38A169", 1: "#3182CE", 2: "#D69E2E"}
    for cid in (0, 1, 2):
        mask = full_beh["Cluster"].to_numpy() == cid
        ax.scatter(
            Z_beh[mask, 0],
            Z_beh[mask, 1],
            s=105,
            color=beh_colors[cid],
            edgecolor="#1A202C",
            linewidth=0.8,
            label=BEH_CLASS_NAMES[cid],
            alpha=0.92,
        )
    for i, sid in enumerate(full_beh["Student_ID"].tolist()):
        ax.text(Z_beh[i, 0] + 0.08, Z_beh[i, 1] + 0.06, f"{int(sid):02d}", fontsize=8, color="#2D3748")
    ax.set_title(f"พฤติกรรมผู้โอน 25 คน (PCA รวม {var_beh.sum():.1f}% ของความแปรปรวน)", fontweight="bold")
    ax.set_xlabel(f"PCA 1 ({var_beh[0]:.1f}%)")
    ax.set_ylabel(f"PCA 2 ({var_beh[1]:.1f}%)")
    ax.legend(fontsize=8.5, frameon=True)
    ax.grid(alpha=0.25)

    ax = axes[1]
    X_bank_s = StandardScaler().fit_transform(full_bank[BANK_FEATURES].to_numpy(dtype=float))
    pca_bank = PCA(n_components=2, random_state=RANDOM_STATE)
    Z_bank = pca_bank.fit_transform(X_bank_s)
    var_bank = pca_bank.explained_variance_ratio_ * 100.0
    bank_colors = {
        "KBank": "#38A169",
        "Krungthai": "#3182CE",
        "MAKE": "#00A88F",
        "Other": "#718096",
        "SCB": "#805AD5",
    }
    for cls_name in BANK_CLASSES:
        mask = full_bank["Bank_Class"].to_numpy() == cls_name
        ax.scatter(
            Z_bank[mask, 0],
            Z_bank[mask, 1],
            s=72,
            color=bank_colors[cls_name],
            edgecolor="#1A202C",
            linewidth=0.6,
            label=f"{cls_name} ({int(mask.sum())})",
            alpha=0.88,
        )
    ax.set_title(f"ธนาคาร 5 กลุ่ม 117 สลิป (PCA รวม {var_bank.sum():.1f}% ของความแปรปรวน)", fontweight="bold")
    ax.set_xlabel(f"PCA 1 ({var_bank[0]:.1f}%)")
    ax.set_ylabel(f"PCA 2 ({var_bank[1]:.1f}%)")
    ax.legend(fontsize=8.5, frameon=True)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# ส่วนที่ 4: รันสร้างกราฟสำรวจข้อมูลทั้งหมด
# ==============================================================================
def main() -> None:
    """จุดเริ่มต้นขั้นตอนที่ 3: วาดผังงานระบบและกราฟสำรวจข้อมูลสำหรับ KNN"""
    configure_console_utf8()
    ensure_dirs()

    if not (CSV_DIR / "train_bin.csv").exists() or not (CSV_DIR / "full_bank.csv").exists():
        prepare_data.main()

    tr_bin = pd.read_csv(CSV_DIR / "train_bin.csv", encoding="utf-8-sig")
    tr_beh = pd.read_csv(CSV_DIR / "train_behavior.csv", encoding="utf-8-sig")
    full_beh = pd.read_csv(CSV_DIR / "full_behavior.csv", encoding="utf-8-sig")
    full_bank = pd.read_csv(CSV_DIR / "full_bank.csv", encoding="utf-8-sig")

    plot_system_flowchart(PLOT_DIR / "00_system_flowchart.png")
    plot_scaling_effect(tr_bin, tr_beh, PLOT_DIR / "02_eda_scaling_effect.png")
    plot_pca_neighbors(full_beh, full_bank, PLOT_DIR / "02_eda_pca_neighbors.png")

    print("=== ขั้นตอนที่ 3: สร้างผังงานและกราฟสำรวจข้อมูล ===")
    for name in (
        "00_system_flowchart.png",
        "02_eda_scaling_effect.png",
        "02_eda_pca_neighbors.png",
    ):
        print(f"- สร้างรูป {PLOT_DIR / name} สำเร็จ")


if __name__ == "__main__":
    main()
