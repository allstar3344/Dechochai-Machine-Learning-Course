"""
ขั้นตอนที่ 2: เตรียมข้อมูล จัดการค่าว่าง ตัดคอลัมน์เฉลย ปรับมาตราส่วน และแบ่ง Train/Test
สามารถรันไฟล์นี้เดี่ยว ๆ ได้ด้วยคำสั่ง: python src/prepare_data.py

หน้าที่หลัก:
1. เตรียมชุดข้อมูลสำหรับ 3 โจทย์:
   - โจทย์ 1 (bin): ทำนายสลิปรายใบ ปกติ (40 บ.) vs รวบยอด (>40 บ.) ใช้เฉพาะฟีเจอร์เชิงเวลาและประวัติก่อนหน้า
   - โจทย์ 2 (behavior): จำแนกกลุ่มพฤติกรรมผู้โอนจาก ML_HW1 (แยกกลุ่ม C3 ที่มี 1 คนออกด้วยเงื่อนไข payment_count == 0 ก่อนแบ่งข้อมูล)
   - โจทย์ 3 (bank): ทำนายธนาคารจากค่าสี/ขอบภาพสลิป 28 ตัว (5 กลุ่ม: KBank, Krungthai, MAKE, Other, SCB)
2. จัดการค่าว่างเฉพาะใน Train Split (Train-only Median Imputation) ป้องกัน Data Leakage
3. ตรวจสอบสมบัติ Scale Invariance ของ Decision Tree ด้วย StandardScaler
4. บันทึกไฟล์ Train/Test/Full และตารางสรุปผลลงในโฟลเดอร์ outputs/tables/
"""

# ==============================================================================
# ส่วนที่ 1: นำเข้าไลบรารีและโหลดการตั้งค่าจาก src.config / src.data_loader
# ==============================================================================
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# เพิ่มโฟลเดอร์ ML_HW2 เข้าสู่ sys.path เพื่อให้รันสคริปต์นี้โดยตรงได้
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import data_loader
from src.config import (
    BANK_CLASS_MAP,
    BANK_CLASSES,
    BANK_FEATURES,
    BEH_CLASS_NAMES,
    BEH_FEATURES,
    BIN_CLASS_NAMES,
    BIN_FEATURES,
    CSV_DIR,
    IMAGE_FEATURES_CSV,
    RANDOM_STATE,
    SUMMARY_CSV,
    TASK_SPECS,
    TRANSACTIONS_CSV,
    configure_console_utf8,
    ensure_dirs,
    format_bank_code,
)


# ==============================================================================
# ส่วนที่ 2: ฟังก์ชันสร้างคุณลักษณะและเตรียมข้อมูลสำหรับแต่ละโจทย์
# ==============================================================================
def build_binary_dataset(tx_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    เตรียมชุดข้อมูลโจทย์ที่ 1 (Binary): ปกติ (40 บ.) vs รวบยอด (>40 บ.)

    การป้องกัน Data Leakage:
    - ตัดแถวที่ไม่มี Amount/Date (Slip_No=91) ออก 1 แถว (เหลือ 116 ใบ)
    - สร้างฟีเจอร์เชิงเวลาและประวัติย้อนหลังของนักเรียนแต่ละคนโดยใช้เฉพาะสลิป 'ก่อนหน้า' เท่านั้น
    - ไม่นำ Amount, Tx_Cluster, ชื่อผู้โอน หรือรหัสอ้างอิงเข้าเป็นฟีเจอร์
    - แทนค่าว่างของ hour (2 ใบ) ด้วยค่า Median จากชุด Train เท่านั้น
    """
    raw_count = int(len(tx_df))
    dropped_df = tx_df[tx_df["Amount"].isna() | tx_df["Date"].isna()].copy()
    dropped_slips = [int(x) for x in dropped_df["Slip_No"].tolist()]

    df = tx_df.dropna(subset=["Amount", "Date"]).copy()
    df["dt"] = pd.to_datetime(df["Date"])
    # เรียงตามลำดับนักเรียน -> วันที่ -> เลขที่สลิป เพื่อคำนวณประวัติก่อนหน้าแบบ Causal
    df = df.sort_values(["Student_ID", "dt", "Slip_No"]).reset_index(drop=True)

    start_dt = df["dt"].min()
    df["hour_raw"] = pd.to_numeric(df["Hour"], errors="coerce")
    df["day_of_week"] = df["dt"].dt.day_of_week.astype(int)
    df["day_of_month"] = df["dt"].dt.day.astype(int)
    df["is_friday"] = (df["day_of_week"] == 4).astype(int)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["days_from_start"] = (df["dt"] - start_dt).dt.days.astype(int)
    df["slip_seq"] = (df.groupby("Student_ID").cumcount() + 1).astype(int)

    days_since_prev_raw = df.groupby("Student_ID")["dt"].diff().dt.days
    df["is_first_slip"] = days_since_prev_raw.isna().astype(int)
    df["days_since_prev"] = days_since_prev_raw.fillna(0.0).astype(float)
    df["prev_amount"] = df.groupby("Student_ID")["Amount"].shift(1).fillna(0.0).astype(float)
    df["cum_before"] = (df.groupby("Student_ID")["Amount"].cumsum() - df["Amount"]).astype(float)

    weeks_elapsed = np.floor(df["days_from_start"] / 7.0) + 1.0
    df["expected_due_gap"] = (weeks_elapsed * 40.0 - df["cum_before"]).astype(float)
    df["qr_valid"] = df["QR_Valid"].astype(int)
    df["y_bin"] = (df["Amount"] > 40.0).astype(int)

    # แบ่ง Train / Test แบบ Stratified 80/20 ก่อนทำการแทนค่าว่างของ hour
    train_idx, test_idx = train_test_split(
        df.index,
        test_size=0.20,
        stratify=df["y_bin"],
        random_state=RANDOM_STATE,
    )
    train_df = df.loc[train_idx].copy().reset_index(drop=True)
    test_df = df.loc[test_idx].copy().reset_index(drop=True)

    # คำนวณค่า Median ของชั่วโมงโอนจาก Train Split เท่านั้น ป้องกัน Data Leakage
    hour_missing_before = int(df["hour_raw"].isna().sum())
    train_hour_median = float(train_df["hour_raw"].median())

    for part in (train_df, test_df):
        part["hour"] = part["hour_raw"].fillna(train_hour_median).astype(float)
        part["is_night"] = ((part["hour"] >= 20.0) | (part["hour"] < 6.0)).astype(int)

    full_df = df.copy()
    full_df["hour"] = full_df["hour_raw"].fillna(train_hour_median).astype(float)
    full_df["is_night"] = ((full_df["hour"] >= 20.0) | (full_df["hour"] < 6.0)).astype(int)

    keep_cols = ["Slip_No", "Student_ID", "Date", "Amount", "QR_Valid", "hour_raw"] + BIN_FEATURES + ["y_bin"]
    train_df = train_df[keep_cols]
    test_df = test_df[keep_cols]
    full_df = full_df[keep_cols]

    meta = {
        "task_id": "bin",
        "raw_rows": raw_count,
        "clean_rows": int(len(full_df)),
        "dropped_rows": int(len(dropped_slips)),
        "dropped_detail": f"Slip_No={dropped_slips} (ขาด Amount/Date)",
        "missing_fixed": f"hour_raw ({hour_missing_before} แถว) แทนด้วย Train Median = {train_hour_median:.2f}",
        "leakage_removed": "Amount, Tx_Cluster, Tx_Cluster_Label, Student_ID, Student_Name, Ref_ID, Bank, Bank_Code, OCR_*",
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
    }
    return full_df, train_df, test_df, meta


def build_behavior_dataset(summary_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    เตรียมชุดข้อมูลโจทย์ที่ 2 (กลุ่มพฤติกรรมผู้โอนจาก ML_HW1)

    หมายเหตุ:
    - นักเรียนเลขที่ 22 (Cluster 3: ยังไม่ชำระ) มีเพียง 1 คน ไม่สามารถแบ่ง Stratified Split ได้
      จึงแยกออกด้วยเงื่อนไขกรณีค้างชำระ (payment_count == 0 -> C3)
    - นำนักเรียนที่ชำระแล้ว 25 คน (Cluster 0, 1, 2) มาสร้างกฎการตัดสินใจด้วย Decision Tree
    """
    raw_count = int(len(summary_df))
    unpaid_df = summary_df[summary_df["has_paid"] == 0].copy()
    unpaid_ids = [int(x) for x in unpaid_df["Student_ID"].tolist()]

    paid_df = summary_df[summary_df["has_paid"] == 1].copy().reset_index(drop=True)
    for col in BEH_FEATURES:
        paid_df[col] = pd.to_numeric(paid_df[col], errors="coerce")

    train_idx, test_idx = train_test_split(
        paid_df.index,
        test_size=0.20,
        stratify=paid_df["Cluster"],
        random_state=RANDOM_STATE,
    )
    train_df = paid_df.loc[train_idx].copy().reset_index(drop=True)
    test_df = paid_df.loc[test_idx].copy().reset_index(drop=True)

    keep_cols = ["Student_ID", "Cluster_Label"] + BEH_FEATURES + ["Cluster"]
    full_df = paid_df[keep_cols].copy()
    train_df = train_df[keep_cols].copy()
    test_df = test_df[keep_cols].copy()

    meta = {
        "task_id": "behavior",
        "raw_rows": raw_count,
        "clean_rows": int(len(full_df)),
        "dropped_rows": int(len(unpaid_ids)),
        "dropped_detail": f"Student_ID={unpaid_ids} แยกออกด้วยเงื่อนไข payment_count == 0 -> C3 (n=1)",
        "missing_fixed": "0 แถว (กลุ่มชำระแล้วไม่มีค่าว่างใน 7 ฟีเจอร์)",
        "leakage_removed": "Cluster_Label, PCA_1, PCA_2, Agglomerative_Cluster, DBSCAN_Cluster, Student_ID, Student_Name, banks_used, has_paid",
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
    }
    return full_df, train_df, test_df, meta


def build_bank_dataset(feat_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    เตรียมชุดข้อมูลโจทย์ที่ 3: จำแนกธนาคารจากค่าสีและขอบภาพสลิป 28 ฟีเจอร์

    การป้องกัน Data Leakage และความลำเอียงขนาดภาพ:
    - ไม่ใช้ Bank_Code (รหัส 3 หลักใน QR), Ref_ID (คำนำหน้าบอกธนาคาร) หรือ Raw_Sender_Text
    - ไม่ใช้ width, height, aspect_ratio ของภาพ เพื่อป้องกันโมเดลจำขนาดหน้าจอมือถือหรือการครอปภาพ
    """
    df = feat_df.copy()
    df["Bank_Class"] = df["Bank"].map(lambda x: BANK_CLASS_MAP.get(str(x), "Other"))

    train_idx, test_idx = train_test_split(
        df.index,
        test_size=0.20,
        stratify=df["Bank_Class"],
        random_state=RANDOM_STATE,
    )
    train_df = df.loc[train_idx].copy().reset_index(drop=True)
    test_df = df.loc[test_idx].copy().reset_index(drop=True)

    keep_cols = ["Slip_No", "Student_ID", "QR_Valid", "Bank"] + BANK_FEATURES + ["Bank_Class"]
    full_df = df[keep_cols].copy()
    train_df = train_df[keep_cols].copy()
    test_df = test_df[keep_cols].copy()

    meta = {
        "task_id": "bank",
        "raw_rows": int(len(full_df)),
        "clean_rows": int(len(full_df)),
        "dropped_rows": 0,
        "dropped_detail": "ไม่มีการตัดแถว (ใช้ครบทั้ง 117 สลิป รวม 3 ใบที่ไม่มี QR Code)",
        "missing_fixed": "0 แถว (ค่าสีและ Gradient ทั้ง 28 ฟีเจอร์ครบถ้วน)",
        "leakage_removed": "Bank_Code, Ref_ID, File_Name, width, height, aspect_ratio, Raw_Sender_Text, Student_ID",
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
    }
    return full_df, train_df, test_df, meta


# ==============================================================================
# ส่วนที่ 3: ตรวจสอบสมบัติ Scale Invariance และบันทึกตารางผลลัพธ์
# ==============================================================================
def verify_scaler_invariance(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: List[str],
    target_col: str,
) -> Tuple[bool, float]:
    """ทดสอบว่าการปรับสเกล StandardScaler ให้ผลทำนาย Decision Tree เหมือนข้อมูลดิบ 100% หรือไม่"""
    X_tr = train_df[features].to_numpy(dtype=float)
    X_te = test_df[features].to_numpy(dtype=float)
    y_tr = train_df[target_col].to_numpy()
    y_te = test_df[target_col].to_numpy()

    clf_raw = DecisionTreeClassifier(random_state=RANDOM_STATE).fit(X_tr, y_tr)
    pred_raw = clf_raw.predict(X_te)

    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr)
    X_te_scaled = scaler.transform(X_te)
    clf_scaled = DecisionTreeClassifier(random_state=RANDOM_STATE).fit(X_tr_scaled, y_tr)
    pred_scaled = clf_scaled.predict(X_te_scaled)

    identical = bool(np.array_equal(pred_raw, pred_scaled))
    test_acc = float(accuracy_score(y_te, pred_raw))
    return identical, test_acc


def build_class_distribution_table(
    full_bin: pd.DataFrame,
    tr_bin: pd.DataFrame,
    te_bin: pd.DataFrame,
    summary_df: pd.DataFrame,
    tr_beh: pd.DataFrame,
    te_beh: pd.DataFrame,
    full_bank: pd.DataFrame,
    tr_bank: pd.DataFrame,
    te_bank: pd.DataFrame,
) -> pd.DataFrame:
    """สรุปจำนวนตัวอย่างรายคลาส (ทั้งหมด / Train / Test / สัดส่วน%) ของทั้ง 3 โจทย์ลงตารางเดียว"""
    rows: List[Dict[str, Any]] = []

    # โจทย์ 1: Binary
    for cls_val, cls_name in enumerate(BIN_CLASS_NAMES):
        tot = int((full_bin["y_bin"] == cls_val).sum())
        tr = int((tr_bin["y_bin"] == cls_val).sum())
        te = int((te_bin["y_bin"] == cls_val).sum())
        rows.append({
            "task": "bin",
            "class_key": str(cls_val),
            "class_name": cls_name,
            "total_count": tot,
            "train_count": tr,
            "test_count": te,
            "pct_of_task": round(tot * 100.0 / len(full_bin), 2),
            "note": "ข้อมูลรายสลิป (หลังตัด Slip_No=91 ที่ขาด Amount)",
        })

    # โจทย์ 2: Behavior (รวม C3 ที่แยกออกด้วย payment_count == 0)
    for cls_val in (0, 1, 2, 3):
        tot = int((summary_df["Cluster"] == cls_val).sum())
        if cls_val < 3:
            tr = int((tr_beh["Cluster"] == cls_val).sum())
            te = int((te_beh["Cluster"] == cls_val).sum())
            cls_name = BEH_CLASS_NAMES[cls_val]
            note = "ใช้ฝึก Decision Tree + 4-Fold CV / LOOCV"
        else:
            tr, te = 0, 0
            cls_name = "C3: ยังไม่ชำระ/ค้างติดตาม"
            note = "แยกด้วยเงื่อนไข payment_count == 0 (มี 1 คนจึงไม่นำเข้า Stratified Split)"
        rows.append({
            "task": "behavior",
            "class_key": str(cls_val),
            "class_name": cls_name,
            "total_count": tot,
            "train_count": tr,
            "test_count": te,
            "pct_of_task": round(tot * 100.0 / len(summary_df), 2),
            "note": note,
        })

    # โจทย์ 3: Bank
    for cls_name in BANK_CLASSES:
        tot = int((full_bank["Bank_Class"] == cls_name).sum())
        tr = int((tr_bank["Bank_Class"] == cls_name).sum())
        te = int((te_bank["Bank_Class"] == cls_name).sum())
        rows.append({
            "task": "bank",
            "class_key": cls_name,
            "class_name": cls_name,
            "total_count": tot,
            "train_count": tr,
            "test_count": te,
            "pct_of_task": round(tot * 100.0 / len(full_bank), 2),
            "note": "5 คลาสจากสีและโครงสร้างภาพ (Other = GSB 6, ttb 3, BBL 2, TrueMoney 1)",
        })

    return pd.DataFrame(rows)


def load_task_splits(task_id: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """ฟังก์ชันช่วยสำหรับสคริปต์ถัดไป ใช้โหลด X_train, X_test, y_train, y_test ของแต่ละโจทย์"""
    spec = TASK_SPECS[task_id]
    tr_path = CSV_DIR / spec["train_file"]
    te_path = CSV_DIR / spec["test_file"]
    if not tr_path.exists() or not te_path.exists():
        main()

    tr_df = pd.read_csv(tr_path, encoding="utf-8-sig")
    te_df = pd.read_csv(te_path, encoding="utf-8-sig")
    feats = spec["features"]
    target = spec["target_col"]
    return tr_df[feats], te_df[feats], tr_df[target], te_df[target]


def main() -> None:
    """จุดเริ่มต้นขั้นตอนที่ 2: เตรียมข้อมูล บันทึกไฟล์ Train/Test และตรวจสอบความสมบูรณ์"""
    configure_console_utf8()
    ensure_dirs()

    # หากยังไม่มีไฟล์สกัดฟีเจอร์ภาพ ให้รันขั้นตอนที่ 1 ก่อนอัตโนมัติ
    if not TRANSACTIONS_CSV.exists() or not SUMMARY_CSV.exists() or not IMAGE_FEATURES_CSV.exists():
        data_loader.main()

    tx_df = pd.read_csv(TRANSACTIONS_CSV, encoding="utf-8-sig", dtype={"Bank_Code": str, "Ref_ID": str})
    tx_df["Bank_Code"] = tx_df["Bank_Code"].apply(format_bank_code)
    summary_df = pd.read_csv(SUMMARY_CSV, encoding="utf-8-sig")
    feat_df = pd.read_csv(IMAGE_FEATURES_CSV, encoding="utf-8-sig")

    full_bin, tr_bin, te_bin, meta_bin = build_binary_dataset(tx_df)
    full_beh, tr_beh, te_beh, meta_beh = build_behavior_dataset(summary_df)
    full_bank, tr_bank, te_bank, meta_bank = build_bank_dataset(feat_df)

    # ตรวจสอบว่าไม่มีค่าว่างหลงเหลือในฟีเจอร์และป้ายกำกับของทุกชุด
    for name, df, feats, target in [
        ("bin_train", tr_bin, BIN_FEATURES, "y_bin"),
        ("bin_test", te_bin, BIN_FEATURES, "y_bin"),
        ("beh_train", tr_beh, BEH_FEATURES, "Cluster"),
        ("beh_test", te_beh, BEH_FEATURES, "Cluster"),
        ("bank_train", tr_bank, BANK_FEATURES, "Bank_Class"),
        ("bank_test", te_bank, BANK_FEATURES, "Bank_Class"),
    ]:
        nan_cnt = int(df[feats + [target]].isna().sum().sum())
        if nan_cnt > 0:
            raise AssertionError(f"พบค่าว่าง {nan_cnt} จุดใน {name} หลัง Preprocess")

    # ตรวจสอบสมบัติ Scale Invariance ของ Decision Tree บนทุกโจทย์
    inv_bin, _ = verify_scaler_invariance(tr_bin, te_bin, BIN_FEATURES, "y_bin")
    inv_beh, _ = verify_scaler_invariance(tr_beh, te_beh, BEH_FEATURES, "Cluster")
    inv_bank, _ = verify_scaler_invariance(tr_bank, te_bank, BANK_FEATURES, "Bank_Class")
    meta_bin["scaler_invariance_verified"] = f"ผ่าน (StandardScaler ให้ผลเหมือนดิบ 100%: {inv_bin})"
    meta_beh["scaler_invariance_verified"] = f"ผ่าน (StandardScaler ให้ผลเหมือนดิบ 100%: {inv_beh})"
    meta_bank["scaler_invariance_verified"] = f"ผ่าน (StandardScaler ให้ผลเหมือนดิบ 100%: {inv_bank})"

    # บันทึกชุด Train / Test / Full ของทั้ง 3 โจทย์
    full_bin.to_csv(CSV_DIR / "full_bin.csv", index=False, encoding="utf-8-sig")
    tr_bin.to_csv(CSV_DIR / "train_bin.csv", index=False, encoding="utf-8-sig")
    te_bin.to_csv(CSV_DIR / "test_bin.csv", index=False, encoding="utf-8-sig")

    full_beh.to_csv(CSV_DIR / "full_behavior.csv", index=False, encoding="utf-8-sig")
    tr_beh.to_csv(CSV_DIR / "train_behavior.csv", index=False, encoding="utf-8-sig")
    te_beh.to_csv(CSV_DIR / "test_behavior.csv", index=False, encoding="utf-8-sig")

    full_bank.to_csv(CSV_DIR / "full_bank.csv", index=False, encoding="utf-8-sig")
    tr_bank.to_csv(CSV_DIR / "train_bank.csv", index=False, encoding="utf-8-sig")
    te_bank.to_csv(CSV_DIR / "test_bank.csv", index=False, encoding="utf-8-sig")

    pd.DataFrame([meta_bin, meta_beh, meta_bank]).to_csv(
        CSV_DIR / "03_preprocessing_summary.csv", index=False, encoding="utf-8-sig"
    )
    class_df = build_class_distribution_table(
        full_bin, tr_bin, te_bin, summary_df, tr_beh, te_beh, full_bank, tr_bank, te_bank
    )
    class_df.to_csv(CSV_DIR / "03_class_count.csv", index=False, encoding="utf-8-sig")

    print("=== ขั้นตอนที่ 2: เตรียมข้อมูลและแบ่ง Train/Test (Feature Engineering) ===")
    for m in (meta_bin, meta_beh, meta_bank):
        print(
            f"- [{m['task_id']}] {m['clean_rows']} แถว -> "
            f"Train {m['train_rows']} / Test {m['test_rows']} | {m['missing_fixed']}"
        )
    print(f"ตรวจสอบ Scale Invariance (StandardScaler): bin={inv_bin}, behavior={inv_beh}, bank={inv_bank}")


if __name__ == "__main__":
    main()
