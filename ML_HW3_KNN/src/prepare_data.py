"""
ขั้นตอนที่ 2: เตรียมข้อมูล จัดการค่าว่าง ตัดคอลัมน์เฉลย แบ่ง Train/Test และตรวจผล StandardScaler
สามารถรันไฟล์นี้เดี่ยว ๆ ได้ด้วยคำสั่ง: python src/prepare_data.py

หน้าที่หลัก:
1. เตรียมชุดข้อมูล 80/20 (random_state=42) ให้ตรงกับ ML_HW2 เพื่อเทียบผล KNN กับ Decision Tree ได้ตรง ๆ:
   - โจทย์ 1 (bin) และโจทย์ 4 (amount_reg): 116 สลิป (ตัดสลิป 91 ที่ขาด Date/Amount), แทนค่า hour ที่หายด้วย Train Median
   - โจทย์ 2 (behavior): แยกเลขที่ 22 (payment_count == 0 -> C3) เหลือ 25 คนที่ชำระแล้ว
   - โจทย์ 3 (bank): ใช้ครบ 117 สลิป x 28 ตัวแปรสีและขอบภาพ (ไม่ใช้ width/height/aspect_ratio)
2. ทดสอบผลกระทบของ StandardScaler ต่อ KNN (ก่อน vs หลังปรับสเกล) เพื่อยืนยันว่า KNN ต้องปรับมาตราส่วนก่อนวัดระยะทาง
3. บันทึกไฟล์ Train/Test/Full และตารางสรุปลง outputs/tables/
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
from sklearn.metrics import accuracy_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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
    REG_SPEC,
    SUMMARY_CSV,
    TASK_SPECS,
    TRANSACTIONS_CSV,
    configure_console_utf8,
    ensure_dirs,
    format_bank_code,
)


# ==============================================================================
# ส่วนที่ 2: ฟังก์ชันเตรียมข้อมูลและสร้างฟีเจอร์สำหรับทั้ง 4 โจทย์
# ==============================================================================
def build_binary_dataset(tx_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    เตรียมชุดข้อมูลโจทย์ที่ 1 (ปกติ 40 บ. vs รวบยอด >40 บ.) และโจทย์ที่ 4 (พยากรณ์ Amount บาท)
    ใช้เฉพาะข้อมูลก่อนหน้าของนักเรียนแต่ละคน เพื่อไม่ให้ข้อมูลอนาคตหรือคอลัมน์เฉลยรั่วเข้าโมเดล
    """
    raw_count = int(len(tx_df))
    dropped_df = tx_df[tx_df["Amount"].isna() | tx_df["Date"].isna()].copy()
    dropped_slips = [int(x) for x in dropped_df["Slip_No"].tolist()]

    df = tx_df.dropna(subset=["Amount", "Date"]).copy()
    df["dt"] = pd.to_datetime(df["Date"])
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

    # แบ่ง Stratified 80/20 ก่อนแทนค่าว่างของ hour เพื่อกัน Data Leakage
    train_idx, test_idx = train_test_split(
        df.index,
        test_size=0.20,
        stratify=df["y_bin"],
        random_state=RANDOM_STATE,
    )
    train_df = df.loc[train_idx].copy().reset_index(drop=True)
    test_df = df.loc[test_idx].copy().reset_index(drop=True)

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
        "leakage_removed": "Amount (ใช้เป็น target ของโจทย์พยากรณ์เท่านั้น), Tx_Cluster*, Student_ID/Name, Ref_ID, Bank*, OCR_*",
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
    }
    return full_df, train_df, test_df, meta


def build_behavior_dataset(summary_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """เตรียมชุดข้อมูลโจทย์ที่ 2: กลุ่มพฤติกรรมผู้โอนจาก ML_HW1 (แยกเลขที่ 22 ออกก่อน)"""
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
    """เตรียมชุดข้อมูลโจทย์ที่ 3: จำแนกธนาคาร 5 กลุ่มจากค่าสีและขอบภาพสลิป 28 ตัวแปร"""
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
        "missing_fixed": "0 แถว (ค่าสีและขอบทั้ง 28 ตัวแปรครบถ้วน)",
        "leakage_removed": "Bank_Code, Ref_ID, File_Name, width, height, aspect_ratio, Raw_Sender_Text, Student_ID",
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
    }
    return full_df, train_df, test_df, meta


# ==============================================================================
# ส่วนที่ 3: ตรวจสอบผลกระทบของ StandardScaler ต่อ KNN และบันทึกตารางผลลัพธ์
# ==============================================================================
def verify_scaling_impact_clf(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: List[str],
    target_col: str,
    n_neighbors: int = 5,
) -> Tuple[float, float]:
    """เทียบ Test Accuracy ของ KNN (k=5) ระหว่างไม่ปรับสเกล vs ปรับด้วย StandardScaler"""
    X_tr, y_tr = train_df[features], train_df[target_col]
    X_te, y_te = test_df[features], test_df[target_col]

    knn_raw = KNeighborsClassifier(n_neighbors=n_neighbors).fit(X_tr, y_tr)
    acc_raw = float(accuracy_score(y_te, knn_raw.predict(X_te)))

    pipe_scaled = Pipeline(
        [("scaler", StandardScaler()), ("knn", KNeighborsClassifier(n_neighbors=n_neighbors))]
    ).fit(X_tr, y_tr)
    acc_scaled = float(accuracy_score(y_te, pipe_scaled.predict(X_te)))
    return acc_raw, acc_scaled


def verify_scaling_impact_reg(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: List[str],
    target_col: str,
    n_neighbors: int = 5,
) -> Tuple[float, float]:
    """เทียบ Test RMSE (บาท) ของ KNN Regressor (k=5) ระหว่างไม่ปรับสเกล vs ปรับด้วย StandardScaler"""
    X_tr, y_tr = train_df[features], train_df[target_col]
    X_te, y_te = test_df[features], test_df[target_col]

    knn_raw = KNeighborsRegressor(n_neighbors=n_neighbors).fit(X_tr, y_tr)
    rmse_raw = float(root_mean_squared_error(y_te, knn_raw.predict(X_te)))

    pipe_scaled = Pipeline(
        [("scaler", StandardScaler()), ("knn", KNeighborsRegressor(n_neighbors=n_neighbors))]
    ).fit(X_tr, y_tr)
    rmse_scaled = float(root_mean_squared_error(y_te, pipe_scaled.predict(X_te)))
    return rmse_raw, rmse_scaled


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
    """สรุปจำนวนตัวอย่างรายคลาส (ทั้งหมด / Train / Test / สัดส่วน%) ลงตารางเดียว"""
    rows: List[Dict[str, Any]] = []
    for cls_val, cls_name in enumerate(BIN_CLASS_NAMES):
        tot = int((full_bin["y_bin"] == cls_val).sum())
        tr = int((tr_bin["y_bin"] == cls_val).sum())
        te = int((te_bin["y_bin"] == cls_val).sum())
        rows.append(
            {
                "task": "bin",
                "class_key": str(cls_val),
                "class_name": cls_name,
                "total_count": tot,
                "train_count": tr,
                "test_count": te,
                "pct_of_task": round(tot * 100.0 / len(full_bin), 2),
                "note": "ข้อมูลรายสลิป (หลังตัด Slip_No=91 ที่ขาด Amount)",
            }
        )

    for cls_val in (0, 1, 2, 3):
        tot = int((summary_df["Cluster"] == cls_val).sum())
        if cls_val < 3:
            tr = int((tr_beh["Cluster"] == cls_val).sum())
            te = int((te_beh["Cluster"] == cls_val).sum())
            cls_name = BEH_CLASS_NAMES[cls_val]
            note = "ใช้ฝึก KNN + 4-Fold CV / LOOCV"
        else:
            tr, te = 0, 0
            cls_name = "C3: ยังไม่ชำระ/ค้างติดตาม"
            note = "แยกด้วยเงื่อนไข payment_count == 0 (มี 1 คนจึงไม่นำเข้า Stratified Split)"
        rows.append(
            {
                "task": "behavior",
                "class_key": str(cls_val),
                "class_name": cls_name,
                "total_count": tot,
                "train_count": tr,
                "test_count": te,
                "pct_of_task": round(tot * 100.0 / len(summary_df), 2),
                "note": note,
            }
        )

    for cls_name in BANK_CLASSES:
        tot = int((full_bank["Bank_Class"] == cls_name).sum())
        tr = int((tr_bank["Bank_Class"] == cls_name).sum())
        te = int((te_bank["Bank_Class"] == cls_name).sum())
        rows.append(
            {
                "task": "bank",
                "class_key": cls_name,
                "class_name": cls_name,
                "total_count": tot,
                "train_count": tr,
                "test_count": te,
                "pct_of_task": round(tot * 100.0 / len(full_bank), 2),
                "note": "5 กลุ่มจากสีและขอบภาพ (Other = GSB 6, ttb 3, BBL 2, TrueMoney 1)",
            }
        )
    return pd.DataFrame(rows)


def load_task_splits(task_id: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """โหลด X_train, X_test, y_train, y_test สำหรับโจทย์จำแนกทั้ง 3 โจทย์"""
    spec = TASK_SPECS[task_id]
    tr_path = CSV_DIR / spec["train_file"]
    te_path = CSV_DIR / spec["test_file"]
    if not tr_path.exists() or not te_path.exists():
        main()

    tr_df = pd.read_csv(tr_path, encoding="utf-8-sig")
    te_df = pd.read_csv(te_path, encoding="utf-8-sig")
    feats = spec["features"]
    target = spec["target_col"]
    return tr_df[feats].copy(), te_df[feats].copy(), tr_df[target].copy(), te_df[target].copy()


def load_regression_splits() -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """โหลด X_train, X_test, y_train, y_test สำหรับโจทย์พยากรณ์ยอดโอน (Amount บาท)"""
    tr_path = CSV_DIR / REG_SPEC["train_file"]
    te_path = CSV_DIR / REG_SPEC["test_file"]
    if not tr_path.exists() or not te_path.exists():
        main()

    tr_df = pd.read_csv(tr_path, encoding="utf-8-sig")
    te_df = pd.read_csv(te_path, encoding="utf-8-sig")
    feats = REG_SPEC["features"]
    target = REG_SPEC["target_col"]
    return tr_df[feats].copy(), te_df[feats].copy(), tr_df[target].copy(), te_df[target].copy()


def main() -> None:
    """จุดเริ่มต้นขั้นตอนที่ 2: เตรียมข้อมูล บันทึกไฟล์ Train/Test และตรวจผล StandardScaler"""
    configure_console_utf8()
    ensure_dirs()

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
    for name, df, feats, target in (
        ("bin_train", tr_bin, BIN_FEATURES, "y_bin"),
        ("bin_test", te_bin, BIN_FEATURES, "y_bin"),
        ("reg_train", tr_bin, BIN_FEATURES, "Amount"),
        ("reg_test", te_bin, BIN_FEATURES, "Amount"),
        ("beh_train", tr_beh, BEH_FEATURES, "Cluster"),
        ("beh_test", te_beh, BEH_FEATURES, "Cluster"),
        ("bank_train", tr_bank, BANK_FEATURES, "Bank_Class"),
        ("bank_test", te_bank, BANK_FEATURES, "Bank_Class"),
    ):
        nan_cnt = int(df[feats + [target]].isna().sum().sum())
        if nan_cnt > 0:
            raise AssertionError(f"พบค่าว่าง {nan_cnt} จุดใน {name} หลังเตรียมข้อมูล")

    # ทดสอบผลกระทบของ StandardScaler ต่อ KNN (k=5)
    raw_bin, scl_bin = verify_scaling_impact_clf(tr_bin, te_bin, BIN_FEATURES, "y_bin")
    raw_beh, scl_beh = verify_scaling_impact_clf(tr_beh, te_beh, BEH_FEATURES, "Cluster")
    raw_bank, scl_bank = verify_scaling_impact_clf(tr_bank, te_bank, BANK_FEATURES, "Bank_Class")
    raw_rmse, scl_rmse = verify_scaling_impact_reg(tr_bin, te_bin, BIN_FEATURES, "Amount")

    meta_bin["scaling_check"] = f"KNN(k=5) Acc: ไม่สเกล {raw_bin:.4f} -> StandardScaler {scl_bin:.4f}"
    meta_beh["scaling_check"] = f"KNN(k=5) Acc (Test 5): ไม่สเกล {raw_beh:.4f} -> StandardScaler {scl_beh:.4f}"
    meta_bank["scaling_check"] = f"KNN(k=5) Acc: ไม่สเกล {raw_bank:.4f} -> StandardScaler {scl_bank:.4f}"
    meta_reg = {
        "task_id": "amount_reg",
        "raw_rows": meta_bin["raw_rows"],
        "clean_rows": meta_bin["clean_rows"],
        "dropped_rows": meta_bin["dropped_rows"],
        "dropped_detail": meta_bin["dropped_detail"],
        "missing_fixed": meta_bin["missing_fixed"],
        "leakage_removed": "y_bin, Tx_Cluster*, Student_ID/Name, Ref_ID, Bank*, OCR_*",
        "train_rows": meta_bin["train_rows"],
        "test_rows": meta_bin["test_rows"],
        "scaling_check": f"KNN(k=5) RMSE: ไม่สเกล {raw_rmse:.2f} -> StandardScaler {scl_rmse:.2f} บาท",
    }

    full_bin.to_csv(CSV_DIR / "full_bin.csv", index=False, encoding="utf-8-sig")
    tr_bin.to_csv(CSV_DIR / "train_bin.csv", index=False, encoding="utf-8-sig")
    te_bin.to_csv(CSV_DIR / "test_bin.csv", index=False, encoding="utf-8-sig")

    full_beh.to_csv(CSV_DIR / "full_behavior.csv", index=False, encoding="utf-8-sig")
    tr_beh.to_csv(CSV_DIR / "train_behavior.csv", index=False, encoding="utf-8-sig")
    te_beh.to_csv(CSV_DIR / "test_behavior.csv", index=False, encoding="utf-8-sig")

    full_bank.to_csv(CSV_DIR / "full_bank.csv", index=False, encoding="utf-8-sig")
    tr_bank.to_csv(CSV_DIR / "train_bank.csv", index=False, encoding="utf-8-sig")
    te_bank.to_csv(CSV_DIR / "test_bank.csv", index=False, encoding="utf-8-sig")

    pd.DataFrame([meta_bin, meta_beh, meta_bank, meta_reg]).to_csv(
        CSV_DIR / "03_preprocessing_summary.csv", index=False, encoding="utf-8-sig"
    )
    class_df = build_class_distribution_table(
        full_bin, tr_bin, te_bin, summary_df, tr_beh, te_beh, full_bank, tr_bank, te_bank
    )
    class_df.to_csv(CSV_DIR / "03_class_count.csv", index=False, encoding="utf-8-sig")

    print("=== ขั้นตอนที่ 2: เตรียมข้อมูลและแบ่ง Train/Test ===")
    for m in (meta_bin, meta_beh, meta_bank, meta_reg):
        print(f"- [{m['task_id']}] {m['clean_rows']} แถว -> Train {m['train_rows']} / Test {m['test_rows']} | {m['scaling_check']}")


if __name__ == "__main__":
    main()
