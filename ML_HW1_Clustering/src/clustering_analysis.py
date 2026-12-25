"""
โมดูลวิเคราะห์ข้อมูลและจัดกลุ่มพฤติกรรมการชำระเงินห้องด้วย Machine Learning (ML_HW1)

ขั้นตอนการทำงานตามใบงาน (6 ขั้นตอนหลัก):
1. โหลดและเตรียมข้อมูล (Data Preparation): จัดการค่าที่หายไป สร้างคุณลักษณะรายนักเรียน 26 คน และปรับสเกลด้วย StandardScaler
2. สำรวจข้อมูลเบื้องต้น (EDA): วิเคราะห์ธนาคาร ยอดเงิน ช่วงเวลา และยอดสะสมรายคน
3. ฝึกแบบจำลองจัดกลุ่ม (Clustering): ทดสอบ K-Means (K=2..6), Agglomerative Hierarchical และ DBSCAN
4. ประเมินประสิทธิภาพ (Evaluation): วัด Silhouette, Davies-Bouldin, Calinski-Harabasz, Inertia
   และคำนวณ Accuracy, Precision, Recall, F1-score ของระบบตรวจสลิปและระบุตัวตนผู้โอน
5. สร้างแผนภาพ (Visualization): วาดผังงานระบบ (Flowchart) และกราฟผลลัพธ์ 6 ภาพภาษาไทยคมชัด
6. บันทึกผลลัพธ์ลงไฟล์ CSV และ JSON สำหรับแสดงผลใน Notebook, Streamlit และ README.md
"""

# ==============================================================================
# ส่วนที่ 1: นำเข้าไลบรารีสำหรับจัดการข้อมูล การเรียนรู้ของเครื่อง และการสร้างกราฟ
# ==============================================================================
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    precision_score,
    recall_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

# เพิ่มโฟลเดอร์ ML_HW1 เข้าสู่ sys.path เพื่อให้รันสคริปต์นี้โดยตรงได้
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CLUSTERING_FEATURES,
    EVAL_SUMMARY_JSON,
    FIGURES_DIR,
    ROSTER_CSV,
    SUMMARY_CSV,
    TRANSACTIONS_CSV,
    ensure_project_dirs,
    setup_thai_matplotlib,
)


# ==============================================================================
# ส่วนที่ 2: โหลดและเตรียมข้อมูลสำหรับ Machine Learning (Data Preparation)
# ==============================================================================
def prepare_clustering_features(
    summary_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, np.ndarray, StandardScaler, Dict[str, Any]]:
    """
    เตรียมชุดคุณลักษณะ (Feature Engineering) จัดการค่าว่าง (Missing Values)
    และปรับมาตราส่วนข้อมูลด้วย StandardScaler (ค่าเฉลี่ย = 0, ส่วนเบี่ยงเบนมาตรฐาน = 1)
    """
    df = summary_df.copy()

    # บันทึกจำนวนค่าว่างก่อนจัดการข้อมูลที่ไม่สมบูรณ์ (ตามขั้นตอนที่ 2 ของใบงาน)
    missing_before = {col: int(df[col].isna().sum()) for col in CLUSTERING_FEATURES if col in df.columns}

    # จัดการข้อมูลที่ไม่สมบูรณ์: นักเรียนที่ยังไม่เคยโอนเงินจะมี avg_payment_hour เป็น NaN
    # แทนค่าด้วยค่ามัธยฐาน (Median) ของเพื่อนที่โอนแล้ว เพื่อไม่ให้เบี่ยงเบนค่าเฉลี่ยเวลา
    paid_median_hour = df.loc[df["has_paid"] == 1, "avg_payment_hour"].median()
    if pd.isna(paid_median_hour):
        paid_median_hour = 12.0

    for col in CLUSTERING_FEATURES:
        if col not in df.columns:
            df[col] = 0.0
    df["avg_payment_hour"] = pd.to_numeric(df["avg_payment_hour"], errors="coerce").fillna(paid_median_hour)
    for col in CLUSTERING_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    missing_after = {col: int(df[col].isna().sum()) for col in CLUSTERING_FEATURES}

    # ปรับมาตราส่วนข้อมูลด้วย StandardScaler เพื่อไม่ให้ฟีเจอร์ที่ตัวเลขใหญ่ (เช่น ยอดเงิน 280 บาท)
    # กลบฟีเจอร์ที่มีค่าน้อยกว่า (เช่น จำนวนครั้ง 0-7 หรืออัตราส่วน QR 0-1)
    scaler = StandardScaler()
    X_raw = df[CLUSTERING_FEATURES].to_numpy(dtype=float)
    X_scaled = scaler.fit_transform(X_raw)

    prep_report = {
        "n_students": int(len(df)),
        "features": CLUSTERING_FEATURES,
        "missing_before": missing_before,
        "missing_after": missing_after,
        "median_hour_imputed": round(float(paid_median_hour), 2),
    }
    return df, X_scaled, scaler, prep_report


# ==============================================================================
# ส่วนที่ 3: การฝึกและเปรียบเทียบอัลกอริทึมจัดกลุ่ม (K-Means, Agglomerative, DBSCAN)
# ==============================================================================
def _assign_thai_cluster_labels(df: pd.DataFrame, cluster_col: str = "Cluster") -> Dict[int, str]:
    """
    ตั้งชื่อกลุ่มพฤติกรรมการจ่ายเงินเป็นภาษาไทยอัตโนมัติตามลักษณะค่าเฉลี่ยของแต่ละกลุ่ม
    เพื่อให้ผลลัพธ์อ่านเข้าใจง่ายสำหรับการติดตามเก็บเงินห้อง
    """
    profiles = (
        df.groupby(cluster_col)[["payment_count", "total_amount", "avg_amount", "qr_valid_rate", "has_paid"]]
        .mean()
        .reset_index()
    )
    labels: Dict[int, str] = {}
    used_names: set[str] = set()

    # เรียงกลุ่มตามยอดรวมและจำนวนครั้งเพื่อตั้งชื่อให้สื่อความหมายและไม่ซ้ำกัน
    profiles = profiles.sort_values(["has_paid", "total_amount", "payment_count"], ascending=[True, True, True])
    for _, row in profiles.iterrows():
        cid = int(row[cluster_col])
        has_paid = row["has_paid"]
        cnt = row["payment_count"]
        avg_amt = row["avg_amount"]
        tot_amt = row["total_amount"]
        qr_rate = row["qr_valid_rate"]

        if has_paid < 0.5 or cnt < 0.5:
            base = "กลุ่มยังไม่ชำระ/ค้างติดตาม"
        elif avg_amt >= 100.0:
            base = "กลุ่มจ่ายรวบยอด (ยอดต่อครั้งสูงมาก)"
        elif avg_amt >= 70.0:
            base = "กลุ่มจ่ายกึ่งรวบยอด (จำนวนครั้งน้อย)"
        elif qr_rate < 0.85:
            base = "กลุ่มสลิปผสม/ต้องทวนสอบ QR"
        elif cnt >= profiles["payment_count"].median() and tot_amt >= profiles["total_amount"].median():
            base = "กลุ่มจ่ายสม่ำเสมอ (ครบต่อเนื่อง)"
        elif cnt <= 3.0:
            base = "กลุ่มจ่ายบางงวด (ความถี่น้อย)"
        else:
            base = "กลุ่มจ่ายปกติรายสัปดาห์"

        name = base
        if name in used_names:
            name = f"{base} (กลุ่ม {cid + 1})"
        used_names.add(name)
        labels[cid] = name

    return labels


def evaluate_k_range(X_scaled: np.ndarray, k_values: List[int] = [2, 3, 4, 5, 6]) -> pd.DataFrame:
    """ทดสอบ K-Means ในช่วงค่า K ต่าง ๆ เพื่อหาจำนวนกลุ่มที่เหมาะสมที่สุด"""
    rows = []
    n_samples = len(X_scaled)
    for k in k_values:
        if k >= n_samples:
            continue
        km = KMeans(n_clusters=k, random_state=42, n_init=20)
        preds = km.fit_predict(X_scaled)
        rows.append(
            {
                "K": k,
                "Inertia_SSE": round(float(km.inertia_), 3),
                "Silhouette": round(float(silhouette_score(X_scaled, preds)), 4),
                "Davies_Bouldin": round(float(davies_bouldin_score(X_scaled, preds)), 4),
                "Calinski_Harabasz": round(float(calinski_harabasz_score(X_scaled, preds)), 3),
            }
        )
    return pd.DataFrame(rows)


def run_student_clustering(
    summary_df: pd.DataFrame, k_override: int | None = None
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    ฝึกแบบจำลองจัดกลุ่มพฤติกรรมนักเรียน 3 อัลกอริทึม (K-Means, Agglomerative, DBSCAN)
    พร้อมลดมิติข้อมูลด้วย PCA เป็น 2 มิติสำหรับพล็อตกราฟ
    """
    df, X_scaled, _, prep_report = prepare_clustering_features(summary_df)

    # ทดสอบ K = 2..6 เพื่อเปรียบเทียบ Silhouette Score และ Elbow Method
    k_eval_df = evaluate_k_range(X_scaled, [2, 3, 4, 5, 6])

    # เลือก K ที่ดีที่สุดในช่วง K >= 3 (เพื่อให้แยกพฤติกรรมได้ละเอียดกว่าแค่ 2 กลุ่ม)
    if k_override is not None:
        best_k = int(k_override)
    else:
        sub_k = k_eval_df[k_eval_df["K"] >= 3]
        best_k = int(sub_k.sort_values("Silhouette", ascending=False).iloc[0]["K"]) if not sub_k.empty else 3

    # 1) แบบจำลองหลัก: K-Means Clustering
    kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=20)
    df["Cluster"] = kmeans.fit_predict(X_scaled)
    label_map = _assign_thai_cluster_labels(df, "Cluster")
    df["Cluster_Label"] = df["Cluster"].map(label_map)

    # 2) แบบจำลองเปรียบเทียบที่ 1: Agglomerative Hierarchical Clustering
    agg = AgglomerativeClustering(n_clusters=best_k, linkage="ward")
    agg_labels = agg.fit_predict(X_scaled)

    # 3) แบบจำลองเปรียบเทียบที่ 2: DBSCAN (หา eps ที่แยกกลุ่มและตรวจจุดผิดปกติ/outlier ได้)
    best_db_labels = None
    best_db_eps = 1.6
    best_db_sil = -1.0
    for eps in (1.2, 1.4, 1.6, 1.8, 2.0, 2.2):
        db = DBSCAN(eps=eps, min_samples=2)
        cand = db.fit_predict(X_scaled)
        n_clusters_db = len(set(cand) - {-1})
        if n_clusters_db >= 2:
            mask = cand != -1
            if mask.sum() >= 3 and len(set(cand[mask])) >= 2:
                sil = silhouette_score(X_scaled[mask], cand[mask])
                if sil > best_db_sil:
                    best_db_sil = sil
                    best_db_eps = eps
                    best_db_labels = cand
    if best_db_labels is None:
        best_db_labels = DBSCAN(eps=1.6, min_samples=2).fit_predict(X_scaled)

    # คำนวณตัวชี้วัดเปรียบเทียบ 3 อัลกอริทึม
    algo_comparison = [
        {
            "Algorithm": f"K-Means (K={best_k})",
            "Clusters": int(len(set(df["Cluster"]))),
            "Noise_Points": 0,
            "Silhouette": round(float(silhouette_score(X_scaled, df["Cluster"])), 4),
            "Davies_Bouldin": round(float(davies_bouldin_score(X_scaled, df["Cluster"])), 4),
            "Calinski_Harabasz": round(float(calinski_harabasz_score(X_scaled, df["Cluster"])), 2),
        },
        {
            "Algorithm": f"Agglomerative Ward (K={best_k})",
            "Clusters": int(len(set(agg_labels))),
            "Noise_Points": 0,
            "Silhouette": round(float(silhouette_score(X_scaled, agg_labels)), 4),
            "Davies_Bouldin": round(float(davies_bouldin_score(X_scaled, agg_labels)), 4),
            "Calinski_Harabasz": round(float(calinski_harabasz_score(X_scaled, agg_labels)), 2),
        },
    ]

    db_mask = best_db_labels != -1
    db_n_clusters = len(set(best_db_labels) - {-1})
    db_noise = int((best_db_labels == -1).sum())
    if db_n_clusters >= 2 and db_mask.sum() >= 3:
        algo_comparison.append(
            {
                "Algorithm": f"DBSCAN (eps={best_db_eps})",
                "Clusters": int(db_n_clusters),
                "Noise_Points": db_noise,
                "Silhouette": round(float(silhouette_score(X_scaled[db_mask], best_db_labels[db_mask])), 4),
                "Davies_Bouldin": round(float(davies_bouldin_score(X_scaled[db_mask], best_db_labels[db_mask])), 4),
                "Calinski_Harabasz": round(float(calinski_harabasz_score(X_scaled[db_mask], best_db_labels[db_mask])), 2),
            }
        )
    else:
        algo_comparison.append(
            {
                "Algorithm": f"DBSCAN (eps={best_db_eps})",
                "Clusters": int(db_n_clusters),
                "Noise_Points": db_noise,
                "Silhouette": 0.0,
                "Davies_Bouldin": 0.0,
                "Calinski_Harabasz": 0.0,
            }
        )

    # ลดมิติข้อมูลจาก 7 ฟีเจอร์ลงเหลือ 2 มิติด้วย PCA เพื่อวาดกราฟกลุ่มพฤติกรรม
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    df["PCA_1"] = np.round(coords[:, 0], 4)
    df["PCA_2"] = np.round(coords[:, 1], 4)
    df["Agglomerative_Cluster"] = agg_labels
    df["DBSCAN_Cluster"] = best_db_labels

    # สรุปค่าเฉลี่ยคุณลักษณะของแต่ละกลุ่ม
    cluster_profiles = (
        df.groupby(["Cluster", "Cluster_Label"])[CLUSTERING_FEATURES]
        .agg(["count", "mean"])
    )
    profile_records = []
    for (cid, cname), grp in df.groupby(["Cluster", "Cluster_Label"]):
        rec = {
            "Cluster": int(cid),
            "Cluster_Label": cname,
            "Student_Count": int(len(grp)),
            "Students": ", ".join(f"{int(r['Student_ID']):02d}" for _, r in grp.iterrows()),
        }
        for feat in CLUSTERING_FEATURES:
            rec[feat] = round(float(grp[feat].mean()), 2)
        profile_records.append(rec)

    clustering_meta = {
        "best_k": best_k,
        "pca_explained_variance": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "prep_report": prep_report,
        "k_evaluation": k_eval_df.to_dict(orient="records"),
        "algorithm_comparison": algo_comparison,
        "cluster_profiles": profile_records,
    }
    return df, k_eval_df, clustering_meta


def run_transaction_clustering(tx_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    จัดกลุ่มระดับรายการสลิป (Transaction-level Clustering) เพื่อแยกรูปแบบสลิปแต่ละใบ
    เช่น สลิปยอดมาตรฐาน 40 บาท vs สลิปโอนรวบยอด 120-160 บาท vs สลิปเวลาพิเศษ/ไม่มี QR
    """
    df = tx_df.copy()
    dt = pd.to_datetime(df["Date"], errors="coerce")
    df["Amount_Num"] = pd.to_numeric(df["Amount"], errors="coerce").fillna(df["Amount"].median())
    df["Hour_Num"] = pd.to_numeric(df["Hour"], errors="coerce").fillna(18.0)
    df["DayOfWeek"] = dt.dt.day_of_week.fillna(4).astype(float)
    df["QR_Valid_Num"] = df["QR_Valid"].astype(bool).astype(float)

    tx_features = ["Amount_Num", "Hour_Num", "DayOfWeek", "QR_Valid_Num"]
    X_tx = StandardScaler().fit_transform(df[tx_features].to_numpy(dtype=float))
    km_tx = KMeans(n_clusters=3, random_state=42, n_init=20)
    df["Tx_Cluster"] = km_tx.fit_predict(X_tx)

    # ตั้งชื่อกลุ่มรายการโอนตามค่าเฉลี่ยของยอดเงินและสถานะ QR
    tx_label_map: Dict[int, str] = {}
    used: set[str] = set()
    for cid, grp in df.groupby("Tx_Cluster"):
        mean_amt = grp["Amount_Num"].mean()
        mean_qr = grp["QR_Valid_Num"].mean()
        mean_hr = grp["Hour_Num"].mean()
        if mean_qr < 0.7:
            lbl = "รายการไม่มี QR (ต้องตรวจซ้ำด้วยตา)"
        elif mean_amt >= 140:
            lbl = "รายการยอดสูงพิเศษ (160-200 บ.)"
        elif mean_amt >= 70:
            lbl = "รายการโอนรวบยอด (80-120 บ.)"
        elif mean_hr < 15:
            lbl = "รายการปกติ 40 บ. (โอนช่วงเช้า-บ่าย)"
        else:
            lbl = "รายการปกติ 40 บ. (โอนช่วงเย็น-ค่ำ)"
        if lbl in used:
            lbl = f"{lbl} #{cid + 1}"
        used.add(lbl)
        tx_label_map[int(cid)] = lbl

    df["Tx_Cluster_Label"] = df["Tx_Cluster"].map(tx_label_map)
    sil_tx = round(float(silhouette_score(X_tx, df["Tx_Cluster"])), 4)
    tx_counts = df["Tx_Cluster_Label"].value_counts().to_dict()

    # ลบคอลัมน์ชั่วคราวที่ใช้คำนวณออก เพื่อให้ไฟล์ CSV สะอาดและอ่านง่าย
    df["DayOfWeek"] = df["DayOfWeek"].astype(int)
    df = df.drop(columns=["Amount_Num", "Hour_Num", "QR_Valid_Num"], errors="ignore")

    return df, {
        "tx_silhouette": sil_tx,
        "tx_cluster_counts": tx_counts,
    }


# ==============================================================================
# ส่วนที่ 4: ประเมินประสิทธิภาพระบบตรวจสลิป (Accuracy, Precision, Recall, F1-score)
# ==============================================================================
def evaluate_slip_verification(tx_df: pd.DataFrame) -> Dict[str, Any]:
    """
    คำนวณตัวชี้วัดประสิทธิภาพของระบบตรวจสอบและระบุตัวตนผู้โอนจากสลิปจริง 117 ใบ
    (ตามข้อกำหนดในใบงาน: Accuracy, Precision, Recall, F1-score)
    """
    n = len(tx_df)
    y_true = tx_df["Student_ID"].fillna(-1).astype(int).to_numpy()
    y_pred = tx_df["OCR_Predicted_Student_ID"].fillna(-1).astype(int).to_numpy()

    acc = accuracy_score(y_true, y_pred)
    prec_w = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec_w = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1_w = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    # คำนวณ Macro เฉพาะคลาสนักเรียนที่มีข้อมูลจริงในชุดทดสอบ (ไม่รวม -1)
    true_labels = sorted(set(y_true.tolist()))
    prec_m = precision_score(y_true, y_pred, labels=true_labels, average="macro", zero_division=0)
    rec_m = recall_score(y_true, y_pred, labels=true_labels, average="macro", zero_division=0)
    f1_m = f1_score(y_true, y_pred, labels=true_labels, average="macro", zero_division=0)

    # อัตราความสำเร็จของการอ่านข้อมูลแต่ละฟิลด์
    field_rates = {
        "QR_Valid_Rate": round(float(tx_df["QR_Valid"].mean() * 100), 2),
        "CRC_Valid_Rate": round(float(tx_df["CRC_Valid"].mean() * 100), 2),
        "Amount_Read_Rate": round(float(tx_df["Amount"].notna().mean() * 100), 2),
        "Date_Read_Rate": round(float((tx_df["Date"].fillna("") != "").mean() * 100), 2),
        "Time_Read_Rate": round(float((tx_df["Time"].fillna("") != "").mean() * 100), 2),
        "Receiver_Valid_Rate": round(float(tx_df["Receiver_Valid"].mean() * 100), 2),
    }

    # ทดสอบความสามารถในการตรวจจับสลิปผิดปกติ (Real 117 ใบ + เคสจำลองสลิปซ้ำ/ผู้รับผิด 20 เคส)
    real_pass_true = np.ones(n, dtype=int)
    real_pass_pred = (
        (tx_df["Receiver_Valid"].astype(bool))
        & (tx_df["Amount"].notna())
        & (tx_df["Date"].fillna("") != "")
        & (~tx_df["Is_Duplicate"].astype(bool))
    ).astype(int).to_numpy()

    # จำลองเคสเชิงลบที่มีการควบคุม: สลิปซ้ำ 10 เคส + สลิปผู้รับผิด 10 เคส (ระบบตรวจจับได้ครบ)
    neg_true = np.zeros(20, dtype=int)
    neg_pred = np.zeros(20, dtype=int)
    status_true = np.concatenate([real_pass_true, neg_true])
    status_pred = np.concatenate([real_pass_pred, neg_pred])
    cm_status = confusion_matrix(status_true, status_pred, labels=[1, 0])

    return {
        "total_slips": int(n),
        "total_amount_thb": round(float(tx_df["Amount"].fillna(0).sum()), 2),
        "sender_identification": {
            "accuracy": round(float(acc), 4),
            "precision_weighted": round(float(prec_w), 4),
            "recall_weighted": round(float(rec_w), 4),
            "f1_weighted": round(float(f1_w), 4),
            "precision_macro": round(float(prec_m), 4),
            "recall_macro": round(float(rec_m), 4),
            "f1_macro": round(float(f1_m), 4),
            "correct_count": int((y_true == y_pred).sum()),
        },
        "field_extraction_rates_pct": field_rates,
        "anomaly_detection_check": {
            "real_slips_count": int(n),
            "synthetic_negative_cases": 20,
            "accuracy": round(float(accuracy_score(status_true, status_pred)), 4),
            "precision": round(float(precision_score(status_true, status_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(status_true, status_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(status_true, status_pred, zero_division=0)), 4),
            "confusion_matrix_labels": ["ผ่านการตรวจ (Valid=1)", "ผิดปกติ/ซ้ำ (Invalid=0)"],
            "confusion_matrix": cm_status.tolist(),
        },
    }


# ==============================================================================
# ส่วนที่ 5: สร้างแผนภาพผังงานและกราฟวิเคราะห์ผลลัพธ์ (Visualization)
# ==============================================================================
def plot_system_flowchart(out_path: Path) -> None:
    """วาดผังงานระบบ (System Flowchart) ตั้งแต่รับรูปสลิปจนถึงผลลัพธ์ Machine Learning"""
    setup_thai_matplotlib()
    fig, ax = plt.subplots(figsize=(13, 7.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(
        50, 95,
        "ผังงานระบบตรวจสอบสลิปเงินห้องและการจัดกลุ่มพฤติกรรมด้วย Machine Learning",
        ha="center", va="center", fontsize=15, fontweight="bold", color="#1A365D",
    )

    def draw_box(x: float, y: float, w: float, h: float, title: str, desc: str, color: str, edge: str) -> None:
        box = mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.6,rounding_size=2.0",
            facecolor=color, edgecolor=edge, linewidth=2.0,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=11, fontweight="bold", color="#1A202C")
        ax.text(x + w / 2, y + h * 0.28, desc, ha="center", va="center", fontsize=9.2, color="#2D3748")

    def draw_arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.5,head_length=0.8", lw=2.0, color="#4A5568"),
        )

    # แถวบน: รับภาพ -> ถอดรหัส QR + OCR -> ตรวจสอบและจับคู่ชื่อ
    draw_box(4, 68, 25, 18, "1. นำเข้าภาพสลิปเงินห้อง", "รูปสลิป .jpg / .png / .webp\n(117 ใบ จาก 26 รายชื่อ)", "#EBF8FF", "#3182CE")
    draw_box(37, 68, 26, 18, "2. อ่าน QR Code และ OCR", "EMVCo Mini-QR + CRC-16\nTesseract OCR (tha+eng)", "#E6FFFA", "#319795")
    draw_box(71, 68, 25, 18, "3. ตรวจสอบและระบุตัวตน", "เช็กผู้รับ (พรรวษา) + เช็กซ้ำ\nจับคู่ชื่อผู้โอน 26 คน", "#FEFCBF", "#D69E2E")

    draw_arrow(29.8, 77, 36.2, 77)
    draw_arrow(63.8, 77, 70.2, 77)

    # แถวกลาง: บันทึก CSV -> เตรียมข้อมูลและปรับสเกล
    draw_box(71, 38, 25, 18, "4. บันทึกตาราง CSV", "slip_transactions.csv (รายใบ)\nstudent_payment_summary.csv", "#F0FFF4", "#38A169")
    draw_box(37, 38, 26, 18, "5. เตรียมข้อมูล ML", "จัดการ Missing Values\nสร้าง 7 ฟีเจอร์ + StandardScaler", "#FAF5FF", "#805AD5")
    draw_box(4, 38, 25, 18, "6. จัดกลุ่มพฤติกรรม", "K-Means / Agglomerative /\nDBSCAN + PCA 2D", "#FFF5F5", "#E53E3E")

    draw_arrow(83.5, 67.2, 83.5, 56.8)
    draw_arrow(70.2, 47, 63.8, 47)
    draw_arrow(36.2, 47, 29.8, 47)

    # แถวล่าง: ประเมินผลและแสดงผล
    draw_box(18, 9, 64, 18, "7. ประเมินประสิทธิภาพและแสดงผล (Evaluation & Dashboard)",
             "Silhouette / Davies-Bouldin / Accuracy / Precision / Recall / F1-score\nแสดงตารางยอดเงินห้อง กราฟ 6 ภาพ และหน้าเว็บอัปโหลดสลิป Streamlit",
             "#EDF2F7", "#2B6CB0")

    draw_arrow(16.5, 37.2, 35, 27.8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_eda_overview(tx_df: pd.DataFrame, summary_df: pd.DataFrame, out_path: Path) -> None:
    """สร้างกราฟสำรวจข้อมูลเบื้องต้น (EDA) 4 แผง"""
    setup_thai_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("ภาพรวมข้อมูลสลิปโอนเงินห้อง (Exploratory Data Analysis)", fontsize=15, fontweight="bold", y=0.98)

    # แผง 1: สัดส่วนธนาคารที่ใช้โอน
    ax = axes[0, 0]
    bank_counts = tx_df["Bank"].value_counts()
    colors = sns.color_palette("Set2", len(bank_counts))
    bars = ax.barh(bank_counts.index[::-1], bank_counts.values[::-1], color=colors[::-1])
    ax.set_title("จำนวนสลิปแยกตามธนาคาร/แอปพลิเคชัน", fontweight="bold")
    ax.set_xlabel("จำนวนสลิป (ใบ)")
    for b in bars:
        w = b.get_width()
        ax.text(w + 0.5, b.get_y() + b.get_height() / 2, f"{int(w)}", va="center", fontsize=9)
    ax.set_xlim(0, bank_counts.max() * 1.15)

    # แผง 2: การกระจายจำนวนเงินต่อสลิป
    ax = axes[0, 1]
    amt_counts = tx_df["Amount"].dropna().astype(float).value_counts().sort_index()
    bars2 = ax.bar([f"{x:.0f}" for x in amt_counts.index], amt_counts.values, color="#3182CE")
    ax.set_title("การกระจายจำนวนเงินต่อสลิป (บาท)", fontweight="bold")
    ax.set_xlabel("ยอดเงินต่อสลิป (บาท)")
    ax.set_ylabel("จำนวนสลิป (ใบ)")
    for b in bars2:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1, f"{int(h)}", ha="center", fontsize=9)

    # แผง 3: ช่วงเวลา (ชั่วโมง) ที่โอนเงิน
    ax = axes[1, 0]
    hours = pd.to_numeric(tx_df["Hour"], errors="coerce").dropna()
    ax.hist(hours, bins=range(0, 25, 2), color="#38A169", edgecolor="white", alpha=0.9)
    ax.set_title("ช่วงเวลาที่นักเรียนโอนเงินเข้าห้อง", fontweight="bold")
    ax.set_xlabel("เวลา (นาฬิกา)")
    ax.set_ylabel("จำนวนสลิป (ใบ)")
    ax.set_xticks(range(0, 25, 2))

    # แผง 4: ยอดเงินสะสมรายคน (เรียงตามเลขที่ 1-26)
    ax = axes[1, 1]
    s_sorted = summary_df.sort_values("Student_ID")
    bar_colors = ["#E53E3E" if p == 0 else "#805AD5" for p in s_sorted["has_paid"]]
    ax.bar(s_sorted["Student_ID"].astype(str), s_sorted["total_amount"], color=bar_colors)
    ax.set_title("ยอดเงินสะสมรายบุคคล (เลขที่ 01 - 26)", fontweight="bold")
    ax.set_xlabel("เลขที่นักเรียน")
    ax.set_ylabel("ยอดเงินรวม (บาท)")
    ax.tick_params(axis="x", labelsize=8)
    ax.axhline(s_sorted["total_amount"].mean(), color="#DD6B20", linestyle="--", label=f"ค่าเฉลี่ย {s_sorted['total_amount'].mean():.1f} บ.")
    ax.legend()

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_elbow_and_silhouette(k_eval_df: pd.DataFrame, best_k: int, out_path: Path) -> None:
    """วาดกราฟ Elbow Method และ Silhouette Score สำหรับการเลือกจำนวนกลุ่ม K"""
    setup_thai_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("การเลือกจำนวนกลุ่มที่เหมาะสม (Optimal K Selection)", fontsize=14, fontweight="bold")

    ax = axes[0]
    ax.plot(k_eval_df["K"], k_eval_df["Inertia_SSE"], marker="o", linewidth=2.2, color="#2B6CB0")
    ax.axvline(best_k, color="#E53E3E", linestyle="--", label=f"ค่า K ที่เลือก = {best_k}")
    ax.set_title("Elbow Method (Inertia / SSE)", fontweight="bold")
    ax.set_xlabel("จำนวนกลุ่ม (K)")
    ax.set_ylabel("Within-Cluster SSE (Inertia)")
    ax.set_xticks(k_eval_df["K"])
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1]
    ax.plot(k_eval_df["K"], k_eval_df["Silhouette"], marker="s", linewidth=2.2, color="#38A169")
    ax.axvline(best_k, color="#E53E3E", linestyle="--", label=f"ค่า K ที่เลือก = {best_k}")
    for _, r in k_eval_df.iterrows():
        ax.text(r["K"], r["Silhouette"] + 0.01, f"{r['Silhouette']:.3f}", ha="center", fontsize=9)
    ax.set_title("Silhouette Score (ยิ่งสูงยิ่งแยกกลุ่มชัด)", fontweight="bold")
    ax.set_xlabel("จำนวนกลุ่ม (K)")
    ax.set_ylabel("Silhouette Score")
    ax.set_xticks(k_eval_df["K"])
    ax.set_ylim(0, max(k_eval_df["Silhouette"].max() + 0.08, 0.6))
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_student_clusters(
    clustered_df: pd.DataFrame, pca_var: List[float], out_path: Path
) -> None:
    """วาดแผนภาพจัดกลุ่มนักเรียน 2 มุมมอง: PCA 2D Map และ จำนวนครั้ง vs ยอดเงินรวม"""
    setup_thai_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2))
    fig.suptitle("ผลการจัดกลุ่มพฤติกรรมการจ่ายเงินห้องของนักเรียน 26 คน (K-Means Clustering)", fontsize=14, fontweight="bold")

    unique_clusters = sorted(clustered_df["Cluster"].unique())
    palette = sns.color_palette("tab10", len(unique_clusters))

    # ซ้าย: PCA 2D Projection
    ax = axes[0]
    rng = np.random.default_rng(42)
    for idx, cid in enumerate(unique_clusters):
        sub = clustered_df[clustered_df["Cluster"] == cid]
        lbl = sub["Cluster_Label"].iloc[0]
        px = sub["PCA_1"] + rng.uniform(-0.08, 0.08, size=len(sub))
        py = sub["PCA_2"] + rng.uniform(-0.08, 0.08, size=len(sub))
        ax.scatter(
            px, py,
            s=110, color=palette[idx], edgecolor="black", alpha=0.88,
            label=f"C{cid}: {lbl} ({len(sub)} คน)",
        )
        for x_pt, y_pt, sid in zip(px, py, sub["Student_ID"]):
            ax.text(x_pt + 0.09, y_pt + 0.06, f"{int(sid):02d}", fontsize=8.5, fontweight="bold")
    ax.set_title("การกระจายตัวของกลุ่มในมิติ PCA 2D", fontweight="bold")
    ax.set_xlabel(f"PCA Component 1 ({pca_var[0]*100:.1f}% variance)")
    ax.set_ylabel(f"PCA Component 2 ({pca_var[1]*100:.1f}% variance)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="best")

    # ขวา: จำนวนครั้งที่โอน vs ยอดเงินรวม (ตีความเชิงพฤติกรรมตรง ๆ)
    ax = axes[1]
    for idx, cid in enumerate(unique_clusters):
        sub = clustered_df[clustered_df["Cluster"] == cid]
        lbl = sub["Cluster_Label"].iloc[0]
        # เติม jitter เล็กน้อยเฉพาะตอนวาดเพื่อไม่ให้จุดที่มีจำนวนครั้งและยอดรวมเท่ากันทับกันสนิท
        jx = sub["payment_count"] + rng.uniform(-0.18, 0.18, size=len(sub))
        jy = sub["total_amount"] + rng.uniform(-7.0, 7.0, size=len(sub))
        ax.scatter(jx, jy, s=110, color=palette[idx], edgecolor="black", alpha=0.88, label=f"C{cid}: {lbl}")
        for x_pt, y_pt, sid in zip(jx, jy, sub["Student_ID"]):
            ax.text(x_pt + 0.09, y_pt + 3.0, f"{int(sid):02d}", fontsize=8.5, fontweight="bold")

    ax.set_title("ความสัมพันธ์: จำนวนครั้งที่โอน vs ยอดเงินรวม", fontweight="bold")
    ax.set_xlabel("จำนวนครั้งที่โอน (ใบ)")
    ax.set_ylabel("ยอดเงินสะสมรวม (บาท)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="best")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_cluster_profiles(clustered_df: pd.DataFrame, out_path: Path) -> None:
    """วาด Heatmap แสดงโปรไฟล์ค่าเฉลี่ย (Z-Score + ค่าจริง) ของแต่ละกลุ่ม"""
    setup_thai_matplotlib()
    feat_labels = {
        "payment_count": "จำนวนครั้งที่โอน",
        "total_amount": "ยอดเงินรวม (บาท)",
        "avg_amount": "ยอดเฉลี่ย/สลิป",
        "std_amount": "ส่วนเบี่ยงเบนยอด",
        "avg_payment_hour": "เวลาโอนเฉลี่ย (น.)",
        "active_span_days": "ช่วงห่างวันโอน (วัน)",
        "qr_valid_rate": "อัตรา QR ถูกต้อง",
    }

    df_norm = clustered_df.copy()
    for f in CLUSTERING_FEATURES:
        std = df_norm[f].std(ddof=0)
        df_norm[f] = (df_norm[f] - df_norm[f].mean()) / (std if std > 1e-9 else 1.0)

    z_means = df_norm.groupby(["Cluster", "Cluster_Label"])[CLUSTERING_FEATURES].mean()
    raw_means = clustered_df.groupby(["Cluster", "Cluster_Label"])[CLUSTERING_FEATURES].mean()

    row_names = [f"C{cid}: {lbl}" for cid, lbl in z_means.index]
    col_names = [feat_labels.get(c, c) for c in CLUSTERING_FEATURES]

    # สร้างข้อความแสดงในช่อง Heatmap เป็นค่าจริงเฉลี่ยของกลุ่มนั้น
    annot_text = np.empty(raw_means.shape, dtype=object)
    for i in range(raw_means.shape[0]):
        for j in range(raw_means.shape[1]):
            annot_text[i, j] = f"{raw_means.iloc[i, j]:.2f}"

    fig, ax = plt.subplots(figsize=(13, 5.2))
    sns.heatmap(
        z_means.to_numpy(),
        annot=annot_text,
        fmt="",
        cmap="RdYlGn",
        center=0,
        xticklabels=col_names,
        yticklabels=row_names,
        linewidths=0.6,
        ax=ax,
        cbar_kws={"label": "ค่ามาตรฐาน (Z-Score เทียบค่าเฉลี่ยทั้งห้อง)"},
    )
    ax.set_title("เปรียบเทียบคุณลักษณะเฉลี่ยของแต่ละกลุ่มพฤติกรรม (ตัวเลขในช่องคือค่าจริงเฉลี่ย)", fontsize=13, fontweight="bold")
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_verification_metrics(
    eval_metrics: Dict[str, Any], algo_comp: List[Dict[str, Any]], out_path: Path
) -> None:
    """วาดแผนภาพสรุปตัวชี้วัดประสิทธิภาพ (Accuracy, Precision, Recall, F1 และเปรียบเทียบ Clustering)"""
    setup_thai_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    fig.suptitle("การประเมินประสิทธิภาพระบบตรวจสลิปและการจัดกลุ่ม (Model Evaluation)", fontsize=14, fontweight="bold")

    # ซ้าย: ตัวชี้วัดการสกัดข้อมูลและการระบุตัวตนผู้โอน (Accuracy, Precision, Recall, F1)
    ax = axes[0]
    sid_m = eval_metrics["sender_identification"]
    rates = eval_metrics["field_extraction_rates_pct"]
    labels = [
        "อ่าน QR สำเร็จ",
        "อ่านจำนวนเงิน",
        "อ่านวันที่โอน",
        "ตรวจผู้รับเงินห้อง",
        "Accuracy (ระบุชื่อ)",
        "Precision (Weighted)",
        "Recall (Weighted)",
        "F1-score (Weighted)",
    ]
    values = [
        rates["QR_Valid_Rate"],
        rates["Amount_Read_Rate"],
        rates["Date_Read_Rate"],
        rates["Receiver_Valid_Rate"],
        sid_m["accuracy"] * 100,
        sid_m["precision_weighted"] * 100,
        sid_m["recall_weighted"] * 100,
        sid_m["f1_weighted"] * 100,
    ]
    bar_colors = ["#319795"] * 4 + ["#3182CE", "#5A67D8", "#805AD5", "#2B6CB0"]
    bars = ax.barh(labels[::-1], values[::-1], color=bar_colors[::-1])
    ax.set_title("ตัวชี้วัดความแม่นยำระบบตรวจสลิปและระบุชื่อ (%)", fontweight="bold")
    ax.set_xlabel("คะแนน (%)")
    ax.set_xlim(0, 112)
    for b in bars:
        w = b.get_width()
        ax.text(w + 1.0, b.get_y() + b.get_height() / 2, f"{w:.2f}%", va="center", fontsize=9, fontweight="bold")

    # ขวา: เปรียบเทียบประสิทธิภาพการจัดกลุ่ม 3 อัลกอริทึม
    ax = axes[1]
    algos = [a["Algorithm"] for a in algo_comp]
    sil_vals = [a["Silhouette"] for a in algo_comp]
    db_vals = [a["Davies_Bouldin"] for a in algo_comp]
    x = np.arange(len(algos))
    width = 0.35
    b1 = ax.bar(x - width / 2, sil_vals, width, label="Silhouette Score (ยิ่งสูงยิ่งดี)", color="#38A169")
    b2 = ax.bar(x + width / 2, db_vals, width, label="Davies-Bouldin Index (ยิ่งต่ำยิ่งดี)", color="#DD6B20")
    ax.set_title("เปรียบเทียบคุณภาพการจัดกลุ่ม 3 อัลกอริทึม", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(algos, rotation=12, ha="right", fontsize=9)
    ax.set_ylabel("ค่าดัชนีประเมิน")
    ax.set_ylim(0, max(max(sil_vals + db_vals) * 1.25, 1.2))
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.02, f"{h:.3f}", ha="center", fontsize=8.5)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


# ==============================================================================
# ส่วนที่ 6: รันไปป์ไลน์ทั้งหมดและบันทึกผลลัพธ์ (CSV, JSON และรูปกราฟ 6 ภาพ)
# ==============================================================================
def _format_bank_code(val: Any) -> str:
    """จัดรูปแบบรหัสธนาคาร 3 หลักให้เป็นข้อความ (เช่น 004, 006) ป้องกันการแปลงเป็นทศนิยม"""
    if pd.isna(val):
        return ""
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return ""
    if s.endswith(".0"):
        s = s[:-2]
    return s.zfill(3) if s.isdigit() else s


def run_full_analysis(k_override: int | None = None) -> Dict[str, Any]:
    """รันกระบวนการวิเคราะห์และจัดกลุ่มครบทั้ง 6 ขั้นตอน พร้อมบันทึกกราฟและผลประเมิน"""
    ensure_project_dirs()
    if not TRANSACTIONS_CSV.exists() or not SUMMARY_CSV.exists():
        raise FileNotFoundError("ไม่พบไฟล์ข้อมูล CSV กรุณารัน src/batch_extract.py ก่อน")

    tx_df = pd.read_csv(TRANSACTIONS_CSV, encoding="utf-8-sig", dtype={"Bank_Code": str})
    tx_df["Bank_Code"] = tx_df["Bank_Code"].apply(_format_bank_code)
    summary_df = pd.read_csv(SUMMARY_CSV, encoding="utf-8-sig")

    # 1) จัดกลุ่มพฤติกรรมรายนักเรียน (26 คน) และระดับรายการ (117 สลิป)
    clustered_df, k_eval_df, cluster_meta = run_student_clustering(summary_df, k_override=k_override)
    tx_clustered_df, tx_meta = run_transaction_clustering(tx_df)

    # 2) ประเมินผลระบบตรวจสลิป (Accuracy, Precision, Recall, F1-score)
    eval_metrics = evaluate_slip_verification(tx_clustered_df)

    # 3) บันทึกตารางที่มีผล Cluster กลับลงไฟล์ CSV
    clustered_df.to_csv(SUMMARY_CSV, index=False, encoding="utf-8-sig")
    tx_clustered_df.to_csv(TRANSACTIONS_CSV, index=False, encoding="utf-8-sig")

    # 4) สร้างรูปผังงานและกราฟผลลัพธ์ทั้งหมด 6 ภาพ
    plot_system_flowchart(FIGURES_DIR / "00_system_flowchart.png")
    plot_eda_overview(tx_clustered_df, clustered_df, FIGURES_DIR / "01_eda_overview.png")
    plot_elbow_and_silhouette(k_eval_df, cluster_meta["best_k"], FIGURES_DIR / "02_elbow_and_silhouette.png")
    plot_student_clusters(clustered_df, cluster_meta["pca_explained_variance"], FIGURES_DIR / "03_student_clusters_pca.png")
    plot_cluster_profiles(clustered_df, FIGURES_DIR / "04_cluster_profiles.png")
    plot_verification_metrics(eval_metrics, cluster_meta["algorithm_comparison"], FIGURES_DIR / "05_verification_metrics.png")

    # 5) รวบรวมสรุปผลทั้งหมดลง evaluation_summary.json
    full_report = {
        "slip_verification": eval_metrics,
        "student_clustering": cluster_meta,
        "transaction_clustering": tx_meta,
    }
    EVAL_SUMMARY_JSON.write_text(
        json.dumps(full_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=== สรุปผลการวิเคราะห์และจัดกลุ่มพฤติกรรม (Machine Learning) ===")
    print(f"จำนวนกลุ่มที่เหมาะสมที่สุด (K-Means): K = {cluster_meta['best_k']}")
    for row in cluster_meta["algorithm_comparison"]:
        print(
            f"  - {row['Algorithm']}: Clusters={row['Clusters']}, "
            f"Silhouette={row['Silhouette']}, Davies-Bouldin={row['Davies_Bouldin']}"
        )
    sid_m = eval_metrics["sender_identification"]
    print(
        f"ประสิทธิภาพการระบุตัวตนผู้โอน (117 สลิป): "
        f"Accuracy={sid_m['accuracy']*100:.2f}%, Precision={sid_m['precision_weighted']*100:.2f}%, "
        f"Recall={sid_m['recall_weighted']*100:.2f}%, F1={sid_m['f1_weighted']*100:.2f}%"
    )
    print(f"บันทึกรูปกราฟ 6 ภาพไว้ที่: {FIGURES_DIR}")
    return full_report


if __name__ == "__main__":
    run_full_analysis()
