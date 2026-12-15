# การจำแนกประเภทข้อมูลสลิปเงินห้องด้วย Decision Tree (`ML_HW2` — ใบงานที่ 3)

โครงงานนี้เป็นการต่อยอดจากงานที่ 1 ([`ML_HW1`](../ML_HW1) — Clustering) โดยนำข้อมูลสลิปโอนเงินห้องเรียนจริง **117 รายการ จากนักเรียน 26 คน** มาประยุกต์ใช้กับการเรียนรู้ของเครื่องแบบมีผู้สอน (**Supervised Machine Learning — Classification**) ด้วยอัลกอริทึม **Decision Tree (`DecisionTreeClassifier`)** เพื่อศึกษาความแตกต่างระหว่าง **การจำแนกแบบสองกลุ่ม (Binary Classification)** และ **การจำแนกแบบหลายกลุ่ม (Multi-class Classification)** ตามแนวทางของใบงานที่ 3 (เลือกอ้างอิงข้อ 3: พฤติกรรมการใช้ไฟฟ้าจาก [Household Electric Power Consumption (Kaggle / UCI)](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set) และ [Smart Meters in London (Kaggle)](https://www.kaggle.com/datasets/jeanmidev/smart-meters-in-london) พร้อมโครงสร้างโค้ดแบบแยกโมดูลตามตัวอย่าง [aproot-en/Machine-Learning/ML-03-Classification](https://github.com/aproot-en/Machine-Learning/tree/main/ML-03-Classification))

---

## 1. วัตถุประสงค์ของโครงงาน
1. เพื่อศึกษาและเข้าใจหลักการของ **การจำแนกประเภทข้อมูล (Classification)** รวมถึงความแตกต่างระหว่างการจำแนกแบบ **สองกลุ่ม (Binary)** และ **หลายกลุ่ม (Multi-class)**
2. เพื่อฝึกปฏิบัติการ **เตรียมชุดข้อมูล (Data Preparation)** จัดการข้อมูลที่ไม่สมบูรณ์ ป้องกัน Data Leakage และเขียนโปรแกรมภาษา Python สร้าง/ปรับจูนแบบจำลอง **Decision Tree** ด้วย `pandas`, `NumPy`, `scikit-learn` และ `Matplotlib`
3. เพื่อ **ประเมินและวิเคราะห์ประสิทธิภาพของแบบจำลอง** ด้วย `Accuracy`, `Precision`, `Recall`, `F1-score` และ `Confusion Matrix` พร้อมทดสอบความทนทานและอภิปรายข้อจำกัด

---

## 2. ความสำคัญของการจำแนก (Classification) และความเชื่อมโยงกับงานแรก (`ML_HW1`)

ในงานด้าน Machine Learning **การจำแนกประเภทข้อมูลที่มีป้ายกำกับ (Supervised Classification)** มีความสำคัญอย่างยิ่งในการคาดการณ์พฤติกรรมและตรวจจับความผิดปกติจากสัญญาณและอนุกรมเวลาจริง เช่น:
- **สัญญาณไฟฟ้าสมอง (EEG)** สำหรับจำแนกสภาวะอารมณ์ ความเครียด หรือสมาธิ
- **สัญญาณไฟฟ้าหัวใจ (ECG)** สำหรับคัดกรองจังหวะการเต้นหัวใจที่ผิดปกติ
- **สัญญาณเครื่องจักร** สำหรับทำนายความเสี่ยงการชำรุดก่อนเกิดความเสียหาย
- **ข้อมูลการใช้พลังงานไฟฟ้า (ข้อ 3)** สำหรับจำแนกระดับพฤติกรรมการใช้ไฟ (Low / Medium / High) จากช่วงเวลาและลักษณะโหลดไฟฟ้า

งานนี้เลือกประยุกต์แนวทางของ **ข้อ 3** ต่อยอดจาก `ML_HW1` (ที่จัดกลุ่มพฤติกรรมจนได้ "ป้ายกลุ่ม") มาฝึก **Decision Tree** ให้สามารถ **ทำนายและอธิบายเป็นกฎ If-Else** ได้ครบทั้ง **3 โจทย์ย่อย (Option C)**:

| เปรียบเทียบ | โจทย์ 1 (`bin`) — Binary Classification | โจทย์ 2 (`behavior`) — Multi-class A (Surrogate) | โจทย์ 3 (`bank`) — Multi-class B (Visual) |
| :--- | :--- | :--- | :--- |
| **จำนวนคลาส** | **2 กลุ่ม (Binary)** | **3 กลุ่มที่จ่ายแล้ว (+1 Pre-rule Gate)** | **5 กลุ่ม (Multi-class)** |
| **เป้าหมายที่ทำนาย** | `ปกติ (40 บ.)` vs `รวบยอด (>40 บ.)` | กลุ่มพฤติกรรมจาก `ML_HW1` (`C0, C1, C2` + กฎ `C3`) | ธนาคาร/แอปต้นทาง (`KBank, Krungthai, MAKE, SCB, Other`) |
| **ลักษณะข้อมูลนำเข้า** | เวลาและประวัติก่อนหน้าของนักเรียน 14 ฟีเจอร์ (116 ใบ) | สถิติการจ่ายเงินรายคน 7 ฟีเจอร์ (25 คน + เลขที่ 22) | โทนสี RGB/HSV และความหนาแน่นขอบภาพ 28 ฟีเจอร์ (117 ใบ) |
| **ประโยชน์ใช้งานจริง** | เตือนล่วงหน้าว่าสลิปงวดนี้มีแนวโน้มโอนรวบยอดหรือไม่ | แปลงผล K-Means เป็นกฎที่เหรัญญิกอ่านเข้าใจทันที | ช่วยระบุธนาคารสำรองเมื่อสลิปไม่มีหรืออ่าน QR Code ไม่ได้ |

---

## 3. Dataset and Experiment Setup

| หัวข้อ | รายละเอียดการทดลอง |
| :--- | :--- |
| **ชุดข้อมูลต้นทาง** | ตารางสกัดจาก `ML_HW1` ([`data/slip_transactions.csv`](data/slip_transactions.csv) 117 แถว, [`data/student_payment_summary.csv`](data/student_payment_summary.csv) 26 คน) และฟีเจอร์สีภาพ [`data/slip_image_features.csv`](data/slip_image_features.csv) (117 แถว x 28 ฟีเจอร์ตัวเลขล้วน — **ไม่มีรูปสลิปจริงบน GitHub**) |
| **ชุดข้อมูลอ้างอิง (ข้อ 3)** | [Household Electric Power Consumption (UCI / Kaggle)](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set) และ [Smart Meters in London (Kaggle)](https://www.kaggle.com/datasets/jeanmidev/smart-meters-in-london) |
| **การจัดการข้อมูลขาดหาย (Missing Values)** | • โจทย์ 1 (`bin`): ตัด `Slip_No=91` ที่ขาด `Amount`/`Date` ออก 1 แถว (เหลือ 116 ใบ) และแทนค่า `hour` ที่หาย 2 แถวด้วย **Train-only Median = 19.66** ป้องกัน Leakage<br/>• โจทย์ 2 (`behavior`): แยก `Student_ID=22` (`Cluster=3: ยังไม่ชำระ`, `n=1`) ด้วยกฎหน้าด่าน **`payment_count == 0 -> C3`** เหลือ 25 คนสำหรับ Stratified ML<br/>• โจทย์ 3 (`bank`): ไม่มีค่าว่างใน 28 ฟีเจอร์ภาพ (ใช้ครบ 117 ใบ) |
| **คุณลักษณะที่ใช้ (Features)** | • โจทย์ 1 (`bin`, **14 ฟีเจอร์เชิงเวลา/ประวัติก่อนหน้า**): `hour`, `day_of_week`, `day_of_month`, `is_friday`, `is_weekend`, `is_night`, `days_from_start`, `slip_seq`, `is_first_slip`, `days_since_prev`, `prev_amount`, `cum_before`, `expected_due_gap`, `qr_valid`<br/>• โจทย์ 2 (`behavior`, **7 ฟีเจอร์จาก `ML_HW1`**): `payment_count`, `total_amount`, `avg_amount`, `std_amount`, `avg_payment_hour`, `active_span_days`, `qr_valid_rate`<br/>• โจทย์ 3 (`bank`, **28 ฟีเจอร์สีและขอบภาพ**): `r_mean..b_std`, `s_mean..v_std`, `top/mid/bot RGB`, `pct_green/blue/purple/pink/white/dark`, `edge_density`, `g_minus_r`, `b_minus_r` |
| **คอลัมน์ที่ตัดออกเพื่อกัน Data Leakage & Size Bias** | • โจทย์ 1: ตัด `Amount`, `Tx_Cluster*`, `Student_ID/Name`, `Ref_ID`, `Bank*`, `OCR_*`<br/>• โจทย์ 2: ตัด `Cluster_Label`, `PCA_1/2`, `Agglomerative/DBSCAN_Cluster`, `Student_ID/Name`, `banks_used`, `has_paid`<br/>• โจทย์ 3: ตัด `Bank_Code`, `Ref_ID`, `File_Name`, `Raw_Sender_Text`, `Student_ID` รวมถึงตัด **`width`, `height`, `aspect_ratio`** เพื่อไม่ให้โมเดลจำขนาดหน้าจอมือถือหรือสัดส่วนการครอปภาพ |
| **การแบ่งข้อมูล (Train / Test Split)** | Stratified 80/20, `random_state=42`:<br/>• โจทย์ 1 (`bin`): **92 / 24** (`ปกติ 71/19`, `รวบยอด 21/5`)<br/>• โจทย์ 2 (`behavior`): **20 / 5** (และประเมินหลักด้วย **4-Fold Stratified OOF ครบ 25 คน** + **LOOCV**)<br/>• โจทย์ 3 (`bank`): **93 / 24** (`KBank 23/6`, `Krungthai 23/6`, `MAKE 15/4`, `Other 10/2`, `SCB 22/6`) |
| **การตรวจสอบ Scale Invariance** | ทดสอบปรับสเกลด้วย `StandardScaler` พบว่า Decision Tree ให้ผลทำนายตรงกับข้อมูลดิบ **100% (`True`)** ทั้ง 3 โจทย์ |
| **แบบจำลองและการปรับจูน** | `DecisionTreeClassifier(random_state=42)`: เปรียบเทียบ **Baseline** (ค่าเริ่มต้น) vs **Tuned (`GridSearchCV`, scoring = `f1_macro`)** จำนวน 280 / 90 / 224 ชุดพารามิเตอร์สำหรับโจทย์ 1 / 2 / 3 |
| **ตัวชี้วัดที่ใช้** | Accuracy, Precision / Recall / F1-score (Macro & Weighted), Confusion Matrix, **StratifiedGroupKFold (5-Fold)**, **Chronological 80/20**, **LOOCV**, และ **No-QR Holdout Test** |

---

## 4. ผังงานการทำงานของระบบ (System Flowchart)

```mermaid
flowchart TD
    A["1. นำเข้าข้อมูล ML_HW1 (117 สลิป / 26 คน)<br/>+ สกัดฟีเจอร์สี/ขอบภาพ 28 ค่า"] --> B["2. เตรียมข้อมูล (Preprocess)<br/>ตัด Leakage/ขนาดภาพ • Train-only Median • แบ่ง 80/20"]
    B --> C1["3A. โจทย์ Binary<br/>ปกติ 40 บ. vs รวบยอด >40 บ."]
    B --> C2["3B. โจทย์ Multi-class A<br/>กลุ่มพฤติกรรม C0..C2 (+Pre-rule C3)"]
    B --> C3["3C. โจทย์ Multi-class B<br/>ธนาคาร 5 คลาสจากโทนสีภาพ"]
    C1 & C2 & C3 --> D["4. ฝึก Decision Tree พื้นฐาน (Baseline)"]
    D --> E["5. ปรับจูนด้วย GridSearchCV + Depth Curve"]
    E --> F["6. ประเมินผล & ทดสอบความทนทาน<br/>(Accuracy, F1, CM, GroupKFold, Chrono, LOOCV, No-QR)"]
    F --> G["7. บันทึกโมเดล (.pkl), CSV, กราฟ 16 ภาพ, กฎ If-Else และ Notebook"]
```

![ผังงานระบบ ML_HW2](result_plot/00_system_flowchart.png)

---

## 5. โครงสร้างโปรเจกต์ (Project Structure)

```text
ML_HW2/
├── run_proj.py                              # รันไปป์ไลน์ทั้งหมดตั้งแต่ Step 1–6 ตามลำดับ
├── config.py                                # พาธกลาง ฟอนต์ไทย Matplotlib รายชื่อฟีเจอร์ และสเปก 3 โจทย์
├── load_data.py                             # Step 1: โหลด CSV + สกัดฟีเจอร์ภาพ 28 ค่า -> data/slip_image_features.csv
├── preprocess.py                            # Step 2: จัดการค่าว่าง ตัด Leakage ตรวจ Scale Invariance และแบ่ง 80/20
├── plot_data.py                             # Step 3: สร้างผังงานและกราฟ EDA (00_*, 02_*.png)
├── decision_tree.py                         # Step 4: ฝึก Baseline Decision Tree -> result_csv/04_*, model/dt_base_*.pkl
├── fine_tune.py                             # Step 5: ปรับจูน GridSearchCV -> result_csv/05_*, model/dt_best_*.pkl
├── dt_test.py                               # Step 6: ประเมินผล + Robustness Checks + ถอดกฎ -> result_csv/06_*
├── requirements.txt                         # แพ็กเกจ Python ที่ต้องใช้
├── notebooks/
│   └── slip_classification_analysis.ipynb   # สมุดบันทึก Jupyter Notebook รันผลครบทุกเซลล์ (15 เซลล์, 0 Error)
├── data/                                    # slip_transactions.csv, student_payment_summary.csv, student_roster.csv, slip_image_features.csv
├── result_csv/                              # ตารางสรุป ผลแบ่งชุด ผล GridSearch กฎต้นไม้ และสรุป 06_summary.json (30 ไฟล์)
├── result_plot/                             # กราฟและผังงานภาษาไทยทั้งหมด (16 ภาพ)
└── model/                                   # โมเดลที่บันทึกไว้ 7 ไฟล์ (dt_base_*.pkl, dt_best_*.pkl, dt_best_behavior_full.pkl)
```

ทุกสคริปต์สามารถรันแยกเดี่ยวได้ทันที หากไฟล์จากขั้นตอนก่อนหน้ายังไม่มี ระบบจะเรียกขั้นตอนก่อนหน้านั้นให้อัตโนมัติ

---

## 6. การสำรวจข้อมูลเบื้องต้น (Exploratory Data Analysis)

<table>
  <tr>
    <td align="center" width="50%"><img src="result_plot/02_eda_binary_payment.png" alt="EDA Binary Payment"></td>
    <td align="center" width="50%"><img src="result_plot/02_eda_multiclass_bank.png" alt="EDA Bank and Correlation"></td>
  </tr>
  <tr>
    <td align="center"><b>EDA โจทย์ที่ 1 (Binary):</b> สลิปปกติ 40 บาท 90 ใบ (77.6%) เทียบกับรวบยอด 26 ใบ (22.4%) โดยตัวแปร <code>expected_due_gap &gt; 60</code> แยกสลิปรวบยอดได้เด่นชัด</td>
    <td align="center"><b>EDA โจทย์ที่ 3 (ธนาคาร) &amp; สหสัมพันธ์:</b> Heatmap แสดงโทนสีเฉพาะตัวของแต่ละธนาคาร (เช่น <code>pct_purple</code> สูงใน SCB, <code>bot_r</code> สูงใน Krungthai)</td>
  </tr>
</table>

<p align="center">
  <img src="result_plot/02_eda_behavior_clusters.png" alt="EDA Behavior Clusters" width="82%"><br/>
  <b>EDA โจทย์ที่ 2 (Multi-class A):</b> กลุ่มพฤติกรรมจาก <code>ML_HW1</code> ทั้ง 26 คน (<code>C0=14</code>, <code>C1=4</code>, <code>C2=7</code>, และ <code>C3=1</code> ที่แยกด้วย Pre-rule Gate) พบเส้นแบ่งชัดที่ <code>payment_count = 4.5</code> และ <code>active_span_days = 27.5</code>
</p>

---

## 7. ผลการทดลองและการประเมินประสิทธิภาพ (Classification Performance)

### 7.1 ตารางเปรียบเทียบ Baseline vs Tuned Model ครบทั้ง 3 โจทย์

| โจทย์ย่อย (Task) | รูปแบบการประเมิน (Eval Scope) | รุ่นโมเดล | Depth | Leaves | Train Acc | Test / CV Acc | Precision (Macro) | Recall (Macro) | F1-score (Macro) | F1 (Weighted) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Binary (`bin`)** | Holdout Test (24 ใบ) | Baseline | 8 | 16 | 1.0000 | 0.8750 | 0.8056 | 0.8474 | 0.8231 | 0.8790 |
| **1. Binary (`bin`)** | Holdout Test (24 ใบ) | **Tuned** | **2** | **3** | 0.9239 | **0.8750** | **0.8250** | 0.7737 | 0.7949 | 0.8697 |
| **2. Multi-A (`behavior`)** | 4-Fold OOF (25 คนที่จ่ายแล้ว)* | Baseline | 3 | 4 | 1.0000 | 0.8800 | 0.8111 | 0.8214 | 0.8120 | 0.8821 |
| **2. Multi-A (`behavior`)** | 4-Fold OOF (25 คนที่จ่ายแล้ว)* | **Tuned** | **2** | **3** | 0.9600 | **0.8800** | **0.8111** | **0.8214** | **0.8120** | **0.8821** |
| **3. Multi-B (`bank`)** | Holdout Test (24 ใบ) | Baseline | 4 | 8 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **3. Multi-B (`bank`)** | Holdout Test (24 ใบ) | **Tuned** | **4** | **8** | 1.0000 | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** |

> \* **หมายเหตุโจทย์ที่ 2 (`behavior`):** บนชุด Train Split 20 คน กลุ่ม `C1` มีเพียง 3 ตัวอย่าง ทำให้ Inner 3-Fold CV ใน `GridSearchCV` ได้ค่า `best_cv_f1_macro = 0.5249` (พลาดเพียง 1 คนใน Fold ย่อยคะแนนจะลดฮวบ) จึงใช้ **4-Fold Stratified OOF (`N=25`)** และ **LOOCV** เป็นเกณฑ์ประเมินหลัก ส่วน Holdout Test 5 คน ทั้ง Baseline และ Tuned ได้ `1.0000` (5/5) และมีกฎ Pre-rule `payment_count == 0 -> C3` สำหรับนักเรียนเลขที่ 22

### 7.2 ประสิทธิภาพรายคลาสของแบบจำลองหลังปรับจูน (Tuned Per-Class Metrics)

| โจทย์ย่อย | คลาส (Class) | Precision | Recall | F1-score | Support |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **1. Binary (`Holdout 24`)** | `ปกติ (40 บ.)` | 0.9000 | 0.9474 | 0.9231 | 19 |
| **1. Binary (`Holdout 24`)** | `รวบยอด (>40 บ.)` | 0.7500 | 0.6000 | 0.6667 | 5 |
| **2. Multi-A (`4-Fold OOF N=25`)** | `C0: จ่ายสม่ำเสมอ` | 1.0000 | 1.0000 | 1.0000 | 14 |
| **2. Multi-A (`4-Fold OOF N=25`)** | `C1: กึ่งรวบยอด` | 0.6000 | 0.7500 | 0.6667 | 4 |
| **2. Multi-A (`4-Fold OOF N=25`)** | `C2: รวบยอด` | 0.8333 | 0.7143 | 0.7692 | 7 |
| **3. Multi-B (`Holdout 24`)** | `KBank / Krungthai / MAKE / Other / SCB` | 1.0000 *(ทุกคลาส)* | 1.0000 *(ทุกคลาส)* | 1.0000 *(ทุกคลาส)* | `6 / 6 / 4 / 2 / 6` |

### 7.3 การทดสอบความทนทานเพิ่มเติม (Robustness & Generalization Checks)

| โจทย์ย่อย | วิธีทดสอบความทนทาน | จำนวน (N) | Baseline Acc / F1(M) | Tuned Acc / F1(M) | ข้อค้นพบสำคัญ |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1. Binary** | **StratifiedGroupKFold (5-Fold แยกตามคน)** | 116 | 0.8689 / 0.7912 | **0.8890 / 0.8114** | Tuned ลด Overfitting ได้จริง (+2.0% บนผู้โอนที่ไม่เคยเห็น) |
| **1. Binary** | **Chronological 80/20 Split** (92 แรก -> 24 ล่าสุด) | 24 | 0.9167 / 0.9161 | **0.9167 / 0.9161** | ใช้ทำนายสลิปงวดท้ายเทอม (ที่มีรวบยอดจริง 12 ใบ) ได้ 91.67% |
| **2. Multi-A** | **Leave-One-Out CV (LOOCV)** | 25 | 0.7600 / 0.6071 | **0.8000 / 0.6866** | Tuned (Depth 2) ทายถูก **20/25 คน** (Baseline 19/25 คน) |
| **3. Multi-B** | **StratifiedGroupKFold (5-Fold แยกตามคน)** | 117 | 0.7868 / 0.6713 | **0.8111 / 0.7038** | จำกัด `max_depth=4` กันจำธีมมือถือรายคน ได้ +2.4% |
| **3. Multi-B** | **5-Fold Stratified OOF (ประเมินครบ 117 ใบ)** | 117 | — | **0.8889 / 0.8319** | ทายถูก **104/117 ใบ** (`Krungthai` 29/29, `SCB` 28/28, ผิด 13 ใบ) |
| **3. Multi-B** | **No-QR Holdout Test** (ฝึก 114 มี QR -> ทาย 3 ไร้ QR) | 3 | — | **1.0000 / 1.0000** | ทายสลิปไร้ QR (`Slip_No 12, 95, 97` ของกรุงไทย) ถูก **3/3 (100%)** |

> **ข้อสังเกตเชิงลึกจากการวิเคราะห์ Error (`bank_oof_errors`):** จาก 13 ใบที่ทายผิดใน 5-Fold OOF พบว่าเป็นกลุ่ม **`Other`** (ที่รวม 4 ธนาคารสีต่างกันไว้ด้วยกัน) ถึง **8 ใบ** (`GSB 4, BBL 2, ttb 1, TrueMoney 1`), `MAKE` 3 ใบ และ `KBank` 2 ใบ — โดย **`Slip_No=91`** ซึ่งถูกติดป้าย `KBank` ตามรหัสธนาคาร BOT `004` ใน `ML_HW1` กลับถูกโมเดลสีภาพทายว่าเป็น **`MAKE`** เมื่อตรวจสอบ `Ref_ID` (`0462885o98pu466o3WrU`) พบว่าเป็นรูปแบบรหัสของแอป `MAKE by KBank` จริง ๆ สะท้อนว่าโมเดลภาพสามารถแยกธีมแอปได้อย่างแม่นยำ

<table>
  <tr>
    <td align="center" width="50%"><img src="result_plot/06_confusion_matrix_bin.png" alt="Confusion Matrix Binary"></td>
    <td align="center" width="50%"><img src="result_plot/06_confusion_matrix_bank.png" alt="Confusion Matrix Bank"></td>
  </tr>
  <tr>
    <td align="center"><b>Confusion Matrix โจทย์ 1 (Holdout 24 ใบ):</b> Tuned ลดความลึกจาก 8 เหลือ 2 ได้ Accuracy เท่า Baseline (87.5%) แต่ทั่วไปดีกว่าบน GroupKFold</td>
    <td align="center"><b>Confusion Matrix โจทย์ 3 (Holdout 24 ใบ):</b> แยกทั้ง 5 ธนาคารได้ถูกต้อง 100% บนชุดทดสอบจากค่าสีและขอบภาพล้วน</td>
  </tr>
</table>

<table>
  <tr>
    <td align="center" width="50%"><img src="result_plot/06_confusion_matrix_behavior.png" alt="Confusion Matrix Behavior"></td>
    <td align="center" width="50%"><img src="result_plot/06_compare_models.png" alt="Compare Models Summary"></td>
  </tr>
  <tr>
    <td align="center"><b>Confusion Matrix โจทย์ 2 (4-Fold OOF 25 คน):</b> แยกกลุ่ม <code>C0: จ่ายสม่ำเสมอ</code> ได้ 14/14 (100%) โดยมีสับสนบ้างระหว่าง <code>C1</code> กับ <code>C2</code> ที่มีตัวอย่างน้อย</td>
    <td align="center"><b>สรุปเปรียบเทียบทุกโจทย์:</b> การจูนพารามิเตอร์ลดจำนวนใบ (Leaves) ของโจทย์ 1 ลงกว่า 5 เท่า (16 เหลือ 3 ใบ) โดยคง/เพิ่มความแม่นยำในการใช้งานจริง</td>
  </tr>
</table>

---

## 8. การปรับจูนพารามิเตอร์ Decision Tree และกฎการตัดสินใจ

### 8.1 สรุปผลการศึกษาผลกระทบของพารามิเตอร์จาก `GridSearchCV`

| พารามิเตอร์ | ช่วงค่าที่ทดสอบ | ผลกระทบต่อคะแนน 5-Fold CV (`mean_test_score` ของ Macro F1) |
| :--- | :--- | :--- |
| **`max_depth`** | โจทย์ 1: `1..6, None`<br/>โจทย์ 3: `2..8, None` | **มีผลมากที่สุด** • โจทย์ 1 สูงสุดที่ `depth=2` (เฉลี่ย `0.8381`, max `0.8789`) ลึกกว่านี้เริ่ม Overfit (`None` เฉลี่ยเหลือ `0.8072`)<br/>• โจทย์ 3 พุ่งจาก `0.6153` (`depth=2`) -> **`0.8488` (`max=0.8796`)** ที่ `depth=4` แล้วคงที่ |
| **`min_samples_leaf`** | โจทย์ 1: `1, 2, 3, 5, 8`<br/>โจทย์ 3: `1, 2, 3, 5` | • โจทย์ 1 ค่า `1–3` ได้ `max 0.8789` แต่ค่า `5, 8` สูงเกินไปจน Underfit (`max 0.8101`)<br/>• โจทย์ 3 ค่า `1` ดีที่สุด (`max 0.8796`) เพราะคลาส `Other` มีเพียง 10 ใบใน Train |
| **`min_samples_split`** | `2, 4, 6, 10` | เปลี่ยนแปลงน้อยมากเมื่อจำกัด `max_depth` ไว้แล้ว (โจทย์ 1 และ 3 ได้ `max 0.8789` / `0.8796` เท่ากันทุกค่าใน grid) |
| **`criterion`** | `gini`, `entropy` | ใกล้เคียงกัน โดย **`gini`** ให้คะแนนสูงสุดทั้งโจทย์ 1 (`0.8789` vs `0.8566`), โจทย์ 2 (`0.5249`) และโจทย์ 3 (`0.8796` vs `0.8781`) |

**ชุดพารามิเตอร์ที่ดีที่สุดที่เลือกใช้:**
- **โจทย์ 1 (`bin`):** `criterion='gini', max_depth=2, min_samples_leaf=1, min_samples_split=2` (Depth 2, Leaves 3)
- **โจทย์ 2 (`behavior`):** `criterion='gini', max_depth=2, min_samples_leaf=1, min_samples_split=2` (Depth 2, Leaves 3)
- **โจทย์ 3 (`bank`):** `criterion='gini', max_depth=4, min_samples_leaf=1, min_samples_split=2` (Depth 4, Leaves 8)

<table>
  <tr>
    <td align="center" width="50%"><img src="result_plot/05_depth_curve_bin.png" alt="Depth Curve Binary"></td>
    <td align="center" width="50%"><img src="result_plot/05_depth_curve_bank.png" alt="Depth Curve Bank"></td>
  </tr>
  <tr>
    <td align="center"><b>Depth Curve โจทย์ 1 (Binary):</b> CV F1 สูงสุดที่ <code>max_depth=2</code> (0.8789) หลังจากนั้นช่องว่างระหว่าง Train กับ CV กว้างขึ้นอย่างชัดเจน (Overfitting)</td>
    <td align="center"><b>Depth Curve โจทย์ 3 (ธนาคาร):</b> CV F1 เพิ่มขึ้นต่อเนื่องจนจุดหักศอกที่ <code>max_depth=4</code> (0.8796, Accuracy 0.9257)</td>
  </tr>
</table>

<p align="center">
  <img src="result_plot/05_best_feature_importance.png" alt="Best Feature Importance" width="96%"><br/>
  <b>Feature Importance หลังปรับจูน:</b> โจทย์ 1 พึ่งพา <code>expected_due_gap</code> (0.753) + <code>prev_amount</code> (0.247); โจทย์ 2 พึ่งพา <code>payment_count</code> (0.731) + <code>active_span_days</code> (0.269); โจทย์ 3 ใช้ <code>bot_r</code>, <code>pct_purple</code>, <code>mid_g</code>, <code>g_std</code>, <code>r_mean</code>, <code>bot_g</code>
</p>

### 8.2 กฎการตัดสินใจที่ถอดได้จริง (Interpretable If-Else Rules)

```text
=== โจทย์ 1: Binary (ปกติ 40 บ. = class 0 vs รวบยอด >40 บ. = class 1) ===
|--- expected_due_gap <= 60.00
|   |--- prev_amount <= 60.00  --> class: 0 (ปกติ 40 บ.)
|   |--- prev_amount >  60.00  --> class: 1 (รวบยอด >40 บ.)
|--- expected_due_gap >  60.00 --> class: 1 (รวบยอด >40 บ.)

=== โจทย์ 2: Multi-class A พฤติกรรม ML_HW1 (Surrogate Model) ===
Pre-rule Gate: IF payment_count == 0 THEN class C3 (ยังไม่ชำระ/ค้างติดตาม: Student_ID 22)
ELSE (25 คนที่ชำระแล้ว):
|--- payment_count <= 4.50
|   |--- active_span_days <= 27.50 --> class: 1 (C1: กึ่งรวบยอด)
|   |--- active_span_days >  27.50 --> class: 2 (C2: รวบยอด)
|--- payment_count >  4.50         --> class: 0 (C0: จ่ายสม่ำเสมอ)
```

<table>
  <tr>
    <td align="center" width="50%"><img src="result_plot/05_best_tree_bin.png" alt="Best Tree Binary"></td>
    <td align="center" width="50%"><img src="result_plot/05_best_tree_behavior.png" alt="Best Tree Behavior"></td>
  </tr>
  <tr>
    <td align="center"><b>Best Tree โจทย์ 1 (Binary, Depth 2, Leaves 3)</b></td>
    <td align="center"><b>Best Surrogate Tree โจทย์ 2 (Depth 2, Leaves 3 + Pre-rule C3)</b></td>
  </tr>
</table>

<p align="center">
  <img src="result_plot/05_best_tree_bank.png" alt="Best Tree Bank" width="96%"><br/>
  <b>Best Decision Tree โจทย์ 3 (จำแนกธนาคาร 5 คลาส, Depth 4, Leaves 8)</b>
</p>

ดูไฟล์กฎฉบับเต็มได้ที่ [`result_csv/06_tree_rules.txt`](result_csv/06_tree_rules.txt) และสมุดบันทึกการทดลอง [`notebooks/slip_classification_analysis.ipynb`](notebooks/slip_classification_analysis.ipynb)

---

## 9. อภิปรายผล ข้อจำกัด และแนวทางการประยุกต์ใช้งาน

1. **อภิปรายผล:**
   - **การควบคุมความลึกต้นไม้ (`max_depth`) สำคัญที่สุด:** โจทย์ Binary ที่ไม่คุมความลึกจะแตกถึง Depth 8 (16 ใบ, Train 100%) เมื่อคุมเหลือ Depth 2 (3 ใบ) ช่วยเพิ่มความแม่นยำใน `StratifiedGroupKFold` จาก **86.89% -> 88.90%** และทำนายช่วงท้ายเทอม (**Chronological Split**) ได้ถึง **91.67%**
   - **จุดแข็งของ Decision Tree:** สามารถแปลงผลการจัดกลุ่มจาก `ML_HW1` ให้เป็นกฎ If-Else ที่มนุษย์เข้าใจและตรวจสอบได้ทันที (เช่น จ่ายมากกว่า 4 ครั้ง = กลุ่มจ่ายสม่ำเสมอ `C0`) และการตัด `aspect_ratio`/`width`/`height` ออกในโจทย์ธนาคารช่วยให้โมเดลจำแนกสลิปที่ไม่มี QR (ทั้ง 3 ใบของ Krungthai) ได้ถูก **100%**
2. **ข้อจำกัดที่พบ:**
   - **ขนาดกลุ่มตัวอย่างระดับคน (`N=26`) เล็กและไม่สมดุล:** กลุ่ม `C3: ยังไม่ชำระ` มีเพียง 1 คน จึงต้องแยกด้วยกฎ Pre-rule และกลุ่ม `C1` มีเพียง 4 คน ทำให้มีโอกาสสับสนกับ `C2` เล็กน้อย
   - **กลุ่มธนาคาร `Other` เป็นคลาสผสม (`N=12` จาก 4 ธนาคาร):** ทำให้ 8 จาก 13 ข้อผิดพลาดใน 5-Fold OOF เกิดขึ้นในกลุ่มนี้ หากมีสลิป GSB/ttb/BBL เพิ่มขึ้นในอนาคตควรแยกเป็นคลาสเดี่ยวหรือใช้ Ensemble (เช่น Random Forest)
   - **การสกัดสีภาพ:** อ่อนไหวต่อกรณีถ่ายหน้าจอมือถือที่มีแสงจ้า/โหมดมืดที่ต่างจากธีมสลิปมาตรฐาน
3. **แนวทางการประยุกต์ใช้งาน:**
   - นำโมเดล `model/dt_best_bank.pkl` ไปช่วยระบุธนาคารเมื่อ OCR/QR อ่านชื่อธนาคารไม่ออก และใช้กฎของ `dt_best_bin.pkl` กับ `dt_best_behavior_full.pkl` แจ้งเตือนเหรัญญิกล่วงหน้าเมื่อเพื่อนเริ่มมียอดค้างเกิน 60 บาท (`expected_due_gap > 60`)

---

## 10. Tech Stack & วิธีติดตั้งและรันใช้งาน (Windows PowerShell)

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)
![seaborn](https://img.shields.io/badge/seaborn-4C72B0?style=for-the-badge&logo=python&logoColor=white)

> **หมายเหตุความเป็นส่วนตัว:** รีโปนี้แนบไฟล์ [`data/slip_image_features.csv`](data/slip_image_features.csv) (ตัวเลขค่าสี/ขอบ 28 ค่า) มาให้เรียบร้อยแล้ว ผู้ที่โคลนจาก GitHub สามารถรันโค้ดครบทุกขั้นตอนได้ **โดยไม่ต้องมีรูปภาพสลิปจริง**

```powershell
# 1. ติดตั้งไลบรารีที่จำเป็น (Python >= 3.10)
pip install -r requirements.txt

# 2. รันไปป์ไลน์ทั้งหมดตั้งแต่ Step 1 ถึง Step 6
python run_proj.py

# 3. หรือเลือกรันเฉพาะขั้นตอนที่ต้องการ
python fine_tune.py
python dt_test.py

# 4. (ทางเลือก) เปิดดูผลใน Jupyter Notebook
jupyter notebook notebooks/slip_classification_analysis.ipynb
```

---

## 11. แหล่งข้อมูลอ้างอิง (References)
- **ชุดข้อมูลอ้างอิงต้นแบบ (ข้อ 3):**
  - [Household Electric Power Consumption (Kaggle / UCI Machine Learning Repository)](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set)
  - [Smart Meters in London (Kaggle)](https://www.kaggle.com/datasets/jeanmidev/smart-meters-in-london)
- **โครงสร้างตัวอย่างและการทดลองอ้างอิงจากอาจารย์:** [aproot-en/Machine-Learning — ML-03-Classification](https://github.com/aproot-en/Machine-Learning/tree/main/ML-03-Classification)
- **โครงงานก่อนหน้าในชุดเดียวกัน:** [`ML_HW1` — Class Fund Slip Verification & Clustering](../ML_HW1)
