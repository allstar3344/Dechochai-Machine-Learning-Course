# ระบบจำแนกสลิปเงินห้องและพฤติกรรมการจ่ายเงินด้วย Decision Tree (`ML_HW2`)

โครงงานนี้ต่อยอดจากงานแรก ([`ML_HW1_Clustering`](../ML_HW1_Clustering) — Clustering) โดยนำข้อมูลสลิปโอนเงินห้องเรียนจริง **117 รายการ จากนักเรียน 26 คน** มาประยุกต์ใช้กับการเรียนรู้ของเครื่องแบบมีผู้สอน (**Supervised Machine Learning — Classification**) ด้วยอัลกอริทึม **Decision Tree (`DecisionTreeClassifier`)** เพื่อเปรียบเทียบ **การจำแนกแบบสองกลุ่ม (Binary Classification)** และ **หลายกลุ่ม (Multi-class Classification)** โดยอ้างอิงโครงสร้างชุดข้อมูลพฤติกรรมการใช้ไฟฟ้าจาก [Household Electric Power Consumption (Kaggle / UCI)](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set) และ [Smart Meters in London (Kaggle)](https://www.kaggle.com/datasets/jeanmidev/smart-meters-in-london)

---

## 1. วัตถุประสงค์ของโครงงาน
1. เพื่อศึกษาและเข้าใจหลักการของ **การจำแนกประเภทข้อมูล (Classification)** รวมถึงความแตกต่างระหว่างการจำแนกแบบ **สองกลุ่ม (Binary)** และ **หลายกลุ่ม (Multi-class)**
2. เพื่อฝึกปฏิบัติการ **เตรียมชุดข้อมูล** จัดการข้อมูลที่ไม่สมบูรณ์ ตัดคอลัมน์เฉลย (Data Leakage) และเขียนโปรแกรมภาษา Python สร้าง/ปรับค่าแบบจำลอง **Decision Tree** ด้วย `pandas`, `NumPy`, `scikit-learn`, `Matplotlib` และ `Streamlit`
3. เพื่อ **ประเมินและวิเคราะห์ประสิทธิภาพของแบบจำลอง** ด้วย `Accuracy`, `Precision`, `Recall`, `F1-score` และ `Confusion Matrix` พร้อมทดสอบเพิ่มเติมและอภิปรายข้อจำกัด

---

## 2. ความสำคัญของการจำแนก (Classification) และความเชื่อมโยงกับงานแรก (`ML_HW1`)

การจำแนกข้อมูลแบบมีป้ายกำกับ (**Classification**) ช่วยคาดการณ์พฤติกรรมและแยกความผิดปกติจากข้อมูลเวลาจริงได้หลายด้าน เช่น:
- **สัญญาณไฟฟ้าสมอง (EEG)** สำหรับจำแนกสภาวะอารมณ์ ความเครียด หรือสมาธิ
- **สัญญาณไฟฟ้าหัวใจ (ECG)** สำหรับคัดกรองจังหวะการเต้นหัวใจที่ผิดปกติ
- **สัญญาณเครื่องจักร** สำหรับคาดการณ์ความเสี่ยงการชำรุดก่อนเกิดความเสียหาย
- **ข้อมูลการใช้พลังงานไฟฟ้า** สำหรับจำแนกระดับพฤติกรรมการใช้ไฟของครัวเรือน (เช่น ช่วงใช้งานปกติ vs ช่วงใช้ไฟสูง)

งานนี้จึงต่อยอดข้อมูลจาก `ML_HW1` (ที่จัดกลุ่มพฤติกรรมผู้โอนไว้แล้ว) มาสร้างโมเดล **Decision Tree** เพื่ออธิบายการตัดสินใจเป็นกฎ If-Else ครอบคลุมทั้ง 3 โจทย์หลัก:

| เปรียบเทียบ | โจทย์ 1 (`bin`) — รูปแบบการโอน (Binary) | โจทย์ 2 (`behavior`) — กลุ่มพฤติกรรมผู้โอน (Multi-class) | โจทย์ 3 (`bank`) — ธนาคารจากสีภาพสลิป (Multi-class) |
| :--- | :--- | :--- | :--- |
| **จำนวนกลุ่ม** | **2 กลุ่ม** | **3 กลุ่มที่จ่ายแล้ว (แยก C3 ค้างชำระออกก่อน)** | **5 กลุ่ม** |
| **สิ่งที่ทำนาย** | `ปกติ (40 บ.)` vs `รวบยอด (>40 บ.)` | กลุ่มพฤติกรรมจาก `ML_HW1` (`C0, C1, C2` + แยก `C3`) | ธนาคาร/แอปต้นทาง (`KBank, Krungthai, MAKE, SCB, Other`) |
| **ข้อมูลที่ใช้** | เวลาและประวัติก่อนหน้า 14 ตัวแปร (116 ใบ) | สถิติการจ่ายเงินรายคน 7 ตัวแปร (25 คน + เลขที่ 22) | ค่าสี RGB/HSV และความหนาแน่นขอบภาพ 28 ตัวแปร (117 ใบ) |
| **การใช้งานจริง** | คาดการณ์ล่วงหน้าว่าสลิปมีแนวโน้มโอนรวบยอดหรือไม่ | แปลงผล K-Means เป็นกฎที่เหรัญญิกตรวจสอบได้ง่าย | ช่วยระบุธนาคารสำรองเมื่อสลิปไม่มีหรืออ่าน QR Code ไม่ได้ |

---

## 3. ชุดข้อมูลและการตั้งค่าการทดลอง

| หัวข้อ | รายละเอียด |
| :--- | :--- |
| **ชุดข้อมูลต้นทาง** | ตารางจาก `ML_HW1` ([`data/slip_transactions.csv`](data/slip_transactions.csv) 117 แถว, [`data/student_payment_summary.csv`](data/student_payment_summary.csv) 26 คน) และค่าสี/ขอบภาพ [`data/slip_image_features.csv`](data/slip_image_features.csv) (117 แถว x 28 ตัวแปร — **ไม่มีรูปสลิปจริงบน GitHub**) |
| **ชุดข้อมูลอ้างอิง** | [Household Electric Power Consumption (UCI / Kaggle)](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set) และ [Smart Meters in London (Kaggle)](https://www.kaggle.com/datasets/jeanmidev/smart-meters-in-london) |
| **การจัดการข้อมูลขาดหาย** | • โจทย์ 1 (`bin`): ตัด `Slip_No=91` ที่ขาด `Amount`/`Date` ออก 1 แถว (เหลือ 116 ใบ) และแทนค่า `hour` ที่หาย 2 แถวด้วย **Median ของชุด Train = 19.66** เพื่อกัน Leakage<br/>• โจทย์ 2 (`behavior`): แยก `Student_ID=22` (`Cluster=3: ยังไม่ชำระ`, `n=1`) ด้วยเงื่อนไข **`payment_count == 0 -> C3`** เหลือ 25 คนสำหรับแบ่ง Stratified<br/>• โจทย์ 3 (`bank`): ไม่มีค่าว่างใน 28 ตัวแปร (ใช้ครบ 117 ใบ) |
| **ตัวแปรที่ใช้ (Features)** | • โจทย์ 1 (`bin`, **14 ตัวแปร**): `hour`, `day_of_week`, `day_of_month`, `is_friday`, `is_weekend`, `is_night`, `days_from_start`, `slip_seq`, `is_first_slip`, `days_since_prev`, `prev_amount`, `cum_before`, `expected_due_gap`, `qr_valid`<br/>• โจทย์ 2 (`behavior`, **7 ตัวแปร**): `payment_count`, `total_amount`, `avg_amount`, `std_amount`, `avg_payment_hour`, `active_span_days`, `qr_valid_rate`<br/>• โจทย์ 3 (`bank`, **28 ตัวแปรสี/ขอบภาพ**): `r_mean..b_std`, `s_mean..v_std`, `top/mid/bot RGB`, `pct_green/blue/purple/pink/white/dark`, `edge_density`, `g_minus_r`, `b_minus_r` |
| **คอลัมน์ที่ตัดออกเพื่อกัน Leakage** | • โจทย์ 1: ตัด `Amount`, `Tx_Cluster*`, `Student_ID/Name`, `Ref_ID`, `Bank*`, `OCR_*`<br/>• โจทย์ 2: ตัด `Cluster_Label`, `PCA_1/2`, `Agglomerative/DBSCAN_Cluster`, `Student_ID/Name`, `banks_used`, `has_paid`<br/>• โจทย์ 3: ตัด `Bank_Code`, `Ref_ID`, `File_Name`, `Raw_Sender_Text`, `Student_ID` รวมถึง **`width`, `height`, `aspect_ratio`** เพื่อไม่ให้โมเดลจำขนาดหน้าจอมือถือหรือการครอปภาพ |
| **การแบ่งข้อมูล (Train / Test Split)** | Stratified 80/20, `random_state=42`:<br/>• โจทย์ 1 (`bin`): **92 / 24** (`ปกติ 71/19`, `รวบยอด 21/5`)<br/>• โจทย์ 2 (`behavior`): **20 / 5** (และประเมินหลักด้วย **4-Fold Stratified OOF ครบ 25 คน** + **LOOCV**)<br/>• โจทย์ 3 (`bank`): **93 / 24** (`KBank 23/6`, `Krungthai 23/6`, `MAKE 15/4`, `Other 10/2`, `SCB 22/6`) |
| **การตรวจ Scale Invariance** | ทดสอบปรับสเกลด้วย `StandardScaler` พบว่า Decision Tree ให้ผลทำนายตรงกับข้อมูลดิบ **100% (`True`)** ทั้ง 3 โจทย์ |
| **แบบจำลองและการปรับค่า** | `DecisionTreeClassifier(random_state=42)`: เปรียบเทียบ **Baseline** (ค่าเริ่มต้น) vs **Tuned (`GridSearchCV`, scoring = `f1_macro`)** จำนวน 280 / 90 / 224 ชุดค่าพารามิเตอร์สำหรับโจทย์ 1 / 2 / 3 |
| **ตัวชี้วัดที่ใช้** | Accuracy, Precision / Recall / F1-score (Macro & Weighted), Confusion Matrix, **StratifiedGroupKFold (5-Fold)**, **Chronological 80/20**, **LOOCV**, และ **สลิปที่ไม่มี QR Code** |

---

## 4. ผังงานการทำงานของระบบ

```mermaid
flowchart TD
    A["1. นำเข้าข้อมูล ML_HW1 (117 สลิป / 26 คน)<br/>+ ดึงค่าสี/ขอบภาพ 28 ค่า"] --> B["2. เตรียมข้อมูล<br/>ตัดคอลัมน์เฉลยและขนาดภาพ • Train Median • แบ่ง 80/20"]
    B --> C1["3. โจทย์ 1 (Binary)<br/>ปกติ 40 บ. vs รวบยอด >40 บ."]
    B --> C2["3. โจทย์ 2 (กลุ่มพฤติกรรม)<br/>C0..C2 (+แยก C3)"]
    B --> C3["3. โจทย์ 3 (ธนาคารจากภาพ)<br/>ธนาคาร 5 กลุ่มจากสีภาพ"]
    C1 & C2 & C3 --> D["4. ฝึก Decision Tree ค่าเริ่มต้น (Baseline)"]
    D --> E["5. ปรับค่าพารามิเตอร์ด้วย GridSearchCV + Depth Curve"]
    E --> F["6. ประเมินผล & ทดสอบเพิ่มเติม<br/>(Accuracy, F1, CM, GroupKFold, Chrono, LOOCV, ไม่มี QR)"]
    F --> G["7. บันทึกโมเดล ตาราง กราฟ Notebook และหน้าเว็บ app.py"]
```

![ผังงานการทำงานของระบบ ML_HW2](outputs/figures/00_system_flowchart.png)

---

## 5. โครงสร้างชุดข้อมูลและไฟล์ในโปรเจกต์

> **หมายเหตุความเป็นส่วนตัว:** ไม่มีการอัปโหลดรูปภาพสลิปจริงขึ้น GitHub โดยแนบเฉพาะไฟล์ตัวเลขค่าสีและขอบภาพ [`data/slip_image_features.csv`](data/slip_image_features.csv) เพื่อให้ผู้ที่โคลนรีโปสามารถรันโค้ดทั้งหมดได้ทันที

```text
ML_HW2_Classification/
├── app.py                                   # เว็บแอป Streamlit 4 แท็บ (ทำนาย / ตาราง / ปรับค่า / ผลประเมิน)
├── main.py                                  # ตัวรันหลักของทั้งโปรเจกต์ (รันขั้นตอน 1–6 ต่อเนื่อง)
├── requirements.txt                         # ไลบรารี Python ที่จำเป็น
├── README.md                                # สรุปวิธีการทดลอง ผลลัพธ์ และวิธีใช้งาน
├── src/                                     # โมดูลซอร์สโค้ดหลัก
│   ├── __init__.py                          # คำอธิบายแพ็กเกจและรายชื่อโมดูลย่อย
│   ├── config.py                            # พาธกลาง outputs/, ฟีเจอร์, คลาส และฟอนต์ไทย Matplotlib
│   ├── data_loader.py                       # Step 1: โหลด CSV + ดึงค่าสีภาพ 28 ค่า -> data/slip_image_features.csv
│   ├── prepare_data.py                      # Step 2: จัดการค่าว่าง ตัด Leakage ตรวจ StandardScaler และแบ่ง 80/20
│   ├── plot_charts.py                       # Step 3: วาดผังงานระบบและกราฟสำรวจข้อมูล -> outputs/figures/
│   ├── train_model.py                       # Step 4: ฝึก Decision Tree ค่าเริ่มต้น -> outputs/models/dt_base_*.pkl
│   ├── tune_model.py                        # Step 5: ปรับค่าด้วย GridSearchCV -> outputs/models/dt_best_*.pkl
│   └── evaluate_model.py                    # Step 6: ประเมินผล ทดสอบเพิ่มเติม และถอดกฎ -> outputs/evaluation_summary.json
├── data/                                    # slip_transactions.csv, student_payment_summary.csv, student_roster.csv, slip_image_features.csv
├── notebooks/
│   └── slip_classification_analysis.ipynb   # สมุดบันทึก Jupyter Notebook แสดงผลและกราฟครบทุกเซลล์
└── outputs/
    ├── evaluation_summary.json              # สรุปตัวชี้วัดทั้งหมดของทั้ง 3 โจทย์ในรูปแบบ JSON
    ├── tree_rules.txt                       # กฎ If-Else ที่ถอดจากต้นไม้ Decision Tree หลังปรับค่า
    ├── figures/                             # กราฟและผังงานภาษาไทยทั้งหมด (16 ภาพ)
    ├── tables/                              # ตาราง CSV ผลการเตรียมข้อมูล GridSearchCV และผลประเมิน (28 ไฟล์)
    └── models/                              # ไฟล์โมเดลที่บันทึกไว้ 7 ไฟล์ (.pkl)
```

| ไฟล์ / โฟลเดอร์ | คำอธิบายหน้าที่ |
| :--- | :--- |
| [`app.py`](app.py) | เว็บแอป Streamlit 4 แท็บสำหรับอัปโหลดสลิปทายธนาคาร ทำนายการโอน ลองปรับค่า Decision Tree และดูกราฟทั้งหมด |
| [`main.py`](main.py) | สคริปต์หลักสำหรับรันขั้นตอนทั้งหมดในโฟลเดอร์ `src/` ตั้งแต่โหลดข้อมูลจนถึงสรุปผลประเมิน |
| [`src/config.py`](src/config.py) | กำหนดพาธกลาง (`data/`, `outputs/tables/`, `outputs/figures/`, `outputs/models/`) รายชื่อตัวแปร และฟอนต์ไทย |
| [`src/data_loader.py`](src/data_loader.py) | โหลด CSV ต้นทางและดึงค่าสี/ขอบภาพ 28 ค่า (รันเดี่ยวได้ด้วย `python src/data_loader.py`) |
| [`src/prepare_data.py`](src/prepare_data.py) | จัดการค่าว่างเฉพาะชุด Train, ตัด Data Leakage, ทดสอบ `StandardScaler` และแบ่ง 80/20 |
| [`src/plot_charts.py`](src/plot_charts.py) | สร้างผังงานระบบ (`00_system_flowchart.png`) และกราฟ EDA (`02_eda_*.png`) |
| [`src/train_model.py`](src/train_model.py) | ฝึก Baseline `DecisionTreeClassifier` (ค่าเริ่มต้น) และบันทึกโมเดล `dt_base_*.pkl` |
| [`src/tune_model.py`](src/tune_model.py) | ปรับค่าพารามิเตอร์ด้วย `GridSearchCV` สร้าง Depth Curve และวาดต้นไม้หลังปรับค่า |
| [`src/evaluate_model.py`](src/evaluate_model.py) | ประเมินผลเทียบ Baseline vs Tuned, ทดสอบเพิ่มเติม, สร้าง Confusion Matrix และถอดกฎลง [`outputs/tree_rules.txt`](outputs/tree_rules.txt) |
| [`notebooks/slip_classification_analysis.ipynb`](notebooks/slip_classification_analysis.ipynb) | สมุดบันทึกการทดลอง Jupyter Notebook พร้อมตารางและกราฟครบทุกเซลล์ |

ทุกโมดูลใน `src/` สามารถรันแยกเดี่ยวได้ทันที หากไฟล์จากขั้นตอนก่อนหน้ายังไม่มี ระบบจะเรียกขั้นตอนก่อนหน้านั้นให้อัตโนมัติ

---

## 6. การสำรวจข้อมูลเบื้องต้น (Exploratory Data Analysis)

![สำรวจข้อมูลรูปแบบการโอนปกติ vs รวบยอด](outputs/figures/02_eda_binary_payment.png)
- **โจทย์ที่ 1 (Binary):** สลิปปกติ 40 บาท 90 ใบ (77.6%) เทียบกับรวบยอด 26 ใบ (22.4%) โดยตัวแปร `expected_due_gap > 60` แยกสลิปรวบยอดได้เด่นชัด

![สำรวจข้อมูลจำนวนสลิปตามธนาคาร 5 กลุ่มและค่าสี](outputs/figures/02_eda_multiclass_bank.png)
- **โจทย์ที่ 3 (ธนาคารจากภาพ) และสหสัมพันธ์:** Heatmap แสดงค่าสีเฉพาะตัวของแต่ละธนาคาร เช่น `pct_purple` สูงใน SCB, `bot_r` สูงใน Krungthai

![สำรวจข้อมูลกลุ่มพฤติกรรมการชำระเงิน 26 คน](outputs/figures/02_eda_behavior_clusters.png)
- **โจทย์ที่ 2 (กลุ่มพฤติกรรมผู้โอน):** กลุ่มพฤติกรรมจาก `ML_HW1` ทั้ง 26 คน (`C0=14`, `C1=4`, `C2=7`, และ `C3=1` ที่แยกด้วยเงื่อนไขค้างชำระ) พบจุดแบ่งชัดที่ `payment_count = 4.5` และ `active_span_days = 27.5`

---

## 7. ผลการทดลองและการประเมินประสิทธิภาพ

### 7.1 ตารางเปรียบเทียบ Baseline vs Tuned Model ครบทั้ง 3 โจทย์

| โจทย์ | ชุดที่ใช้ประเมิน | รุ่นโมเดล | Depth | Leaves | Train Acc | Test / CV Acc | Precision (Macro) | Recall (Macro) | F1-score (Macro) | F1 (Weighted) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. ปกติ vs รวบยอด (`bin`)** | Holdout Test (24 ใบ) | Baseline | 8 | 16 | 1.0000 | 0.8750 | 0.8056 | 0.8474 | 0.8231 | 0.8790 |
| **1. ปกติ vs รวบยอด (`bin`)** | Holdout Test (24 ใบ) | **Tuned** | **2** | **3** | 0.9239 | **0.8750** | **0.8250** | 0.7737 | 0.7949 | 0.8697 |
| **2. พฤติกรรมผู้โอน (`behavior`)** | 4-Fold OOF (25 คนที่จ่ายแล้ว)* | Baseline | 3 | 4 | 1.0000 | 0.8800 | 0.8111 | 0.8214 | 0.8120 | 0.8821 |
| **2. พฤติกรรมผู้โอน (`behavior`)** | 4-Fold OOF (25 คนที่จ่ายแล้ว)* | **Tuned** | **2** | **3** | 0.9600 | **0.8800** | **0.8111** | **0.8214** | **0.8120** | **0.8821** |
| **3. ธนาคารจากภาพ (`bank`)** | Holdout Test (24 ใบ) | Baseline | 4 | 8 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **3. ธนาคารจากภาพ (`bank`)** | Holdout Test (24 ใบ) | **Tuned** | **4** | **8** | 1.0000 | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** |

> \* **หมายเหตุโจทย์ที่ 2 (`behavior`):** บนชุด Train Split 20 คน กลุ่ม `C1` มีเพียง 3 ตัวอย่าง ทำให้ Inner 3-Fold CV ใน `GridSearchCV` ได้ค่า `best_cv_f1_macro = 0.5249` จึงใช้ **4-Fold Stratified OOF (`N=25`)** และ **LOOCV** เป็นเกณฑ์ประเมินหลัก ส่วน Holdout Test 5 คน ทั้ง Baseline และ Tuned ได้ `1.0000` (5/5) และใช้เงื่อนไข `payment_count == 0 -> C3` สำหรับนักเรียนเลขที่ 22

### 7.2 ประสิทธิภาพรายคลาสของแบบจำลองหลังปรับค่า

| โจทย์ | คลาส (Class) | Precision | Recall | F1-score | Support |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **1. รูปแบบการโอน (`Holdout 24`)** | `ปกติ (40 บ.)` | 0.9000 | 0.9474 | 0.9231 | 19 |
| **1. รูปแบบการโอน (`Holdout 24`)** | `รวบยอด (>40 บ.)` | 0.7500 | 0.6000 | 0.6667 | 5 |
| **2. พฤติกรรมผู้โอน (`4-Fold OOF N=25`)** | `C0: จ่ายสม่ำเสมอ` | 1.0000 | 1.0000 | 1.0000 | 14 |
| **2. พฤติกรรมผู้โอน (`4-Fold OOF N=25`)** | `C1: กึ่งรวบยอด` | 0.6000 | 0.7500 | 0.6667 | 4 |
| **2. พฤติกรรมผู้โอน (`4-Fold OOF N=25`)** | `C2: รวบยอด` | 0.8333 | 0.7143 | 0.7692 | 7 |
| **3. ธนาคารจากภาพ (`Holdout 24`)** | `KBank / Krungthai / MAKE / Other / SCB` | 1.0000 *(ทุกคลาส)* | 1.0000 *(ทุกคลาส)* | 1.0000 *(ทุกคลาส)* | `6 / 6 / 4 / 2 / 6` |

### 7.3 การทดสอบเพิ่มเติม (GroupKFold, แบ่งตามเวลา, LOOCV, สลิปที่ไม่มี QR Code)

| โจทย์ | วิธีทดสอบเพิ่มเติม | จำนวน (N) | Baseline Acc / F1(M) | Tuned Acc / F1(M) | ผลที่ได้ |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1. ปกติ vs รวบยอด** | **StratifiedGroupKFold (5-Fold แยกตามคน)** | 116 | 0.8689 / 0.7912 | **0.8890 / 0.8114** | Tuned ลด Overfitting ได้จริง (+2.0% บนผู้โอนที่ไม่เคยเห็น) |
| **1. ปกติ vs รวบยอด** | **Chronological 80/20 Split** (92 แรก -> 24 ล่าสุด) | 24 | 0.9167 / 0.9161 | **0.9167 / 0.9161** | ทายสลิปช่วงท้ายเทอม (ที่มีรวบยอดจริง 12 ใบ) ได้ 91.67% |
| **2. พฤติกรรมผู้โอน** | **Leave-One-Out CV (LOOCV)** | 25 | 0.7600 / 0.6071 | **0.8000 / 0.6866** | Tuned (Depth 2) ทายถูก **20/25 คน** (Baseline 19/25 คน) |
| **3. ธนาคารจากภาพ** | **StratifiedGroupKFold (5-Fold แยกตามคน)** | 117 | 0.7868 / 0.6713 | **0.8111 / 0.7038** | จำกัด `max_depth=4` กันจำธีมมือถือรายคน ได้ +2.4% |
| **3. ธนาคารจากภาพ** | **5-Fold Stratified OOF (ประเมินครบ 117 ใบ)** | 117 | — | **0.8889 / 0.8319** | ทายถูก **104/117 ใบ** (`Krungthai` 29/29, `SCB` 28/28, ผิด 13 ใบ) |
| **3. ธนาคารจากภาพ** | **ทดสอบสลิปที่ไม่มี QR Code** (ฝึก 114 มี QR -> ทาย 3 ไร้ QR) | 3 | — | **1.0000 / 1.0000** | ทายสลิปไม่มี QR (`Slip_No 12, 95, 97` ของกรุงไทย) ถูก **3/3 (100%)** |

> **ข้อสังเกตจากรายการที่ทายผิดใน 5-Fold OOF (`bank_oof_errors`):** จาก 13 ใบที่ทายผิด พบว่าเป็นกลุ่ม **`Other`** (ที่รวม 4 ธนาคารสีต่างกันไว้ด้วยกัน) ถึง **8 ใบ** (`GSB 4, BBL 2, ttb 1, TrueMoney 1`), `MAKE` 3 ใบ และ `KBank` 2 ใบ — โดย **`Slip_No=91`** ซึ่งถูกติดป้าย `KBank` ตามรหัสธนาคาร `004` ใน `ML_HW1` กลับถูกโมเดลสีภาพทายว่าเป็น **`MAKE`** เมื่อเช็ก `Ref_ID` (`0462885o98pu466o3WrU`) พบว่าเป็นรูปแบบรหัสของแอป `MAKE by KBank` จริง ๆ สะท้อนว่าโมเดลภาพสามารถแยกธีมแอปได้ค่อนข้างแม่น

![Confusion Matrix รูปแบบการโอน](outputs/figures/06_confusion_matrix_bin.png)
![Confusion Matrix ธนาคารจากภาพ](outputs/figures/06_confusion_matrix_bank.png)
![Confusion Matrix กลุ่มพฤติกรรม](outputs/figures/06_confusion_matrix_behavior.png)
![เปรียบเทียบผลและขนาดต้นไม้ Baseline vs Tuned](outputs/figures/06_compare_models.png)

---

## 8. การปรับค่า Decision Tree และกฎการตัดสินใจ

### 8.1 สรุปผลของพารามิเตอร์แต่ละตัวจาก `GridSearchCV`

| พารามิเตอร์ | ช่วงค่าที่ทดสอบ | ผลต่อคะแนน 5-Fold CV (`Macro F1`) |
| :--- | :--- | :--- |
| **`max_depth`** | โจทย์ 1: `1..6, None`<br/>โจทย์ 3: `2..8, None` | **มีผลมากที่สุด** • โจทย์ 1 สูงสุดที่ `depth=2` (เฉลี่ย `0.8381`, max `0.8789`) ลึกกว่านี้เริ่ม Overfit (`None` เฉลี่ยเหลือ `0.8072`)<br/>• โจทย์ 3 เพิ่มจาก `0.6153` (`depth=2`) -> **`0.8488` (`max=0.8796`)** ที่ `depth=4` แล้วคงที่ |
| **`min_samples_leaf`** | โจทย์ 1: `1, 2, 3, 5, 8`<br/>โจทย์ 3: `1, 2, 3, 5` | • โจทย์ 1 ค่า `1–3` ได้ `max 0.8789` แต่ค่า `5, 8` สูงเกินไปจน Underfit (`max 0.8101`)<br/>• โจทย์ 3 ค่า `1` ดีที่สุด (`max 0.8796`) เพราะกลุ่ม `Other` มีเพียง 10 ใบใน Train |
| **`min_samples_split`** | `2, 4, 6, 10` | เปลี่ยนแปลงน้อยมากเมื่อจำกัด `max_depth` ไว้แล้ว (โจทย์ 1 และ 3 ได้ `max 0.8789` / `0.8796` เท่ากันทุกค่าใน grid) |
| **`criterion`** | `gini`, `entropy` | ใกล้เคียงกัน โดย **`gini`** ให้คะแนนสูงสุดทั้งโจทย์ 1 (`0.8789` vs `0.8566`), โจทย์ 2 (`0.5249`) และโจทย์ 3 (`0.8796` vs `0.8781`) |

**ชุดพารามิเตอร์ที่เลือกใช้:**
- **โจทย์ 1 (`bin`):** `criterion='gini', max_depth=2, min_samples_leaf=1, min_samples_split=2` (Depth 2, Leaves 3)
- **โจทย์ 2 (`behavior`):** `criterion='gini', max_depth=2, min_samples_leaf=1, min_samples_split=2` (Depth 2, Leaves 3)
- **โจทย์ 3 (`bank`):** `criterion='gini', max_depth=4, min_samples_leaf=1, min_samples_split=2` (Depth 4, Leaves 8)

![Depth Curve รูปแบบการโอน](outputs/figures/05_depth_curve_bin.png)
![Depth Curve ธนาคารจากภาพ](outputs/figures/05_depth_curve_bank.png)
![ความสำคัญของตัวแปรหลังปรับค่า](outputs/figures/05_best_feature_importance.png)

### 8.2 กฎการตัดสินใจที่ถอดได้จริง (If-Else Rules)

```text
=== กฎการตัดสินใจ 1: รูปแบบการโอน (ปกติ 40 บ. = 0, รวบยอด >40 บ. = 1) ===
|--- expected_due_gap <= 60.00
|   |--- prev_amount <= 60.00  --> class: 0 (ปกติ 40 บ.)
|   |--- prev_amount >  60.00  --> class: 1 (รวบยอด >40 บ.)
|--- expected_due_gap >  60.00 --> class: 1 (รวบยอด >40 บ.)

=== กฎการตัดสินใจ 2: กลุ่มพฤติกรรมผู้โอน (อิงผลจาก ML_HW1) ===
เงื่อนไขเพิ่มเติม: IF payment_count == 0 THEN class C3 (ยังไม่ชำระ/ค้างติดตาม: Student_ID 22)
ELSE (25 คนที่ชำระแล้ว):
|--- payment_count <= 4.50
|   |--- active_span_days <= 27.50 --> class: 1 (C1: กึ่งรวบยอด)
|   |--- active_span_days >  27.50 --> class: 2 (C2: รวบยอด)
|--- payment_count >  4.50         --> class: 0 (C0: จ่ายสม่ำเสมอ)
```

![Decision Tree หลังปรับค่า รูปแบบการโอน](outputs/figures/05_best_tree_bin.png)
![Decision Tree หลังปรับค่า กลุ่มพฤติกรรมผู้โอน](outputs/figures/05_best_tree_behavior.png)
![Decision Tree หลังปรับค่า ธนาคาร 5 กลุ่ม](outputs/figures/05_best_tree_bank.png)

ดูไฟล์กฎฉบับเต็มได้ที่ [`outputs/tree_rules.txt`](outputs/tree_rules.txt), สรุปผลรวม JSON ได้ที่ [`outputs/evaluation_summary.json`](outputs/evaluation_summary.json) และสมุดบันทึกการทดลอง [`notebooks/slip_classification_analysis.ipynb`](notebooks/slip_classification_analysis.ipynb)

---

## 9. อภิปรายผล ข้อจำกัด และแนวทางการประยุกต์ใช้งาน

1. **อภิปรายผล:**
   - **การคุมความลึกต้นไม้ (`max_depth`) ช่วยลด Overfitting ได้ชัด:** โจทย์ Binary ที่ไม่คุมความลึกจะแตกถึง Depth 8 (16 ใบ, Train 100%) เมื่อคุมเหลือ Depth 2 (3 ใบ) ช่วยเพิ่มความแม่นยำใน `StratifiedGroupKFold` จาก **86.89% -> 88.90%** และทำนายช่วงท้ายเทอม (**Chronological Split**) ได้ถึง **91.67%**
   - **จุดเด่นของ Decision Tree:** สามารถแปลงผลการจัดกลุ่มจาก `ML_HW1` ให้เป็นกฎ If-Else ที่อ่านเข้าใจง่าย (เช่น โอนมากกว่า 4 ครั้ง = กลุ่มจ่ายสม่ำเสมอ `C0`) และการตัดขนาดภาพ (`aspect_ratio`/`width`/`height`) ออกในโจทย์ธนาคารช่วยให้จำแนกสลิปที่ไม่มี QR (ทั้ง 3 ใบของ Krungthai) ได้ถูก **100%**
2. **ข้อจำกัดที่พบ:**
   - **ขนาดกลุ่มตัวอย่างระดับคน (`N=26`) ยังเล็กและไม่สมดุล:** กลุ่ม `C3: ยังไม่ชำระ` มีเพียง 1 คน จึงต้องแยกด้วยเงื่อนไขค้างชำระ และกลุ่ม `C1` มีเพียง 4 คน ทำให้มีโอกาสสับสนกับ `C2` เล็กน้อย
   - **กลุ่มธนาคาร `Other` รวมหลายธนาคารไว้ด้วยกัน (`N=12` จาก 4 ธนาคาร):** ทำให้ 8 จาก 13 ข้อผิดพลาดใน 5-Fold OOF เกิดขึ้นในกลุ่มนี้ หากมีสลิป GSB/ttb/BBL เพิ่มขึ้นควรแยกเป็นกลุ่มเดี่ยวหรือใช้โมเดลกลุ่มต้นไม้อย่าง Random Forest ร่วมด้วย
   - **การดึงค่าสีจากภาพ:** อาจคลาดเคลื่อนได้หากสลิปถูกถ่ายจากหน้าจอมือถือที่มีแสงสะท้อนหรือเปิดโหมดมืดต่างจากธีมปกติของธนาคาร
3. **แนวทางการประยุกต์ใช้งาน:**
   - นำโมเดล [`outputs/models/dt_best_bank.pkl`](outputs/models/dt_best_bank.pkl) ไปช่วยระบุธนาคารเมื่อ QR Code เสียหาย และใช้กฎของ `dt_best_bin.pkl` กับ `dt_best_behavior_full.pkl` แจ้งเตือนเหรัญญิกเมื่อเพื่อนเริ่มมียอดค้างเกิน 60 บาท (`expected_due_gap > 60`)

---

## 10. วิธีติดตั้งและรันใช้งาน

> **หมายเหตุความเป็นส่วนตัว:** รีโปนี้แนบไฟล์ [`data/slip_image_features.csv`](data/slip_image_features.csv) (ตัวเลขค่าสี/ขอบ 28 ค่า) มาให้เรียบร้อยแล้ว ผู้ที่โคลนจาก GitHub สามารถรันโค้ดครบทุกขั้นตอนได้ **โดยไม่ต้องมีรูปภาพสลิปจริง**

```powershell
# 1. ติดตั้งไลบรารีที่จำเป็น (Python >= 3.10)
pip install -r requirements.txt

# 2. เปิดเว็บแอปพลิเคชัน Streamlit (ครบทั้ง 4 แท็บ)
python -m streamlit run app.py

# 3. หรือรันขั้นตอนเตรียมข้อมูล ฝึก และประเมินผลทั้งหมดในเทอร์มินัล
python main.py

# 4. หรือเลือกรันเฉพาะไฟล์ที่ต้องการใน src/
python src/tune_model.py
python src/evaluate_model.py
```

หรือเปิดไฟล์ [`notebooks/slip_classification_analysis.ipynb`](notebooks/slip_classification_analysis.ipynb) เพื่อดูขั้นตอนการทดลองและผลลัพธ์ทีละเซลล์ได้ทันที

---

## 11. แหล่งข้อมูลอ้างอิง (References)
- **ชุดข้อมูลอ้างอิงต้นแบบ (Reference Datasets):**
  - [Household Electric Power Consumption (Kaggle / UCI Machine Learning Repository)](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set)
  - [Smart Meters in London (Kaggle)](https://www.kaggle.com/datasets/jeanmidev/smart-meters-in-london)
  - **แนวทางการนำมาอ้างอิงและประยุกต์ใช้:** โครงงานนี้นำรูปแบบตารางข้อมูลเชิงเวลา (`Date`, `Time` คู่กับตัวแปรเชิงตัวเลขรายรายการ) รวมถึงลำดับขั้นตอนการเตรียมข้อมูล (จัดการค่าว่าง, คัดเลือกตัวแปร, ตัดข้อมูลเฉลย, แบ่งชุด Train/Test), การจำแนกพฤติกรรมด้วย `DecisionTreeClassifier`, และการประเมินผลมาประยุกต์ใช้กับข้อมูลสลิปโอนเงินห้องจริงในไฟล์ `data/slip_transactions.csv`, `data/student_payment_summary.csv` และ `data/slip_image_features.csv`
- **โครงงานก่อนหน้าในชุดเดียวกัน:** [`ML_HW1_Clustering` — ระบบตรวจสอบสลิปเงินห้อง และจัดกลุ่มพฤติกรรมการชำระเงิน](../ML_HW1_Clustering)
