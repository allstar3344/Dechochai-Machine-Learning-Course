# ระบบจำแนกสลิปเงินห้องและพยากรณ์ยอดโอนด้วย KNN (`ML_HW3`)

โครงงานนี้ต่อยอดจาก [`ML_HW1_Clustering`](../ML_HW1_Clustering) (Clustering) และ [`ML_HW2_Classification`](../ML_HW2_Classification) (Decision Tree) โดยนำข้อมูลสลิปโอนเงินห้องเรียนจริง **117 รายการ จากนักเรียน 26 คน** มาประยุกต์ใช้กับอัลกอริทึม **k-Nearest Neighbors (KNN)** ครบทั้ง **การจำแนกประเภทข้อมูล (`KNeighborsClassifier`)** และ **การพยากรณ์ยอดเงินที่จะโอนเป็นบาท (`KNeighborsRegressor` + `RMSE`)** พร้อมเปรียบเทียบผลตรง ๆ กับ `Dummy` และ `Decision Tree` จาก `ML_HW2` โดยอ้างอิงชุดข้อมูลพฤติกรรมการใช้ไฟฟ้าจาก [Household Electric Power Consumption (Kaggle / UCI)](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set) และ [Smart Meters in London (Kaggle)](https://www.kaggle.com/datasets/jeanmidev/smart-meters-in-london)

---

## 1. วัตถุประสงค์ของโครงงาน
1. เพื่อศึกษาและเข้าใจหลักการทำงานของ **KNN (k-Nearest Neighbors)** ทั้งด้าน **การจำแนก (Classification)** และ **การพยากรณ์ค่าต่อเนื่อง (Regression)** จากความใกล้เคียงของจุดข้อมูล
2. เพื่อฝึกการ **เตรียมข้อมูล** จัดการค่าว่าง ตัดคอลัมน์เฉลย **ปรับมาตราส่วนข้อมูลด้วย `StandardScaler` ภายใน `Pipeline`** และทดลองปรับค่า `k`, น้ำหนักโหวต (`weights`), และสูตรระยะทาง (`metric`) ด้วย Python (`pandas`, `NumPy`, `scikit-learn`, `Matplotlib`, `Streamlit`)
3. เพื่อ **ประเมินและวิเคราะห์ประสิทธิภาพของแบบจำลอง** ด้วย `Accuracy`, `Precision`, `Recall`, `F1-score`, `Confusion Matrix`, `RMSE`, `MAE`, และ `R²` เทียบกับ `Dummy Baseline` และ `Decision Tree` (`ML_HW2`)

---

## 2. ความสำคัญของการจำแนกด้วย KNN และความเชื่อมโยงกับงานเดิม

การจำแนกข้อมูลแบบมีป้ายกำกับช่วยวิเคราะห์และคัดกรองพฤติกรรมจากข้อมูลอนุกรมเวลาและสัญญาณจริงได้หลายด้าน เช่น **สัญญาณไฟฟ้าสมอง (EEG)**, **สัญญาณไฟฟ้าหัวใจ (ECG)**, **สัญญาณเครื่องจักร** และ **ข้อมูลการใช้พลังงานไฟฟ้า** สำหรับแบ่งระดับการใช้งาน (เช่น ปกติ vs สูง) จากช่วงเวลาและค่าตัวเลขที่คล้ายกัน

ในชุดงานต่อเนื่องทั้ง 3 งาน ใช้ข้อมูลสลิปเงินห้องชุดเดียวกัน (117 สลิป / 26 คน) และวิธีแบ่ง Train/Test เดียวกัน (`random_state=42`):
- **`ML_HW1`**: อ่านสลิปอัตโนมัติ (QR + OCR) และจัดกลุ่มพฤติกรรมผู้โอน (`K-Means`)
- **`ML_HW2`**: จำแนกด้วย **Decision Tree** เพื่ออธิบายเป็นกฎ If-Else
- **`ML_HW3`**: จำแนกและพยากรณ์ยอดโอนด้วย **KNN** เพื่อวัดระยะห่างกับเพื่อนบ้านที่ใกล้ที่สุด พร้อมเทียบผลกับ `ML_HW2`

| เปรียบเทียบ | โจทย์ 1 (`bin`) — รูปแบบการโอน | โจทย์ 2 (`behavior`) — กลุ่มพฤติกรรมผู้โอน | โจทย์ 3 (`bank`) — ธนาคารจากสีภาพ | โจทย์ 4 (`amount_reg`) — พยากรณ์ยอดโอน |
| :--- | :--- | :--- | :--- | :--- |
| **ประเภทงาน** | Classification (2 กลุ่ม) | Classification (3 กลุ่มที่จ่ายแล้ว + แยก `C3`) | Classification (5 กลุ่ม) | **Regression (ค่าต่อเนื่อง, บาท)** |
| **เป้าหมาย** | `ปกติ (40 บ.)` vs `รวบยอด (>40 บ.)` | กลุ่ม `C0, C1, C2` (+ แยก `C3` ค้างชำระ) | `KBank, Krungthai, MAKE, SCB, Other` | ยอดเงินที่จะโอนจริง (`Amount`, บาท) |
| **จำนวนข้อมูล** | 116 ใบ (Train 92 / Test 24) | 25 คน (Train 20 / Test 5, 4-Fold OOF 25 คน) | 117 ใบ (Train 93 / Test 24) | 116 ใบ (Train 92 / Test 24) |
| **ตัวแปรที่ใช้** | เวลาและประวัติก่อนหน้า 14 ตัวแปร | สถิติการจ่ายรายคน 7 ตัวแปร | ค่าสี RGB/HSV และขอบภาพ 28 ตัวแปร | ชุดเดียวกับโจทย์ 1 (14 ตัวแปร) |

---

## 3. ชุดข้อมูลและการตั้งค่าการทดลอง

| หัวข้อ | รายละเอียด |
| :--- | :--- |
| **ชุดข้อมูลต้นทาง** | ตารางจาก `ML_HW1`/`ML_HW2` ([`data/slip_transactions.csv`](data/slip_transactions.csv) 117 แถว, [`data/student_payment_summary.csv`](data/student_payment_summary.csv) 26 คน) และค่าสี/ขอบภาพ [`data/slip_image_features.csv`](data/slip_image_features.csv) (117 แถว x 28 ตัวแปร — **ไม่มีรูปสลิปจริงบน GitHub**) |
| **ชุดข้อมูลอ้างอิง** | [Household Electric Power Consumption (UCI / Kaggle)](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set) และ [Smart Meters in London (Kaggle)](https://www.kaggle.com/datasets/jeanmidev/smart-meters-in-london) |
| **การจัดการข้อมูลขาดหาย** | • `bin` และ `amount_reg`: ตัด `Slip_No=91` ที่ขาด `Amount`/`Date` (เหลือ 116 ใบ) และแทนค่า `hour` ที่หาย 2 แถวด้วย **Train Median = 19.66**<br/>• `behavior`: แยกเลขที่ 22 (`payment_count == 0 -> C3`, `n=1`) เหลือ 25 คน<br/>• `bank`: ไม่มีค่าว่าง (ใช้ครบ 117 ใบ) |
| **การแบ่งข้อมูล** | Stratified 80/20, `random_state=42` ตรงกับ `ML_HW2` (`bin`/`amount_reg`: 92/24, `behavior`: 20/5 + 4-Fold OOF 25 คน, `bank`: 93/24) |
| **การปรับมาตราส่วนข้อมูล** | ใช้ `StandardScaler` ภายใน `sklearn.pipeline.Pipeline` (คำนวณค่าเฉลี่ยและส่วนเบี่ยงเบนมาตรฐานจากชุด Train เท่านั้นเพื่อกัน Data Leakage) |
| **Baseline** | `DummyClassifier(strategy="most_frequent")` สำหรับงานจำแนก และ `DummyRegressor(strategy="mean")` สำหรับงานพยากรณ์ยอดโอน + เทียบ KNN ไม่ปรับสเกล vs ปรับสเกล (`k=5`) |
| **การปรับค่า (`GridSearchCV`)** | ทดสอบ 32 ชุดค่าต่อโจทย์: `weights = [uniform, distance]`, `metric = [euclidean, manhattan]`, `k = [1, 3, 5, 7, 9, 11, 13, 15]` (ส่วน `behavior` ใช้ 3-Fold CV บน Train 20 คน จึงจำกัด `k = [1, 2, 3, 4, 5, 7, 9, 11]`) |
| **ตัวชี้วัด** | Accuracy, Precision / Recall / F1-score (Macro & Weighted), Confusion Matrix, **RMSE / MAE / R²**, **StratifiedGroupKFold (5-Fold)**, **Chronological 80/20**, **LOOCV**, และ **สลิปที่ไม่มี QR Code** |

---

## 4. ผังงานการทำงานของระบบ

```mermaid
flowchart TD
    A["1. นำเข้าข้อมูลจาก ML_HW2<br/>117 สลิป / 26 คน + ค่าสีภาพ 28 ค่า"] --> B["2. เตรียมข้อมูลและ StandardScaler<br/>ตัดคอลัมน์เฉลย • Train Median • แบ่ง 80/20"]
    B --> C1["3. จำแนก 3 โจทย์<br/>bin / behavior / bank"]
    B --> C2["3. พยากรณ์ยอดโอน<br/>amount_reg (บาท, RMSE)"]
    C1 & C2 --> D["4. ฝึก Dummy & KNN ค่าเริ่มต้น<br/>เทียบก่อน vs หลังปรับสเกล (k=5)"]
    D --> E["5. ปรับค่า k, weights, metric ด้วย GridSearchCV<br/>(StandardScaler อยู่ใน Pipeline ทุก Fold)"]
    E --> F["6. ประเมินผล ทดสอบเพิ่มเติม และเทียบกับ Decision Tree (ML_HW2)"]
    F --> G["7. บันทึกโมเดล ตาราง กราฟ 11 ภาพ Notebook และเว็บ app.py"]
```

![ผังงานระบบจำแนกสลิปเงินห้องและพยากรณ์ยอดโอนด้วย KNN](outputs/figures/00_system_flowchart.png)

---

## 5. โครงสร้างชุดข้อมูลและไฟล์ในโปรเจกต์

> **หมายเหตุความเป็นส่วนตัว:** ไม่มีการอัปโหลดรูปภาพสลิปจริงขึ้น GitHub โดยแนบเฉพาะไฟล์ตัวเลขค่าสีและขอบภาพ [`data/slip_image_features.csv`](data/slip_image_features.csv) เพื่อให้ผู้ที่โคลนรีโปสามารถรันโค้ดได้ทันที

```text
ML_HW3_KNN/
├── app.py                                   # เว็บแอป Streamlit 4 แท็บ (ทำนาย+เพื่อนบ้าน / ตาราง / ปรับค่า KNN / เทียบ DT)
├── main.py                                  # ตัวรันหลักครบทั้ง 6 ขั้นตอนต่อเนื่อง
├── requirements.txt                         # ไลบรารี Python ที่จำเป็น
├── README.md                                # สรุปวิธีการทดลอง ผลลัพธ์ และคู่มือใช้งาน
├── src/
│   ├── __init__.py                          # คำอธิบายแพ็กเกจและรายชื่อโมดูลย่อย
│   ├── config.py                            # พาธกลาง outputs/, ฟีเจอร์, คลาส และค่าอ้างอิงสำรองจาก ML_HW2
│   ├── data_loader.py                       # Step 1: โหลด CSV จาก ML_HW2 และฟังก์ชันดึงค่าสี/ขอบภาพ 28 ค่า
│   ├── prepare_data.py                      # Step 2: เตรียมข้อมูล แบ่ง 80/20 และตรวจผล StandardScaler
│   ├── plot_charts.py                       # Step 3: วาดผังงานระบบและกราฟสำรวจข้อมูล -> outputs/figures/
│   ├── train_model.py                       # Step 4: ฝึก Dummy และ KNN ค่าเริ่มต้น (k=5) ก่อน/หลังปรับสเกล
│   ├── tune_model.py                        # Step 5: ปรับค่าด้วย GridSearchCV และสร้างกราฟ K-Curve
│   └── evaluate_model.py                    # Step 6: ประเมินผล พยากรณ์ RMSE และเทียบ KNN vs Decision Tree
├── data/                                    # slip_transactions.csv, student_payment_summary.csv, student_roster.csv, slip_image_features.csv
├── notebooks/
│   └── slip_knn_analysis.ipynb              # สมุดบันทึก Jupyter Notebook แสดงผลและกราฟครบทุกเซลล์
└── outputs/
    ├── evaluation_summary.json              # สรุปตัวชี้วัดทั้งหมดของทั้ง 4 โจทย์ในรูปแบบ JSON
    ├── figures/                             # กราฟและผังงานภาษาไทยทั้งหมด (11 ภาพ)
    ├── tables/                              # ตาราง CSV ผลการเตรียมข้อมูล ปรับค่า และเปรียบเทียบโมเดล
    └── models/                              # ไฟล์โมเดล KNN Pipeline ที่บันทึกไว้ 9 ไฟล์ (.pkl)
```

| ไฟล์ / โฟลเดอร์ | คำอธิบายหน้าที่ |
| :--- | :--- |
| [`app.py`](app.py) | เว็บแอป Streamlit 4 แท็บ พร้อมแสดงสลิป/นักเรียนเพื่อนบ้านที่ใกล้ที่สุด และปรับค่า KNN สด |
| [`main.py`](main.py) | สคริปต์หลักสำหรับรันขั้นตอนทั้งหมดในโฟลเดอร์ `src/` ตั้งแต่โหลดข้อมูลจนถึงสรุปผลเทียบ `ML_HW2` |
| [`src/data_loader.py`](src/data_loader.py) | โหลด CSV ต้นทางและมีฟังก์ชันดึงค่าสี/ขอบภาพ 28 ค่าสำหรับหน้าอัปโหลดรูป |
| [`src/prepare_data.py`](src/prepare_data.py) | จัดการค่าว่างแบบ Train Median, ตัดคอลัมน์เฉลย และแบ่งชุด Train/Test ตรงกับ `ML_HW2` |
| [`src/plot_charts.py`](src/plot_charts.py) | สร้างผังงานระบบ, กราฟเทียบช่วงค่าตัวแปรก่อน/หลังสเกล และ PCA 2D ของกลุ่มเพื่อนบ้าน |
| [`src/train_model.py`](src/train_model.py) | ฝึก `DummyClassifier`/`DummyRegressor` และ KNN (`k=5`) เทียบไม่ปรับสเกล vs ปรับด้วย `StandardScaler` |
| [`src/tune_model.py`](src/tune_model.py) | ปรับค่า `n_neighbors`, `weights`, `metric` ด้วย `GridSearchCV` ภายใน `Pipeline` |
| [`src/evaluate_model.py`](src/evaluate_model.py) | ประเมินผลทุกโจทย์ ทดสอบเพิ่มเติม งานพยากรณ์ `RMSE` และเทียบกับ Decision Tree (`ML_HW2`) |
| [`notebooks/slip_knn_analysis.ipynb`](notebooks/slip_knn_analysis.ipynb) | สมุดบันทึกการทดลอง Jupyter Notebook พร้อมตารางและกราฟครบทุกเซลล์ |

---

## 6. การสำรวจข้อมูลเบื้องต้นและผลของ `StandardScaler`

![เปรียบเทียบช่วงค่าตัวแปรก่อนและหลัง StandardScaler](outputs/figures/02_eda_scaling_effect.png)
- ก่อนปรับสเกล ตัวแปรที่มีหน่วยเป็นบาท (เช่น `total_amount`, `expected_due_gap`) มีช่วงค่ากว้างกว่าตัวแปร 0/1 อย่าง `is_friday` หรือ `qr_valid` หลายร้อยเท่า ทำให้มีน้ำหนักครอบงำการคำนวณระยะทางของ KNN เมื่อใช้ `StandardScaler` ทุกตัวแปรจะอยู่ในช่วง Z-score เดียวกัน (`Mean = 0, Std = 1`)

![แผนภาพ PCA 2D แสดงกลุ่มเพื่อนบ้านหลังปรับสเกล](outputs/figures/02_eda_pca_neighbors.png)
- ในพื้นที่หลังปรับสเกล กลุ่มพฤติกรรมผู้โอน (`C0, C1, C2`) และกลุ่มธนาคาร (`KBank, Krungthai, MAKE, SCB, Other`) แยกตัวเป็นบริเวณเพื่อนบ้านที่ชัดเจน ทำให้ KNN จัดจำแนกจากตัวอย่างที่ใกล้ที่สุดได้ตรงจุด

![เทียบผล Dummy, KNN ไม่ปรับสเกล และ KNN + StandardScaler](outputs/figures/04_scaling_comparison.png)

| โจทย์ | ชุดที่ใช้ประเมิน | Dummy Baseline | KNN ไม่ปรับสเกล (`k=5`) | KNN + `StandardScaler` (`k=5`) | ข้อสังเกต |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1. ปกติ vs รวบยอด (`bin`)** | Holdout Test (24 ใบ) | F1 `0.4419` (Acc `0.7917`) | F1 `0.7491` (Acc `0.8750`) | F1 **`0.7491`** (Acc `0.8750`) | เท่ากันที่ `k=5` |
| **2. พฤติกรรมผู้โอน (`behavior`)** | 4-Fold OOF (25 คน) | F1 `0.2393` (Acc `0.5600`) | F1 `0.7685` (Acc `0.8000`) | F1 **`0.7917`** (Acc `0.8400`) | ปรับสเกลช่วยให้ Macro F1 เพิ่มขึ้น (`+0.0232`) |
| **3. ธนาคารจากภาพ (`bank`)** | Holdout Test (24 ใบ) | F1 `0.0800` (Acc `0.2500`) | F1 **`1.0000`** (Acc `1.0000`) | F1 `0.8000` (Acc `0.8333`) | ค่าสีดิบอยู่ในช่วง `[0, 1]` อยู่แล้ว การทำ Z-score ที่ `k=5` จึงขยายสัญญาณรบกวนในบางคลาสสีน้อย (เช่น `SCB` vs `Other`) |
| **4. พยากรณ์ยอดโอน (`amount_reg`)** | Holdout Test (24 ใบ) | RMSE `30.75` บ. | RMSE `20.20` บ. | RMSE **`18.90` บ.** | ปรับสเกลช่วยลดความคลาดเคลื่อน `RMSE` ลงอีก **1.30 บาท** |

---

## 7. ผลการปรับค่าพารามิเตอร์ `k` และ `GridSearchCV`

| โจทย์ | CV Folds | ชุดค่าที่ลอง | ค่าที่เลือก (`n_neighbors`, `weights`, `metric`) | คะแนน CV ที่ดีที่สุด |
| :--- | :---: | :---: | :--- | :---: |
| **1. ปกติ vs รวบยอด (`bin`)** | 5 | 32 | `k=1`, `uniform`, `manhattan` | Macro F1 `0.7032` |
| **2. พฤติกรรมผู้โอน (`behavior`)** | 3 | 32 | `k=3`, `uniform`, `euclidean` | Macro F1 `0.6903` |
| **3. ธนาคารจากภาพ (`bank`)** | 5 | 32 | `k=1`, `uniform`, `euclidean` | Macro F1 `0.9364` |
| **4. พยากรณ์ยอดโอน (`amount_reg`)** | 5 | 32 | `k=5`, `uniform`, `euclidean` | RMSE `35.9342` บ. |

![กราฟเลือกค่า k งานจำแนก 3 โจทย์](outputs/figures/05_k_curve_classification.png)
![กราฟเลือกค่า k งานพยากรณ์ยอดโอน](outputs/figures/05_k_curve_regression.png)

- ในงานจำแนก `bin` และ `bank` ค่า `k=1` ให้ CV Macro F1 สูงสุดเพราะมีข้อมูลบางกลุ่มขนาดเล็ก (`Other` ใน Train มี 10 ใบ) และสลิปของธนาคารเดียวกันมีโทนสีใกล้กันมาก ส่วน `behavior` ลงตัวที่ `k=3` (`4-Fold CV Macro F1 = 1.0000`) และงานพยากรณ์ยอดโอน `amount_reg` ให้ CV RMSE ต่ำสุดที่ `k=5` (`35.93 บ.`) ก่อนที่ค่าคลาดเคลื่อนจะเพิ่มขึ้นเมื่อ `k` ใหญ่เกินไป

---

## 8. ผลการประเมินและเทียบกับ Decision Tree (`ML_HW2`)

### 8.1 เปรียบเทียบ Dummy vs KNN (`ML_HW3`) vs Decision Tree (`ML_HW2`)

| โจทย์ | ชุดที่ใช้ประเมิน | รุ่นโมเดล | Accuracy | Precision (Macro) | Recall (Macro) | F1-score (Macro) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **1. ปกติ vs รวบยอด (`bin`)** | Holdout Test (24 ใบ) | Dummy (`most_frequent`) | 0.7917 | 0.3958 | 0.5000 | 0.4419 |
| **1. ปกติ vs รวบยอด (`bin`)** | Holdout Test (24 ใบ) | **KNN (`ML_HW3 Tuned`, `k=1`)** | **0.8750** | **0.8250** | **0.7737** | **0.7949** |
| **1. ปกติ vs รวบยอด (`bin`)** | Holdout Test (24 ใบ) | Decision Tree (`ML_HW2 Tuned`) | 0.8750 | 0.8250 | 0.7737 | 0.7949 |
| **2. พฤติกรรมผู้โอน (`behavior`)** | 4-Fold OOF (25 คน) | Dummy (`most_frequent`) | 0.5600 | 0.1867 | 0.3333 | 0.2393 |
| **2. พฤติกรรมผู้โอน (`behavior`)** | 4-Fold OOF (25 คน) | **KNN (`ML_HW3 Tuned`, `k=3`)** | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| **2. พฤติกรรมผู้โอน (`behavior`)** | 4-Fold OOF (25 คน) | Decision Tree (`ML_HW2 Tuned`) | 0.8800 | 0.8111 | 0.8214 | 0.8120 |
| **3. ธนาคารจากภาพ (`bank`)** | Holdout Test (24 ใบ) | Dummy (`most_frequent`) | 0.2500 | 0.0500 | 0.2000 | 0.0800 |
| **3. ธนาคารจากภาพ (`bank`)** | Holdout Test (24 ใบ) | **KNN (`ML_HW3 Tuned`, `k=1`)** | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| **3. ธนาคารจากภาพ (`bank`)** | Holdout Test (24 ใบ) | Decision Tree (`ML_HW2 Tuned`) | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

![เปรียบเทียบผล Dummy vs KNN vs Decision Tree](outputs/figures/06_compare_knn_vs_dt.png)

### 8.2 ประสิทธิภาพรายคลาสของ KNN หลังปรับค่า

| โจทย์ | คลาส | Precision | Recall | F1-score | Support |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **1. รูปแบบการโอน (`Holdout 24`)** | `ปกติ (40 บ.)` | 0.9000 | 0.9474 | 0.9231 | 19 |
| **1. รูปแบบการโอน (`Holdout 24`)** | `รวบยอด (>40 บ.)` | 0.7500 | 0.6000 | 0.6667 | 5 |
| **2. พฤติกรรมผู้โอน (`4-Fold OOF N=25`)** | `C0 / C1 / C2` | 1.0000 *(ทุกกลุ่ม)* | 1.0000 *(ทุกกลุ่ม)* | 1.0000 *(ทุกกลุ่ม)* | `14 / 4 / 7` |
| **3. ธนาคารจากภาพ (`Holdout 24`)** | `KBank / Krungthai / MAKE / Other / SCB` | 1.0000 *(ทุกกลุ่ม)* | 1.0000 *(ทุกกลุ่ม)* | 1.0000 *(ทุกกลุ่ม)* | `6 / 6 / 4 / 2 / 6` |

![Confusion Matrix รูปแบบการโอน](outputs/figures/06_confusion_matrix_bin.png)
![Confusion Matrix กลุ่มพฤติกรรมผู้โอน](outputs/figures/06_confusion_matrix_behavior.png)
![Confusion Matrix ธนาคารจากภาพ](outputs/figures/06_confusion_matrix_bank.png)

### 8.3 ผลการพยากรณ์ยอดโอนเงินเป็นบาท (`KNeighborsRegressor`)

| ชุดที่ใช้ประเมิน | โมเดล | พารามิเตอร์ | RMSE (บาท) | MAE (บาท) | R² |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Holdout Test (24 ใบ)** | `dummy_mean` | `mean` | 30.7520 | 25.5072 | -0.0639 |
| **Holdout Test (24 ใบ)** | `unscaled_k5` | `k=5, uniform, euclidean (unscaled)` | 20.1990 | 11.6667 | 0.5410 |
| **Holdout Test (24 ใบ)** | `baseline_scaled_k5` | `k=5, uniform, euclidean (scaled)` | **18.9033** | **11.3333** | **0.5980** |
| **Holdout Test (24 ใบ)** | **`tuned_knn`** | `k=5, uniform, euclidean (scaled)` | **18.9033** | **11.3333** | **0.5980** |
| **Chronological 80/20 (24 ใบล่าสุด)** | `dummy_mean` | `mean` | 64.0809 | 43.3333 | -0.2877 |
| **Chronological 80/20 (24 ใบล่าสุด)** | **`tuned_knn`** | `k=5, uniform, euclidean` | **46.9042** | **27.0000** | **0.3101** |

![เทียบยอดโอนจริงกับค่าพยากรณ์ และความคลาดเคลื่อนรายใบ](outputs/figures/06_regression_actual_vs_pred.png)

### 8.4 การทดสอบเพิ่มเติม (เทียบกับ `ML_HW2` Decision Tree)

| โจทย์ | วิธีทดสอบเพิ่มเติม | N | KNN ค่าเริ่มต้น (`k=5`) | KNN ปรับค่า (`ML_HW3`) | Decision Tree (`ML_HW2`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **1. ปกติ vs รวบยอด** | `StratifiedGroupKFold` (5-Fold แยกตามคน) | 116 | 0.8442 / F1 `0.7114` | 0.8513 / F1 `0.7635` | **0.8890** / F1 `0.8114` |
| **1. ปกติ vs รวบยอด** | `Chronological 80/20` (92 แรก -> 24 ล่าสุด) | 24 | 0.7500 / F1 `0.7333` | 0.7917 / F1 `0.7822` | **0.9167** / F1 `0.9161` |
| **2. พฤติกรรมผู้โอน** | `Leave-One-Out CV` (LOOCV) | 25 | 0.7600 / F1 `0.7153` | **0.9200** / F1 `0.8552` (23/25) | 0.8000 / F1 `0.6866` (20/25) |
| **3. ธนาคารจากภาพ** | `StratifiedGroupKFold` (5-Fold แยกตามคน) | 117 | **0.8660** / F1 `0.7704` | 0.8593 / F1 **`0.8019`** | 0.8111 / F1 `0.7038` |
| **3. ธนาคารจากภาพ** | `5-Fold Stratified OOF` (ครบ 117 ใบ) | 117 | — | **0.9316** / F1 **`0.9225`** (109/117) | 0.8889 / F1 `0.8319` (104/117) |
| **3. ธนาคารจากภาพ** | ทดสอบสลิปไม่มี QR (114 มี QR -> 3 ไร้ QR) | 3 | — | **1.0000** (3/3) | **1.0000** (3/3) |

> **ข้อสังเกตจากรายการที่ทายผิดใน 5-Fold OOF (`bank_oof_errors`):** KNN (`k=1`) ทายผิดเพียง **8 ใบ จาก 117 ใบ** (เทียบกับ Decision Tree 13 ใบ) ได้แก่ `MAKE` 3 ใบ (`Slip_No 14, 15, 92`), `SCB` 2 ใบ (`22, 103`), `Other` 2 ใบ (`75` TrueMoney, `78` BBL), และ `KBank` 1 ใบ (`Slip_No=91` ที่ทายว่าเป็น `MAKE` ตรงกับรูปแบบ `Ref_ID` ของแอป MAKE เช่นเดียวกับที่พบใน `ML_HW2`)

---

## 9. อภิปรายผล ข้อจำกัด และแนวทางการเลือกใช้โมเดล

1. **KNN vs Decision Tree ควรเลือกตัวไหนกับงานอะไร:**
   - **กลุ่มพฤติกรรมผู้โอน (`behavior`) -> KNN เด่นกว่าชัด** (4-Fold OOF `100%` vs `88%`, LOOCV `92%` vs `80%`) เพราะป้ายกลุ่มจาก `ML_HW1` เกิดจาก K-Means ซึ่งวัดระยะทางหลังปรับสเกลคล้ายกับหลักการของ KNN
   - **จำแนกธนาคารจากสีภาพ (`bank`) -> KNN เด่นกว่าบนข้อมูลรวม** (5-Fold OOF `93.16%` vs `88.89%`, GroupKFold `85.93%` vs `81.11%`) เพราะหาภาพสลิปที่มีโทนสีใกล้เคียงกันที่สุดโดยตรง
   - **รูปแบบการโอนปกติ vs รวบยอด (`bin`) -> Decision Tree เด่นกว่า** (GroupKFold `88.90%` vs `85.13%`, Chronological `91.67%` vs `79.17%`) เพราะกฎแยกชัดเจนอยู่ที่แค่ 2 ตัวแปร (`expected_due_gap`, `prev_amount`) ขณะที่ KNN นำทุกตัวแปร 14 ตัวมารวมระยะทางเท่ากันหมด
2. **ข้อจำกัดที่พบ:**
   - `k=1` ไวต่อข้อมูลผิดปกติ (Outlier) และธีมมือถือเฉพาะคน หากมีสลิปจำนวนมากขึ้นควรลองขยายช่วง `k` และคัดเฉพาะตัวแปรสำคัญ (Feature Selection) ก่อนวัดระยะทาง
   - กลุ่ม `amount_reg` ช่วงท้ายเทอม (Chronological) มีความผันผวนของยอดโอนรวบยอดสูงกว่า ทำให้ `RMSE` สูงขึ้นจาก `18.90` บ. (สุ่มแบ่ง) เป็น `46.90` บ. (แบ่งตามเวลา) แต่ยังดีกว่า `Dummy Mean` (`64.08` บ.)
3. **แนวทางการประยุกต์ใช้งาน:** สามารถใช้ KNN (`knn_best_bank.pkl`) เป็นตัวช่วยสำรองระบุธนาคารเมื่อ QR Code เสียหาย และใช้ร่วมกับ Decision Tree (`ML_HW2`) ในการแจ้งเตือนเหรัญญิกเมื่อเพื่อนมียอดค้างสูง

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

หรือเปิดไฟล์ [`notebooks/slip_knn_analysis.ipynb`](notebooks/slip_knn_analysis.ipynb) เพื่อดูขั้นตอนการทดลองและผลลัพธ์ทีละเซลล์ได้ทันที

---

## 11. แหล่งข้อมูลอ้างอิง (References)
- **ชุดข้อมูลอ้างอิงต้นแบบ (Reference Datasets):**
  - [Household Electric Power Consumption (Kaggle / UCI Machine Learning Repository)](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set)
  - [Smart Meters in London (Kaggle)](https://www.kaggle.com/datasets/jeanmidev/smart-meters-in-london)
  - **แนวทางการนำมาอ้างอิงและประยุกต์ใช้:** โครงงานนี้นำรูปแบบตารางข้อมูลเชิงเวลา (`Date`, `Time` คู่กับตัวแปรเชิงตัวเลขรายรายการ) รวมถึงลำดับขั้นตอนการเตรียมข้อมูล (จัดการค่าว่าง, คัดเลือกตัวแปร, ปรับสเกลด้วย `StandardScaler` เฉพาะชุด Train, แบ่ง Train/Test), การเทียบกับ `Dummy Baseline`, การจำแนกและพยากรณ์ด้วย `KNN` (`KNeighborsClassifier` / `KNeighborsRegressor`), และการประเมินด้วย `Accuracy`, `F1-score`, `RMSE`, `MAE`, `R²` มาประยุกต์ใช้กับข้อมูลสลิปโอนเงินห้องจริงในไฟล์ `data/slip_transactions.csv`, `data/student_payment_summary.csv` และ `data/slip_image_features.csv`
- **โครงงานก่อนหน้าในชุดเดียวกัน:**
  - [`ML_HW1_Clustering` — ระบบตรวจสอบสลิปเงินห้อง และจัดกลุ่มพฤติกรรมการชำระเงิน](../ML_HW1_Clustering)
  - [`ML_HW2_Classification` — ระบบจำแนกสลิปเงินห้องและพฤติกรรมการจ่ายเงินด้วย Decision Tree](../ML_HW2_Classification)
