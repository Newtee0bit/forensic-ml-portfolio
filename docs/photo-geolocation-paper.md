# Street-Level Photo Geolocation with Frozen CLIP and Spherical Geographic Cells
**Publication-Style Technical Paper & Complete Code Study Guide**
- **Project**: Forensic ML Internship Portfolio — Project 1
- **Dataset**: OpenStreetView-5M (OSV-5M) Subset (CC BY-SA 4.0)
- **Compute**: Google Colab Tesla T4 via `google-colab-cli` (Zero-Local-Dataset Workflow)
- **Code**: `src/geolocation/train_eval.py`

---

## Abstract
Street-level image geolocation requires predicting GPS coordinates from visual cues alone. Directly regressing latitude and longitude suffers from multimodal averaging and wrap-around discontinuity at $\pm 180^\circ$. In this work, we frame geolocation as spherical geographic cell classification using a frozen **CLIP ViT-B/32** image encoder paired with a lightweight **GeoMLP** head trained on only 1% (50,000 images) of OpenStreetView-5M. On 5,000 held-out test images, our 1,000-cell model achieves a **Geoscore of 1,965.91** (5.9× over the majority baseline of 331.70), **Mean Error of 4,101.91 km**, **Median Error of 1,717.84 km**, and **36.86% Country Accuracy** across 225 countries—approaching the full-dataset (4.89M) frozen-CLIP regression reference (2,052) at a fraction of the compute cost (0.22 Colab compute units).

---

## 1. ปัญหาและแนวคิดหลัก (Problem Formulation)
**โจทย์:** กำหนดภาพถ่ายริมถนน 1 ภาพ $I \in \mathbb{R}^{H \times W \times 3}$ ให้ทำนายพิกัด GPS $(\hat{\phi}, \hat{\lambda})$ โดย $\phi \in [-90^\circ, 90^\circ]$ คือ Latitude และ $\lambda \in [-180^\circ, 180^\circ]$ คือ Longitude

- **ทำไมไม่ใช้ Regression ทาย $(\phi, \lambda)$ ตรงๆ?**
  1. *Multimodal Ambiguity:* ภาพที่คล้ายได้หลายภูมิภาคจะถูกเฉลี่ยพิกัดไปตกกลางมหาสมุทร
  2. *Wrap-around Discontinuity:* เส้นแวง $+180^\circ$ กับ $-180^\circ$ อยู่ติดกันจริงแต่ตัวเลขห่างกัน $360^\circ$
- **ทางแก้:** แบ่งผิวโลกเป็น $K$ โซน (**Geo-cells**) ด้วย Spherical k-means บนเวกเตอร์ 3 มิติ แล้วให้โมเดลทำนายความน่าจะเป็นของแต่ละโซนแทน

---

## 2. สูตรคณิตศาสตร์ทั้งหมด (Mathematical Formulation)

### 2.1 แปลง $(\phi, \lambda)$ เป็นเวกเตอร์ 3 มิติบนทรงกลมหนึ่งหน่วย
$$
\mathbf{u}(\phi, \lambda) = [\cos(\phi_r)\cos(\lambda_r),\ \cos(\phi_r)\sin(\lambda_r),\ \sin(\phi_r)]^\top, \quad \|\mathbf{u}\|_2 = 1
$$

### 2.2 Spherical k-means & แปลงศูนย์กลางกลับเป็นพิกัด
$$
\hat{\mathbf{c}}_j = \frac{\mathbf{c}_j}{\|\mathbf{c}_j\|_2}, \qquad
\phi_j = \text{deg}(\arcsin(\hat{c}_{j,z})), \qquad
\lambda_j = \text{deg}(\text{atan2}(\hat{c}_{j,y}, \hat{c}_{j,x}))
$$

### 2.3 Frozen CLIP Embedding (L2-Normalized)
$$
\mathbf{f} = \frac{E_{\text{CLIP}}(I)}{\|E_{\text{CLIP}}(I)\|_2} \in \mathbb{R}^{512}
$$

### 2.4 GeoMLP & Cross-Entropy Loss with Label Smoothing
$$
\mathbf{z} = W_2 \cdot \text{Dropout}\Big(\text{GELU}\big(\text{BatchNorm}(W_1 \mathbf{f} + \mathbf{b}_1)\big)\Big) + \mathbf{b}_2 \in \mathbb{R}^{K}
$$
$$
\mathcal{L} = -\sum_{j=1}^{K} q_j \log \frac{e^{z_j}}{\sum_{m=1}^{K} e^{z_m}}, \qquad
q_j = (1 - \epsilon)\mathbf{1}[j = y] + \frac{\epsilon}{K}
$$

### 2.5 Top-k Probability-Weighted Spherical Averaging
เลือก Top-$k$ โซน ($k=5$) ที่มีระยะห่างจากโซนอันดับ 1 น้อยกว่า $500\text{ km}$ ($\mathcal{N}$) แล้วถ่วงน้ำหนัก:
$$
\hat{\mathbf{u}} = \frac{\sum_{j \in \mathcal{N}} p_j \hat{\mathbf{c}}_j}{\left\|\sum_{j \in \mathcal{N}} p_j \hat{\mathbf{c}}_j\right\|_2}
$$

### 2.6 Evaluation Metrics (มาตรฐานสากลของงาน Geolocation)
1. **Haversine Distance ($R_\oplus = 6371\text{ km}$):**
$$
a = \sin^2\left(\frac{\Delta \phi}{2}\right) + \cos(\phi_1)\cos(\phi_2)\sin^2\left(\frac{\Delta \lambda}{2}\right), \qquad
d_{\text{Hav}} = 2 R_\oplus \arcsin(\sqrt{a})
$$
2. **GeoGuessr-Style Geoscore:**
$$
\text{Geoscore}(d) = 5000 \cdot \exp\left(-\frac{d}{1492.7}\right)
$$

---

## 3. ตารางอธิบายทุกฟังก์ชันและคลาสในโค้ด (Code & Function Reference)

**Table 1: Complete Function-by-Function Breakdown of `train_eval.py`**

| ฟังก์ชัน / คลาส | ที่มา (Source) | ทำหน้าที่อะไร | Input -> Output |
| :--- | :--- | :--- | :--- |
| `hf_hub_download(...)` | `huggingface_hub` (External) | โหลดไฟล์ `csv` / `.zip` จาก Hugging Face ตรงเข้า `/content/` บน Colab | repo + filename -> local file path |
| `download_and_extract(zip_name, split_name)` | เขียนเอง (Custom) | โหลด zip แตกไฟล์รูปลงโฟลเดอร์ชั่วคราว แล้ว **ลบไฟล์ zip ทิ้งทันที** เพื่อประหยัดพื้นที่ | zip name -> โฟลเดอร์รูปใน `/content/` |
| `open_clip.create_model_and_transforms(...)` | `open_clip` (External) | โหลดโมเดล **CLIP ViT-B/32** ที่พรีเทรนบน LAION-2B พร้อมฟังก์ชัน preprocess รูป | model name -> `(model, _, preprocess)` |
| `ImageFolderById` (Class) | เขียนเอง (สืบทอด `torch.utils.data.Dataset`) | อ่านไฟล์ `.jpg` ทีละรูป แปลงเป็น RGB + tensor และส่งชื่อไฟล์ (`id`) คู่กัน | index -> `(img_id, image_tensor)` |
| `extract_split(img_dir, csv_path, ...)` | เขียนเอง (Custom) | รันรูปทั้งหมดผ่าน Frozen CLIP แบบ batch (`@torch.no_grad()`), ทำ L2-norm และจับคู่ `id` กับพิกัดใน CSV | โฟลเดอร์รูป + CSV -> `(feats_np, merged_df)` |
| `shutil.rmtree(RAW_DIR)` | Python Stdlib | ลบโฟลเดอร์รูปดิบทั้งหมดออกจาก `/content/` ทันทีหลังสกัด feature เสร็จ | path -> ลบทิ้ง (Zero-Local-Disk) |
| `to_xyz(lat, lon)` | เขียนเอง (Custom, `numpy`) | แปลงพิกัด `(lat, lon)` เป็นเวกเตอร์ 3 มิติ `(x, y, z)` บนทรงกลมหนึ่งหน่วย | arrays `(N,)` -> array `(N, 3)` |
| `MiniBatchKMeans(...)` | `scikit-learn` (External) | จัดกลุ่มพิกัด 3 มิติเป็น $K$ โซน (500 หรือ 1,000 Geo-cells) แบบประหยัด RAM | `(N, 3)` -> cluster labels `(N,)` + centers `(K, 3)` |
| `GeoMLP` (Class) | เขียนเอง (สืบทอด `nn.Module`) | Neural Network 2 ชั้น (`512 -> 1024 -> K`) มี `BatchNorm1d`, `GELU`, `Dropout` ทายความน่าจะเป็นของแต่ละโซน | `(B, 512)` -> logits `(B, K)` |
| `AdamW` & `CosineAnnealingLR` | `torch.optim` (External) | Optimizer ที่คุม weight decay + ค่อยๆ ลด learning rate ตามเส้นโค้ง cosine ใน 20 epochs | model params -> updated weights |
| `haversine(lat1, lon1, lat2, lon2)` | เขียนเอง (Custom, `numpy`) | คำนวณระยะทางจริงบนผิวโลกเป็นกิโลเมตรระหว่าง 2 พิกัด | 2 pairs of lat/lon -> distance (km) |
| `geoscore(dist_km)` | เขียนเอง (Custom, `numpy`) | แปลงระยะทางผิดพลาด (km) เป็นคะแนน GeoGuessr เต็ม 5,000 | distance (km) -> score `[0, 5000]` |
| `predict_point(probs, k=5, radius_km=500)` | เขียนเอง (Custom, `numpy`) | เลือก Top-5 โซนที่ใกล้ตัวเต็งสุดในรัศมี 500 km แล้วเฉลี่ยเวกเตอร์ศูนย์กลางแบบถ่วงน้ำหนัก | `probs (K,)` -> `(lat, lon, top_cell)` |

---

## 4. ผลการทดลอง กราฟ และตารางเปรียบเทียบ (Experiments & Results)

### Table 2: Ablation & Benchmark Comparison (OSV-5M Test Set)

| Experiment | Train / Test | Geo-cells ($K$) | Regularization | Mean Error (km) $\downarrow$ | Median Error (km) $\downarrow$ | Geoscore (/5000) $\uparrow$ | Country Acc (%) $\uparrow$ |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **Majority Baseline** | 50k / 5k | 1,000 | — | 9,129.38 | — | 331.70 | — |
| **Exp 1 (Baseline MLP)** | 15k / 3k | 500 | Dropout 0.2 | 4,418.16 | 2,104.50 | 1,729.44 | 32.03% |
| **Exp 2 (50k + Reg)** | **50k / 5k** | **1,000** | **Dropout 0.3, LS 0.05, CosineLR** | **4,101.91** | **1,717.84** | **1,965.91** | **36.86%** |
| *OSV-5M Paper (Frozen CLIP)* | 4.89M / 210k | — | Regression head | 2,992.00 | — | 2,052.00 | — |
| *OSV-5M Paper (Best Model)* | 4.89M / 210k | — | Full fine-tune | 1,814.00 | — | 3,361.00 | 68.00% |

### Figure 1: Training Loss Curve (Overfitting Analysis)
![Figure 1: Training Loss Curve](../reports/geolocation/figures/fig1_training_loss.svg)
- **การอ่านกราฟ:** ใน Exp 1 (สีส้ม) `Train Loss` ดิ่งลงไปที่ `0.2955` อย่างรวดเร็ว บ่งชี้ว่าโมเดลเริ่ม **จำ (overfit)** ชุด 15k รูป ส่วนใน Exp 2 (สีเขียว) เมื่อเพิ่มข้อมูล 3.3× + `Dropout(0.3)` + `label_smoothing=0.05` เส้น Loss ลดลงอย่างสมดุลที่ `1.3182` ส่งผลให้คะแนนบน test set ดีขึ้นทุกตัว
- **หมายเหตุที่มาของกราฟ (Provenance note):** ภาพ `fig1_training_loss.svg` แสดงค่าที่ปัดเศษของกราฟสีเขียวเป็น `5.10, 2.71, 1.82, 1.43, 1.32` (ซึ่งใกล้เคียงทั้งค่าที่ระบุในบทความ Exp 2 `1.3182` และ log ของรอบ retrain `geo-1797994469` ที่บันทึกไว้ใน `docs/demo-setup.md`: `5.1039, 2.7145, 1.8218, 1.4305, 1.3211`) เนื่องจากไม่มีไฟล์ raw epoch log ของ Exp 2 ดั้งเดิมอยู่ใน `reports/geolocation/` จึงไม่สามารถยืนยันได้ว่ากราฟชุดนี้ถูกสร้างจาก log รอบใดกันแน่

### Figure 2: Geoscore & Mean Distance Error Comparison
![Figure 2: Benchmark Comparison](../reports/geolocation/figures/fig2_benchmark_comparison.svg)
- **การอ่านกราฟ:** Exp 2 ทำ Geoscore ได้ **1,965.91** (สูงกว่า Baseline 5.9 เท่า และเข้าใกล้ reference 4.89M รูปที่ 2,052) โดยใช้ข้อมูลเพียง 1% และใช้เครดิต Colab เพียง 0.22 compute units

---

## 5. ข้อจำกัดและจริยธรรม (Limitations & Forensic Ethics)
1. **Data Scale:** ใช้ 1% ของ OSV-5M เต็ม จึงยังมีช่องว่างเมื่อเทียบกับโมเดลที่ fine-tune ทั้ง backbone บน 4.89M รูป
2. **Forensic Use:** ผลทำนายพิกัดคือ **เบาะแส (lead)** ให้ผู้เชี่ยวชาญตรวจสอบต่อ ไม่ใช่หลักฐานชี้ขาด
