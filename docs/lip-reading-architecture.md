# Project 2: Read Lips From Silent Video — Architecture & Math

> สถานะ: **Draft ก่อนรัน Colab** (ยังไม่มีผลเทรน) · โค้ด: `src/lip_reading/train_eval.py`

## Abstract
ระบบรับวิดีโอปากคนพูดแบบ **ไม่มีเสียง** แล้วถอดเป็นข้อความระดับตัวอักษร โดยใช้ **3D CNN** ดึงลักษณะการขยับปาก (spatio-temporal features) → **BiLSTM** อ่านลำดับเฟรมทั้งสองทิศ → **CTC Loss** จัดแนวเฟรมกับตัวอักษรอัตโนมัติ (ไม่ต้องรู้ว่าตัวอักษรไหนตรงเฟรมไหน) ประเมินด้วย **CER/WER** เทียบ **seen speakers** กับ **unseen speakers** เพื่อวัดว่าโมเดลจำหน้าคนหรือเรียนรู้การขยับปากจริง

## 1. Problem Formulation
- Input: ลำดับเฟรมปาก `X ∈ ℝ^(T×50×100)` (grayscale, GRID: T≈75 เฟรม, 25 fps)
- Output: ประโยค `y = (y₁,…,y_L)` ตัวอักษร a-z + เว้นวรรค (27 ตัว) + **blank** ของ CTC = 28 classes
- ข้อมูล: **GRID** (ประโยครูปแบบ command color preposition letter digit adverb) เลือก s1–s8 ข้าม s21 (ไม่มีวิดีโอ)
- **Split แบบแยกคนพูด (speaker-disjoint):** train = s1–s6 (กัน 10% เป็น *val seen*), test = s7–s8 (*unseen*) เหตุผล: ถ้าสุ่มแบ่งตามคลิป คนเดียวกันจะอยู่ทั้ง train และ test → โมเดลจำใบหน้า คะแนนสูงเกินจริง (data leakage)

```mermaid
flowchart LR
    A["GRID zip (1 คนต่อรอบ)"] --> B["MediaPipe Face Landmarker<br/>landmark 61 & 291"]
    B --> C["Crop 100x50 grayscale<br/>ลบวิดีโอดิบทันที"]
    C --> D["3D CNN"]
    D --> E["BiLSTM x2"]
    E --> F["Linear + log-softmax (28)"]
    F --> G["CTC Loss (train)"]
    F --> H["Greedy decode → CER/WER"]
```

## 2. คณิตศาสตร์ทุกสูตร

### 2.1 Mouth crop จาก landmarks 61 และ 291
จุดมุมปากซ้าย `p₆₁=(x₁,y₁)` และขวา `p₂₉₁=(x₂,y₂)` (พิกัด normalized × ขนาดภาพ)
```
center  c = ((x₁+x₂)/2 , (y₁+y₂)/2)
width   w = max(1.6·|x₂ − x₁| , 40)
height  h = w / 2            # อัตราส่วน 2:1 ตรงกับ 100×50
crop = [c − (w/2, h/2) , c + (w/2, h/2)]  →  resize 100×50 → grayscale
```
ทำไม 1.6×: ให้เห็นริมฝีปาก ฟัน และลิ้นเล็กน้อย ไม่ใช่แค่มุมปาก

### 2.2 3D Convolution
ให้ input volume `x[c, t, i, j]` (channel, time, height, width) และ kernel `W[o, c, a, b, d]` ขนาด (3,5,5):
```
y[o,t,i,j] = b[o] + Σ_c Σ_{a=0}^{2} Σ_{b=0}^{4} Σ_{d=0}^{4}  W[o,c,a,b,d] · x[c, t+a−1, i+b−2, j+d−2]
```
- มิติ `a` เลื่อนตาม **เวลา** → จับการเคลื่อนไหว (ปากเปิด→ปิด) ซึ่ง 2D Conv จับไม่ได้
- `padding=(1,2,2)` ทำให้ T, H, W ไม่เปลี่ยนก่อน pooling → คงจำนวนเฟรมไว้ให้ CTC
- Layer: `Conv3d(1→32)` → BatchNorm → ReLU → `MaxPool3d(1,2,2)` → `Conv3d(32→64)` → BN → ReLU → MaxPool(1,2,2) → `AdaptiveAvgPool3d(None,4,8)`
- Shape: `(B,1,T,50,100) → (B,32,T,25,50) → (B,64,T,12,25) → (B,64,T,4,8)` → flatten ต่อเฟรม = **2048** features
- **Pooling ไม่ย่อแกนเวลา (kernel 1 บนแกน T)** เพราะ CTC ต้องการ `T ≥ L` (เฟรมมากกว่าตัวอักษร: ~75 vs ~30)
- **BatchNorm3d:** `x̂ = (x − μ_B)/√(σ²_B + ε)`, `y = γx̂ + β` ทำให้เทรนนิ่งและเร็วขึ้น · **ReLU:** `max(0,x)`

### 2.3 Bidirectional LSTM
LSTM ต่อ 1 เวลา t (σ = sigmoid, ⊙ = element-wise):
```
i_t = σ(W_i x_t + U_i h_{t−1} + b_i)     input gate
f_t = σ(W_f x_t + U_f h_{t−1} + b_f)     forget gate
o_t = σ(W_o x_t + U_o h_{t−1} + b_o)     output gate
g_t = tanh(W_g x_t + U_g h_{t−1} + b_g)  candidate
c_t = f_t ⊙ c_{t−1} + i_t ⊙ g_t          cell state
h_t = o_t ⊙ tanh(c_t)                    hidden state
```
**Bidirectional:** รันซ้ายไปขวาได้ `h→_t` และขวาไปซ้ายได้ `h←_t` แล้วต่อกัน `h_t = [h→_t ; h←_t] ∈ ℝ^512` (hidden 256×2)
เหตุผล: การอ่านปากต้องมองบริบททั้งก่อนและหลัง (ตัวอักษรเดียวกัน ปากเหมือนกัน เช่น `p/b/m` ต้องดูเสียงรอบข้างช่วยตัดสิน) ใช้ 2 ชั้น + dropout 0.3

### 2.4 Output layer
```
z_t = W_o h_t + b_o ∈ ℝ^28
P(k | X, t) = softmax(z_t)_k = exp(z_{t,k}) / Σ_j exp(z_{t,j})
```
โค้ดเก็บเป็น `log_softmax` เพราะ `nn.CTCLoss` รับ log-probabilities

### 2.5 CTC Loss (Connectionist Temporal Classification; Graves et al., 2006)
ปัญหา: มี T เฟรม แต่ label ยาว L และไม่รู้ alignment. CTC นิยาม mapping `B` ที่ **ยุบตัวอักษรซ้ำติดกัน แล้วลบ blank** เช่น `B(h-ee-l-ll-o) = "hello"` (`-` = blank)
```
π = (π₁,…,π_T)        path ของ class ต่อเฟรม
P(π | X) = Π_{t=1}^{T} P(π_t | X, t)
P(y | X) = Σ_{π : B(π) = y} P(π | X)      # รวมทุก path ที่ยุบแล้วได้ y
L_CTC = − log P(y | X)
```
- จำนวน path มหาศาล จึงคำนวณด้วย **Forward algorithm** (dynamic programming) บน label ที่แทรก blank `y' = (-,y₁,-,y₂,…,y_L,-)` ความยาว `2L+1`:
```
α_t(s) = ( α_{t−1}(s) + α_{t−1}(s−1) [+ α_{t−1}(s−2) ถ้า y'_s ≠ blank และ y'_s ≠ y'_{s−2}] ) · P(y'_s | X, t)
P(y | X) = α_T(2L+1) + α_T(2L)
```
- `zero_infinity=True` ตัด loss ที่เป็น ∞ (กรณี T < L) ไม่ให้ทำ gradient พัง
- ข้อดี: ไม่ต้อง label ระดับเฟรม ใช้ได้กับไฟล์ `.align` ที่เราแปลงเป็นประโยคอย่างเดียว

### 2.6 Greedy decoding
```
π*_t = argmax_k P(k | X, t)      ทุกเฟรม
ŷ = B(π*)                         ยุบตัวซ้ำ + ลบ blank
```
เร็วและง่าย แต่ไม่ได้การันตี path รวมที่ดีที่สุด (Beam search + language model จะดีกว่า → Future Work)

### 2.7 CER และ WER
ใช้ **Levenshtein edit distance** (จำนวน substitution S, deletion D, insertion I ขั้นต่ำ):
```
CER = (S_c + D_c + I_c) / N_c      N_c = จำนวนตัวอักษรใน reference
WER = (S_w + D_w + I_w) / N_w      N_w = จำนวนคำใน reference
```
คำนวณด้วย `jiwer.cer / jiwer.wer` (รวมทั้ง split) · ค่ายิ่งต่ำยิ่งดี และเกิน 100% ได้ (insertion เยอะ)
**Generalization gap** = `CER_unseen − CER_seen` ยิ่งกว้าง = โมเดลพึ่งหน้าคนที่เคยเห็น

### 2.8 Hyperparameters
| Parameter | ค่า | เหตุผล |
| :--- | :---: | :--- |
| Clips / speaker | 300 | ประหยัดเวลา T4 + disk (เพิ่มเป็น `None` = ~1000 ได้) |
| Epochs / Batch / LR | 25 / 16 / 3e-4 | AdamW + weight decay 1e-4 + Cosine annealing |
| Gradient clip | 1.0 | กัน gradient ระเบิดใน LSTM |
| Detect every | 5 เฟรม | MediaPipe ช้า; ปากขยับช้ากว่าแล้ว reuse box |

## 3. Table 1: Code & Function Reference (`train_eval.py`)

| # | Function / Class | Source | Purpose | Input → Output |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `download(url, dst)` | เขียนเอง (`urllib`) | โหลดไฟล์แบบ stream และ print ทุก 50 MB เพื่อไม่ให้ `colab-cli` timeout จากการเงียบ | URL, path → ไฟล์บนดิสก์ |
| 2 | `download_any(urls, dst)` | เขียนเอง | ลองหลาย mirror (Zenodo → Sheffield) จนกว่าจะสำเร็จ | list URL, path → ไฟล์ หรือ `RuntimeError` |
| 3 | `fetch_speaker(spk)` | เขียนเอง + `zipfile`/`tarfile` | โหลดและแตกวิดีโอ+alignment ของ 1 คนลง `/content/grid_raw` แล้วลบ archive | `"s1"` → (video_dir, align_dir) |
| 4 | `make_detector()` | **MediaPipe Tasks** `FaceLandmarker` | โหลดโมเดล `face_landmarker.task` และสร้าง detector | — → `FaceLandmarker` |
| 5 | `read_align(path)` | เขียนเอง (รูปแบบ GRID) | อ่าน `.align` ตัด `sil`/`sp` เป็นประโยคตัวพิมพ์เล็ก | path → `"bin blue at f two now"` |
| 6 | `extract_mouth_frames(video, detector)` | **OpenCV** + MediaPipe + สูตร 2.1 | อ่านเฟรม หา landmark 61/291 ตัดปาก resize 100×50 grayscale | path, detector → `uint8 (T,50,100)` หรือ `None` |
| 7 | `build_speaker(spk, detector)` | เขียนเอง | วน pipeline ต่อคน: โหลด → crop → **ลบวิดีโอดิบทันที** → เก็บใน RAM | `"s1"`, detector → list ของ `{id, frames, text}` |
| 8 | `encode_text(text)` | เขียนเอง | แปลงตัวอักษรเป็น index (blank=0, space=1, a=2…) | `"bin"` → `[3,10,15]` |
| 9 | `LipDataset` (`__len__`, `__getitem__`) | `torch.utils.data.Dataset` | normalize pixel เป็น `[-1,1]` เติมมิติ channel | idx → `x (1,T,50,100)`, `y (L,)`, text |
| 10 | `collate_fn(batch)` | เขียนเอง | pad วิดีโอด้วย 0 ให้ยาวเท่ากันใน batch, ต่อ label เป็นเวกเตอร์เดียวตามที่ `CTCLoss` ต้องการ | list ของตัวอย่าง → `x_pad, x_lens, y_cat, y_lens, texts` |
| 11 | `LipReader.__init__` | `torch.nn` (Conv3d, BatchNorm3d, LSTM, Linear) | ประกอบ 3D CNN + 2-layer BiLSTM + Linear (สูตร 2.2–2.4) | — → โมเดล (พารามิเตอร์) |
| 12 | `LipReader.forward(x)` | `torch.nn` | CNN → permute เป็น (B,T,C) → flatten → BiLSTM → log-softmax | `(B,1,T,50,100)` → `(B,T,28)` log-prob |
| 13 | `train(model, dl, epochs)` | `nn.CTCLoss`, AdamW, CosineAnnealingLR | ลูปเทรน, grad clip, log ทุก 40 batch (`flush=True`) | model, DataLoader, int → list ของ loss/epoch |
| 14 | `greedy_decode(logp)` | เขียนเอง (สูตร 2.6) | argmax → ยุบตัวซ้ำ → ลบ blank | `(T,28)` → string |
| 15 | `evaluate(model, dl, name)` | **jiwer** (`cer`, `wer`) | ถอดรหัสทั้ง split และคำนวณ CER/WER (สูตร 2.7) พร้อมพิมพ์ตัวอย่าง GT vs PR | model, DataLoader, ชื่อ → `{n_clips, CER, WER}` |
| 16 | `main()` | เขียนเอง | ควบคุมทั้งหมด: โหลด s1–s8 → split → เทรน → ประเมิน seen/unseen → print `FINAL_METRICS_JSON` | — → `lip_reader.pt`, `metrics.json`, JSON ใน stdout |

## 4. Figures & Tables ที่จะใส่หลังรันจริง (Placeholder)
- **Figure 1:** CTC Training loss per epoch (line)
- **Figure 2:** CER/WER เทียบ seen vs unseen (grouped bar)
- **Table 2:** ผล CER/WER + generalization gap; ตัวอย่าง GT vs Prediction
- **Table 3 (Ablation ถ้ามีเวลา):** 300 vs 1000 clips/speaker

## 5. ข้อจำกัดและความเสี่ยง
- GRID มีคำศัพท์ปิด (51 คำ) และฉากหน้าตรงในห้องแล็บ → ผลไม่ครอบคลุม lip reading ใน real world
- ไม่มี language model / beam search → WER สูงกว่า LipNet (Assael et al., 2016) ที่ใช้ 33k clips ทั้ง 33 speakers
- Speaker แค่ 2 คนใน test → ความแปรปรวนสูง ตีความ CER unseen อย่างระมัดระวัง
- URL ดาวน์โหลด GRID (Zenodo/Sheffield) ยังไม่ได้ทดสอบจริงบน Colab; ถ้าโครงสร้าง zip ต่างไป ให้ปรับ `fetch_speaker`
- จริยธรรม: lip reading เป็นเทคโนโลยี surveillance ได้; ใช้กับข้อมูล consented เท่านั้น

## 6. อ้างอิง (ดูรายละเอียดเต็มใน `docs/references.md`)
- Cooke et al. (2006), GRID audio-visual corpus, JASA 120(5)
- Assael et al. (2016), LipNet: End-to-End Sentence-level Lipreading, arXiv:1611.01599
- Graves et al. (2006), Connectionist Temporal Classification, ICML