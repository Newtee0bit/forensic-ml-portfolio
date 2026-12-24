# References and Benchmark Summary

Reference bibliography and published baseline verification notes.

Verification labels: **Verified** = read directly from the arXiv metadata, the paper PDF, Crossref, or the official docs page on the access date. **Unchecked** = recalled or taken from a secondary source; confirm before final publication.

---

## 1. Project 1: Photo Geolocation

### 1.1 OpenStreetView-5M (OSV-5M)

- **APA:** Astruc, G., Dufour, N., Siglidis, I., Aronssohn, C., Bouia, N., Fu, S., Loiseau, R., Nguyen, V. N., Raude, C., Vincent, E., Xu, L., Zhou, H., & Landrieu, L. (2024). OpenStreetView-5M: The many roads to global visual geolocation. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*.
- **IEEE:** [1] G. Astruc *et al.*, "OpenStreetView-5M: The many roads to global visual geolocation," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2024. arXiv:2404.18873.
- **URLs:** https://arxiv.org/abs/2404.18873 · code and data: https://github.com/gastruc/osv5m
- **Status:** Verified (arXiv metadata and PDF). Venue "CVPR 2024" is stated on the arXiv listing and in the search results; page numbers are Unchecked and omitted.

```bibtex
@inproceedings{astruc2024osv5m,
  title     = {{OpenStreetView-5M}: The Many Roads to Global Visual Geolocation},
  author    = {Astruc, Guillaume and Dufour, Nicolas and Siglidis, Ioannis and Aronssohn, Constantin and Bouia, Nacim and Fu, Stephanie and Loiseau, Romain and Nguyen, Van Nguyen and Raude, Charles and Vincent, Elliot and Xu, Lintao and Zhou, Hongyu and Landrieu, Loic},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2024},
  eprint    = {2404.18873},
  archivePrefix = {arXiv}
}
```

**Dataset facts (Verified, paper Sec. on Scale/abstract):**
- Over 5.1 million geo-referenced street-view images (Mapillary source, CC-BY-SA), 225 countries and territories.
- Split: 4,894,685 train and 210,122 test images, strict train/test separation. Images 512 px high, about 792 px wide on average.
- Metrics defined in the paper: Haversine distance (km); **Geoscore = 5000 * exp(-delta / 1492.7)**, delta in km; accuracy at country, region, area, city level.

### 1.2 CLIP

- **APA:** Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., Krueger, G., & Sutskever, I. (2021). Learning transferable visual models from natural language supervision. In *Proceedings of the 38th International Conference on Machine Learning (ICML)*, PMLR 139.
- **IEEE:** [2] A. Radford *et al.*, "Learning transferable visual models from natural language supervision," in *Proc. 38th Int. Conf. Mach. Learn. (ICML)*, PMLR 139, 2021. arXiv:2103.00020.
- **URLs:** https://arxiv.org/abs/2103.00020 · https://github.com/openai/CLIP · https://proceedings.mlr.press/v139/radford21a.html
- **Status:** Verified (arXiv metadata, first submitted 2021-02-26). ICML venue and PMLR URL are Unchecked in this session (standard citation, confirm pages 8748-8763 if the format needs them).
- Key facts (Verified, abstract): trained on 400 million (image, text) pairs; zero-shot transfer evaluated on over 30 datasets including geo-localization; matches original ResNet-50 on ImageNet zero-shot.

```bibtex
@inproceedings{radford2021clip,
  title     = {Learning Transferable Visual Models From Natural Language Supervision},
  author    = {Radford, Alec and Kim, Jong Wook and Hallacy, Chris and Ramesh, Aditya and Goh, Gabriel and Agarwal, Sandhini and Sastry, Girish and Askell, Amanda and Mishkin, Pamela and Clark, Jack and Krueger, Gretchen and Sutskever, Ilya},
  booktitle = {Proceedings of the 38th International Conference on Machine Learning (ICML)},
  series    = {Proceedings of Machine Learning Research},
  volume    = {139},
  year      = {2021},
  eprint    = {2103.00020},
  archivePrefix = {arXiv}
}
```

### 1.3 OpenCLIP and LAION-2B

Cite three items: the OpenCLIP scaling paper (models trained on LAION), the LAION-5B dataset paper (LAION-2B-en is its English 2.32B subset), and the software.

**(a) Cherti et al. (2023), OpenCLIP scaling laws**
- **APA:** Cherti, M., Beaumont, R., Wightman, R., Wortsman, M., Ilharco, G., Gordon, C., Schuhmann, C., Schmidt, L., & Jitsev, J. (2023). Reproducible scaling laws for contrastive language-image learning. In *2023 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 2818-2829). https://doi.org/10.1109/CVPR52729.2023.00276
- **IEEE:** [3] M. Cherti *et al.*, "Reproducible scaling laws for contrastive language-image learning," in *Proc. IEEE/CVF CVPR*, 2023, pp. 2818-2829, doi: 10.1109/CVPR52729.2023.00276.
- **URLs:** https://arxiv.org/abs/2212.07143 · https://github.com/mlfoundations/open_clip
- **Status:** Verified (Crossref for DOI, title, authors, pages; arXiv for abstract).

```bibtex
@inproceedings{cherti2023reproducible,
  title     = {Reproducible Scaling Laws for Contrastive Language-Image Learning},
  author    = {Cherti, Mehdi and Beaumont, Romain and Wightman, Ross and Wortsman, Mitchell and Ilharco, Gabriel and Gordon, Cade and Schuhmann, Christoph and Schmidt, Ludwig and Jitsev, Jenia},
  booktitle = {2023 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {2818--2829},
  year      = {2023},
  doi       = {10.1109/CVPR52729.2023.00276}
}
```

**(b) Schuhmann et al. (2022), LAION-5B**
- **APA:** Schuhmann, C., Beaumont, R., Vencu, R., Gordon, C., Wightman, R., Cherti, M., Coombes, T., Katta, A., Mullis, C., Wortsman, M., Schramowski, P., Kundurthy, S., Crowson, K., Schmidt, L., Kaczmarczyk, R., & Jitsev, J. (2022). LAION-5B: An open large-scale dataset for training next generation image-text models. In *Advances in Neural Information Processing Systems (NeurIPS 2022), Datasets and Benchmarks Track*.
- **IEEE:** [4] C. Schuhmann *et al.*, "LAION-5B: An open large-scale dataset for training next generation image-text models," in *Adv. Neural Inf. Process. Syst. (NeurIPS), Datasets and Benchmarks*, 2022. arXiv:2210.08402.
- **URL:** https://arxiv.org/abs/2210.08402
- **Status:** Verified (arXiv metadata). NeurIPS Datasets and Benchmarks venue is Unchecked in this session.
- Key facts (Verified, abstract): 5.85 billion CLIP-filtered image-text pairs, 2.32B with English text. The "LAION-2B" name used in OSV-5M's Table 2 refers to the roughly 2B English subset (LAION-2B-en).

```bibtex
@inproceedings{schuhmann2022laion5b,
  title     = {{LAION-5B}: An Open Large-Scale Dataset for Training Next Generation Image-Text Models},
  author    = {Schuhmann, Christoph and Beaumont, Romain and Vencu, Richard and Gordon, Cade and Wightman, Ross and Cherti, Mehdi and Coombes, Theo and Katta, Aarush and Mullis, Clayton and Wortsman, Mitchell and Schramowski, Patrick and Kundurthy, Srivatsa and Crowson, Katherine and Schmidt, Ludwig and Kaczmarczyk, Robert and Jitsev, Jenia},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS), Datasets and Benchmarks Track},
  year      = {2022},
  eprint    = {2210.08402},
  archivePrefix = {arXiv}
}
```

**(c) Software:** OpenCLIP, https://github.com/mlfoundations/open_clip (Ilharco et al., 2021, Zenodo DOI 10.5281/zenodo.5143773; DOI Unchecked).

**OpenCLIP ViT-B-32 `laion2b_s34b_b79k` (Verified, official `openclip_results.csv`):** 151.28 M params, 14.78 GFLOPs, ImageNet-1k zero-shot top-1 0.6656; average over 38 datasets 0.5694 (OpenAI ViT-B-32: 0.6332 and 0.5245).

---

## 2. Project 2: Lip Reading

### 2.1 GRID corpus

- **APA:** Cooke, M., Barker, J., Cunningham, S., & Shao, X. (2006). An audio-visual corpus for speech perception and automatic speech recognition. *The Journal of the Acoustical Society of America, 120*(5), 2421-2424. https://doi.org/10.1121/1.2229005
- **IEEE:** [5] M. Cooke, J. Barker, S. Cunningham, and X. Shao, "An audio-visual corpus for speech perception and automatic speech recognition," *J. Acoust. Soc. Am.*, vol. 120, no. 5, pp. 2421-2424, 2006, doi: 10.1121/1.2229005.
- **URLs:** https://doi.org/10.1121/1.2229005 · dataset (Zenodo copy): https://zenodo.org/records/3625687 (record ID Unchecked)
- **Status:** Verified (Crossref: authors, journal, vol. 120, pp. 2421-2424).

```bibtex
@article{cooke2006grid,
  title   = {An audio-visual corpus for speech perception and automatic speech recognition},
  author  = {Cooke, Martin and Barker, Jon and Cunningham, Stuart and Shao, Xu},
  journal = {The Journal of the Acoustical Society of America},
  volume  = {120},
  number  = {5},
  pages   = {2421--2424},
  year    = {2006},
  doi     = {10.1121/1.2229005}
}
```

**Dataset facts:**
- 34 speakers x 1,000 sentences = 34,000 sentences, about 28 hours (Verified, LipNet paper Sec. 2).
- Sentence grammar: command, color, preposition, letter, digit, adverb (six words, 51-word vocabulary; Reported by search summary of the JASA paper, Unchecked against the full text).
- Speaker 21 videos are missing; a few others are empty or corrupt, leaving 32,746 usable videos (Verified, LipNet Sec. 4.1). This matches our decision to skip s21.

### 2.2 LipNet

- **APA:** Assael, Y. M., Shillingford, B., Whiteson, S., & de Freitas, N. (2016). *LipNet: End-to-end sentence-level lipreading*. arXiv:1611.01599.
- **IEEE:** [6] Y. M. Assael, B. Shillingford, S. Whiteson, and N. de Freitas, "LipNet: End-to-end sentence-level lipreading," arXiv:1611.01599, 2016.
- **URL:** https://arxiv.org/abs/1611.01599
- **Status:** Verified (arXiv metadata, PDF text). It is an arXiv preprint; a later ICLR 2017 submission exists but acceptance was not checked here, so cite as arXiv.

```bibtex
@misc{assael2016lipnet,
  title         = {{LipNet}: End-to-End Sentence-level Lipreading},
  author        = {Assael, Yannis M. and Shillingford, Brendan and Whiteson, Shimon and de Freitas, Nando},
  year          = {2016},
  eprint        = {1611.01599},
  archivePrefix = {arXiv}
}
```

### 2.3 Connectionist Temporal Classification (CTC)

- **APA:** Graves, A., Fernandez, S., Gomez, F., & Schmidhuber, J. (2006). Connectionist temporal classification: Labelling unsegmented sequence data with recurrent neural networks. In *Proceedings of the 23rd International Conference on Machine Learning (ICML '06)* (pp. 369-376). ACM. https://doi.org/10.1145/1143844.1143891
- **IEEE:** [7] A. Graves, S. Fern\'andez, F. Gomez, and J. Schmidhuber, "Connectionist temporal classification: Labelling unsegmented sequence data with recurrent neural networks," in *Proc. 23rd Int. Conf. Mach. Learn. (ICML)*, 2006, pp. 369-376, doi: 10.1145/1143844.1143891.
- **Status:** Verified (Crossref: first-page title is "Connectionist temporal classification", authors, pages 369-376). The subtitle is Unchecked in Crossref output; it is the standard published title.

```bibtex
@inproceedings{graves2006ctc,
  title     = {Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks},
  author    = {Graves, Alex and Fern{\'a}ndez, Santiago and Gomez, Faustino and Schmidhuber, J{\"u}rgen},
  booktitle = {Proceedings of the 23rd International Conference on Machine Learning (ICML)},
  pages     = {369--376},
  year      = {2006},
  publisher = {ACM},
  doi       = {10.1145/1143844.1143891}
}
```

### 2.4 MediaPipe Face Landmarker

- **Official docs (Verified, page last updated 2026-12-18 UTC per the page):** https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker
  - Outputs 478 3D face landmarks per face (x, y normalized to [0, 1] by image width and height; z scaled like x), 52 blendshape scores, and optional 4x4 transformation matrices.
  - Licence: Apache 2.0 for the code samples on the page.
- **APA (docs):** Google. (2026). *Face landmarker guide* [Documentation]. Google AI Edge. https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker (accessed 2026-12-23).
- **Underlying papers (Verified, arXiv metadata):**
  - Lugaresi, C., Tang, J., Nash, H., McClanahan, C., Uboweja, E., Hays, M., Zhang, F., Chang, C.-L., Yong, M. G., Lee, J., Chang, W.-T., Hua, W., Georg, M., & Grundmann, M. (2019). *MediaPipe: A framework for building perception pipelines*. arXiv:1906.08172. https://arxiv.org/abs/1906.08172
  - Kartynnik, Y., Ablavatski, A., Grishchenko, I., & Grundmann, M. (2019). *Real-time facial surface geometry from monocular video on mobile GPUs*. arXiv:1907.06724. https://arxiv.org/abs/1907.06724
- The docs page does not cite these papers explicitly; linking the Face Landmarker mesh to Kartynnik et al. is an Inference (same group and same 468-point-style mesh topic). Cite the docs page as the primary source and the papers as background.

```bibtex
@misc{google2026facelandmarker,
  title        = {Face Landmarker guide},
  author       = {{Google}},
  howpublished = {Google AI Edge, MediaPipe Solutions},
  year         = {2026},
  url          = {https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker},
  note         = {Accessed 2026-12-23}
}
@misc{lugaresi2019mediapipe,
  title         = {{MediaPipe}: A Framework for Building Perception Pipelines},
  author        = {Lugaresi, Camillo and Tang, Jiuqiang and Nash, Hadon and McClanahan, Chris and Uboweja, Esha and Hays, Michael and Zhang, Fan and Chang, Chuo-Ling and Yong, Ming Guang and Lee, Juhyun and Chang, Wan-Teh and Hua, Wei and Georg, Manfred and Grundmann, Matthias},
  year          = {2019},
  eprint        = {1906.08172},
  archivePrefix = {arXiv}
}
@misc{kartynnik2019facemesh,
  title         = {Real-time Facial Surface Geometry from Monocular Video on Mobile {GPUs}},
  author        = {Kartynnik, Yury and Ablavatski, Artsiom and Grishchenko, Ivan and Grundmann, Matthias},
  year          = {2019},
  eprint        = {1907.06724},
  archivePrefix = {arXiv}
}
```

---

## 3. Benchmark Summary

### 3.1 OSV-5M (Verified, paper Tables 2, 3, 6; Geoscore max 5000, Distance in km)

| System (paper) | Geoscore | Distance (km) | Country acc. % | Region % | Area % | City % |
|---|---:|---:|---:|---:|---:|---:|
| Frozen OpenCLIP ViT-B/32, LAION-2B, coordinate regression (Table 2 row 1 and Table 3 "Reg. Coord."; 88 M params, 22 h training) | 2052 | 2992 | 35.7 | 7.0 | 0.5 | 0.3 |
| Frozen ResNet50, ImageNet-1k (Table 2 row 2) | 1260 | 4171 | 20.8 | 3.0 | 0.2 | 0.1 |
| Classification head, 222 country classes (Table 3) | 2263 | 2981 | 56.3 | - | - | - |
| Hybrid head, 11.0k QuadTree cells (Table 3) | 3036 | 2518 | 60.8 | 36.3 | 9.5 | 5.7 |
| Paper's combined best model (Table 6) | 3361 | 1814 | 68.0 | 39.4 | 10.3 | 5.9 |
| Random baseline (Table 6) | 328 | 8724 | 20.0 | 2.0 | 0.0 | 0.0 |
| Human evaluation (Table 6) | 1009 | 6407 | 48.9 | 12.2 | 3.0 | 0.0 |

Reporting notes:
- The paper's "Distance" column header does not say mean or median in the text we extracted. Treat it as unspecified (Unchecked) before comparing with our mean or median km.
- The paper's 2052 baseline is a **frozen OpenCLIP ViT-B/32 (LAION-2B) with an MLP regressing coordinates, trained on the full 4.89 M training set**. Our model uses a frozen CLIP ViT-B/32 (check in code whether OpenAI or LAION weights), a classification head over k-means geo-cells, and 50,000 training images (about 1%). The two numbers are **not a like-for-like comparison**: head type, backbone weights, training size, and test subset (our 5,000 images vs 210,122) all differ. Phrase as "comparable scale to the paper's frozen-CLIP baseline" and not as "matching the paper".
- Our Majority Baseline (Geoscore 331.7 in the project chart) is close to the paper's Random baseline (328) but is a different baseline definition.

### 3.2 Our measured results (from project files, not re-verified here)

| Run | Train / Test | Cells | Geoscore | Mean km | Median km | Country acc. |
|---|---|---:|---:|---:|---:|---:|
| Exp 1 | 15,000 / 3,000 | 500 | 1729.44 | 4418.16 | 2104.50 | 32.03% |
| Exp 2 | 50,000 / 5,000 | 1000 | 1965.91 | 4101.91 | 1717.84 | 36.86% |

Source files: `reports/geolocation/metrics/exp1_15k.json` and `reports/geolocation/metrics/exp2_50k.json`.

### 3.3 LipNet on GRID (Verified, LipNet paper abstract, Sec. 4.1 and Table 2)

| Split | Method | CER | WER |
|---|---|---:|---:|
| Unseen speakers | LipNet | 6.4% | 11.4% |
| Unseen speakers | Baseline-NoLM | 6.7% | 13.6% |
| Unseen speakers | Baseline-2D | 16.2% | 26.7% |
| Unseen speakers | Baseline-LSTM | 38.4% | 52.8% |
| Unseen speakers | Hearing-impaired lipreader (avg) | - | 47.7% |
| Overlapped speakers | LipNet | 1.9% | 4.8% |
| Overlapped speakers | Baseline-NoLM | 2.0% | 5.6% |
| Overlapped speakers | Baseline-2D | 4.3% | 11.6% |
| Overlapped speakers | Baseline-LSTM | 15.2% | 26.3% |

- Headline claims: **95.2%** sentence-level word accuracy (overlapped speakers); **88.6%** on unseen speakers; hearing-impaired human lipreaders average **52.3%** accuracy (LipNet 1.69x higher); previous word-level state of the art 86.4% (Gergen et al., 2016, cited by LipNet).
- Unseen-speaker split used by LipNet: speakers 1, 2 (male) and 20, 22 (female) held out for evaluation (3,971 videos); remaining 28,775 videos for training. Usable videos: 32,746.
- Caution: LipNet's WER and CER in the table use a language-model-free decoder only for the "NoLM" baseline; the LipNet row's decoding setup should be read in the paper before claiming equivalence with our greedy or beam CTC decoding. Our run uses 6 train and 2 test speakers on a small subset, so expect much weaker numbers. Compare only qualitatively, and always report seen vs unseen speakers separately.

---

## 4. Quick Citation Keys

| Key | Short form | Used for |
|---|---|---|
| astruc2024osv5m | Astruc et al., 2024 | Dataset, Geoscore, baselines |
| radford2021clip | Radford et al., 2021 | Frozen image encoder |
| cherti2023reproducible | Cherti et al., 2023 | OpenCLIP LAION models |
| schuhmann2022laion5b | Schuhmann et al., 2022 | LAION-2B pretraining data |
| cooke2006grid | Cooke et al., 2006 | GRID corpus |
| assael2016lipnet | Assael et al., 2016 | 3D CNN + GRU + CTC reference model |
| graves2006ctc | Graves et al., 2006 | CTC loss |
| google2026facelandmarker | Google, 2026 | Mouth ROI landmarks |

## 5. Open Items

- Confirm in `train_eval.py` whether CLIP weights are OpenAI or LAION-2B before writing the comparison sentence.
- Unchecked items: OSV-5M CVPR page numbers, CLIP PMLR pages, LAION-5B NeurIPS venue, OpenCLIP Zenodo DOI, GRID Zenodo record, whether the OSV-5M "Distance" column is mean or median.
- LipNet architecture details (3 x spatiotemporal conv, 2 x Bi-GRU, CTC) were not extracted in this pass. Note that LipNet uses Bi-GRU, while our project uses BiLSTM; state this difference in the report.
