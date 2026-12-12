# 🌾 PadiScan AI: Rice Leaf Disease Classification with Deep Learning

Final Year Project, Bachelor of Mathematical Sciences, Universiti Sains Malaysia (USM)

An EfficientNetB0 image classifier that diagnoses **5 rice leaf conditions** from real field photos, plus a Streamlit web app for instant diagnosis. The project puts **leakage-safe evaluation** first: near-duplicate photos are grouped so they never appear in both training and test data, and the test set was used only once, for the final result.

**Classes:** Blast · Narrow Brown Spot · Normal Leaf · Sheath Blight · Tungro

## 🏆 Results

| Evaluation | Accuracy | Macro F1 |
|---|---|---|
| **Held-out test set** (483 images, used once) | **93.79%** | **0.935** |
| 5-fold group cross-validation | 92.94% ± 0.79% | 0.926 |

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Blast | 0.906 | 0.975 | 0.939 |
| Narrow Brown Spot | 0.919 | 0.770 | 0.838 |
| Normal Leaf | 0.948 | 0.940 | 0.944 |
| Sheath Blight | 0.940 | 0.982 | 0.960 |
| Tungro | 1.000 | 0.984 | 0.992 |

![Test confusion matrix](results/confusion_matrix_test.png)

The cross-validation result agrees closely with the test result (spread across folds under 1 percentage point), which suggests the 93.79% is reliable and not a lucky split. Narrow Brown Spot is the hardest class: its thin lesions get confused with Blast and Sheath Blight.

## 🔍 Method
1. **Data audit:** catalogued all 3,150 images with MD5 hashes (exact duplicates) and perceptual hashes (near-duplicates), finding 774 near-duplicate pairs.
2. **Group-based split:** near-duplicates were grouped so each group sits entirely in one split. Train 2,167 / Validation 230 / Test 497 images (1,176 / 134 / 270 groups). Earlier split versions were checked with image-embedding similarity, and the split was redesigned (v1 → v3) until train and test were properly separated.
3. **Model:** EfficientNetB0 (ImageNet pre-trained) at 300 × 300 input with flip, rotation, zoom and contrast augmentation and class weights. Training has two stages: first the classifier head with the backbone frozen (lr 1e-3), then the top 60 backbone layers fine-tuned with BatchNorm kept frozen (lr 1e-5).
4. **Validation:** 5-fold `StratifiedGroupKFold` cross-validation on the train and validation data only. In each fold, validation images too similar to a training image (embedding similarity ≥ 0.87) were removed. Then a single final evaluation on the untouched test set.
5. **Why leakage matters:** a naive random split scored 94.4%, but images with a near-identical "twin" in training scored 95.42%, against 92.77% for images without one. Random splitting inflates accuracy, which is why this project uses group-based splits.

> The notebooks use the original project folder layout (`audit/`, `cv_effb0_300/`). Adjust `BASE` at the top of each notebook to your own data location.

## 🖥️ Demo app
`app/app.py` is a Streamlit app (**PadiScan AI**). You upload a leaf photo (or use the camera) and get:
- the predicted disease, with an animated confidence score and warnings for low-confidence or close-call predictions
- a **Grad-CAM** heatmap showing which parts of the leaf drove the decision
- severity, pathogen, symptoms and recommended actions
- **"Not a rice leaf" guard**: photos that are not rice leaves are rejected instead of being given a fake diagnosis
  (leaf-colour check + distance from the model's training features)
- **Ask PadiScan**: an LLM assistant (Groq API) that knows the scan result and answers follow-up questions
  in English or Bahasa Melayu
- **Crop tool**: select one leaf in a busy field photo before analysis
- **Lesion scan**: big photos are checked in overlapping high-resolution tiles so tiny lesions are not lost; one tap zooms into the most suspicious region
- **Sample gallery**: one held-out test image per class to try the app instantly
- **Field scan**: batch analysis of many leaves with an infection summary and CSV export

```bash
pip install -r requirements.txt
streamlit run app/app.py        # run from the repo root
```

**Optional setup**
- *Assistant*: copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and add your Groq API key.
- *"Not a rice leaf" feature check*: build the reference once (uses train/val only, never the test set):
  `python tools/build_ood_reference.py --data-root <folder containing RiceLeafBD/>`
  Without it, the app still runs the leaf-colour check.

**Deploy (Streamlit Community Cloud)**: push this repo to GitHub → share.streamlit.io → *Create app* →
main file `app/app.py`, Python 3.11 → add `GROQ_API_KEY` under *Advanced settings → Secrets*.

## 📁 Repository structure
```
├── notebooks/
│   ├── 01_data_audit_and_leakage_safe_split.ipynb
│   └── 02_training_cv_and_test_evaluation.ipynb
├── app/app.py                         # Streamlit app
├── tools/build_ood_reference.py       # builds the "not a rice leaf" reference
├── .streamlit/                        # theme + secrets template
├── models/bd5_effb0_300_best.keras    # trained EfficientNetB0 model (38 MB)
├── data_splits/                       # train/val/test file lists with group IDs (leakage-safe split v3)
├── results/
│   ├── models/confusion_matrix.png
│   ├── test_classification_report.txt
│   ├── test_predictions.csv           # per-image test predictions
│   └── cv_5fold/                      # per-fold cross-validation metrics
├── requirements.txt
└── README.md
```

## 📊 Dataset
**RiceLeafBD**: field-collected rice leaf images from Dhaka District, Bangladesh, verified by agricultural experts. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The images are not included in this repo; download them and place them in `data/RiceLeafBD/`.

> Islam, M. N., Habib, M. N. H., Hasan, S., & Mojumdar, M. U. (2026). *RiceLeafBD: A Field-Collected Rice Leaf Disease Dataset from Bangladesh.* Mendeley Data, V1. https://doi.org/10.17632/sjkptpgv79.1

## 🛠️ Tech stack
Python · TensorFlow/Keras · EfficientNetB0 · NumPy · pandas · ImageHash · Streamlit · Altair · Groq API (LLM)

## 👤 Author
**Muhammad Alif Fitri**, Mathematical Sciences (Pure Mathematics), Universiti Sains Malaysia
📧 aliffitri2617@gmail.com
