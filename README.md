# 🐾 Multi-Modal Animal Species Classification (Dual-Branch CNN + MLP)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras%20Functional%20API-FF6F00?logo=tensorflow&logoColor=white)
![Task](https://img.shields.io/badge/Deep%20Learning-Multi--Modal%20Classification-brightgreen)

A custom **Dual-Branch Deep Learning architecture** built with the TensorFlow/Keras Functional API to classify **30 animal species** by fusing spatial visual features from RGB images with tabular binary visual attributes.

---

## 📌 Project Overview

Fine-grained visual classification under small-sample constraints benefits significantly from multi-modal context. Rather than relying solely on pixel data, this architecture processes image tensors and structured attribute vectors through two dedicated neural branches before merging their latent representations for multi-class prediction ($C = 30$).

### Key Highlights
* **Multi-Modal Feature Fusion:** Combines a Convolutional Neural Network (CNN) for spatial feature extraction with a Multi-Layer Perceptron (MLP) for binary attribute processing.
* **Gradient-Preserving Preprocessing:** Retains binary visual attributes in $\{0, 1\}^{312}$ without artificial scaling down, preventing gradient suppression relative to normalized image tensors during backpropagation.
* **Rigorous Validation Protocol:** Evaluates generalization using **5-Fold Stratified Cross-Validation**, re-initializing weights and deterministic random seeds independently on each fold.

---

## 📂 Repository Structure

```text
Multimodal-Animal-Classification/
├── Multimodal_Animal_Classification.ipynb    # Main Jupyter/Colab notebook with saved outputs
├── requirements.txt                          # Python dependencies
└── README.md                                 # Project documentation
```

*(Note: The original university dataset endpoint `input_data.zip` used during the exam run was subsequently updated by the course instructor for later sessions; all original execution outputs and cross-validation metrics remain preserved inside the notebook.)*

---

## 🛠️ Methodology & Architecture

### 1. Data Preprocessing & Reproducibility
* **Images ($X_{\text{img}}$):** Normalized from $[0, 255]$ to $[0, 1]$ and resized from $224 \times 224 \times 3$ to $112 \times 112 \times 3$ to balance spatial detail and CPU training efficiency.
* **Visual Attributes ($X_{\text{attr}}$):** Preserved as 312-dimensional binary vectors ($\{0, 1\}^{312}$).
* **Targets ($Y$):** Converted from 1-indexed labels to 0-indexed integers ($0$–$29$) and one-hot encoded across $C = 30$ species.
* **Stratified Sampling:** Uses a stratified subset ($N = 150$) preserving exact class balance across all 30 species to meet strict execution-time constraints.

### 2. Dual-Branch Neural Network (`DualBranch_CNN_MLP`)
Built via the Keras Functional API with `HeNormal` initialization on hidden `ReLU` layers, $L_2$ weight regularization ($\lambda = 0.001$), and `Dropout(0.3)`:
* **Branch A (Image CNN):**
  * On-the-fly data augmentation (`RandomFlip("horizontal")`, `RandomRotation(0.1)`)
  * Two convolutional blocks: `Conv2D(32, 3x3)` $\rightarrow$ `MaxPooling2D(2x2)` $\rightarrow$ `Conv2D(64, 3x3)` $\rightarrow$ `MaxPooling2D(2x2)`
  * `Flatten` $\rightarrow$ Dense projection layer (`128` units, `ReLU`, $L_2$, `Dropout`)
* **Branch B (Tabular Attribute MLP):**
  * Dense projection layer (`64` units, `ReLU`, $L_2$, `Dropout`) over the 312 binary attributes
* **Fusion & Classification Head:**
  * `Concatenate` layer merging image ($128$-d) and attribute ($64$-d) embeddings
  * Output `Dense(30, activation="softmax")` initialized with `GlorotUniform`

### 3. Training & Evaluation
* **Loss & Optimizer:** Trained with `categorical_crossentropy` and `Adam` ($\text{lr} = 0.0006$).
* **Cross-Validation:** Evaluated via **5-Fold Stratified Cross-Validation** (`batch_size = 32`, `epochs = 10`), tracking out-of-fold **Accuracy** and **Macro-averaged $F_1$ Score** (mean $\pm$ std across folds).

---

## 🚀 How to Run

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Ale09Mont30/Multimodal-Animal-Classification.git](https://github.com/Ale09Mont30/Multimodal-Animal-Classification.git)
   cd Multimodal-Animal-Classification
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Inspect or run the notebook:**
   Open `Multimodal_Animal_Classification.ipynb` in Jupyter Notebook, VS Code, or Google Colab to inspect the saved outputs or run the pipeline with a compatible `(X_img, X_attr, Y)` dataset.

---

## 👤 Author

**Alessandro Montini**  
GitHub: [@Ale09Mont30](https://github.com/Ale09Mont30)
