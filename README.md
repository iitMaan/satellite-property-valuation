# 🏡 Satellite Imagery-Based Property Valuation
### Multimodal Machine Learning | Computer Vision | Regression

Predicting residential property prices by combining **structured housing attributes and satellite imagery** to capture both property-level characteristics and neighborhood-level environmental context.

---

## 📌 Project Overview

Traditional property valuation models rely primarily on structured features such as living area, number of bedrooms, property grade, and location. However, neighborhood characteristics like greenery, road infrastructure, urban density, and waterfront proximity are difficult to represent numerically.

This project explores whether satellite imagery can improve residential property price prediction by introducing additional visual context through **multimodal machine learning**.

The pipeline combines structured housing data with visual embeddings extracted using a pretrained ResNet-18 model. Multiple fusion strategies were evaluated against a strong tabular baseline, with an emphasis on predictive performance, explainability, and computational efficiency.

## 🎯 Objectives

- Develop a strong tabular baseline for property price prediction.
- Acquire satellite images programmatically using geographic coordinates.
- Extract visual features using a pretrained CNN.
- Experiment with multimodal fusion architectures.
- Compare tabular and multimodal models using RMSE and R².
- Apply Grad-CAM to interpret visual feature extraction.

---

## 📂 Dataset Description

**Source:** King County House Sales Dataset

The dataset contains residential property sales information, including:

| Feature Category | Key Attributes |
|---|---|
| Property Characteristics | Bedrooms, bathrooms, sqft_living, sqft_lot |
| Quality | Grade, condition, view |
| Location | Latitude, longitude, waterfront |
| Target | Property sale price |

**Satellite Imagery:**
- Images acquired using latitude and longitude coordinates through the Mapbox API.
- Captures neighborhood-level characteristics such as greenery, road networks, urban density, and proximity to water bodies.
- Images represent the surrounding environment rather than individual building details.

---

## ⚙️ Methodology

### 1. Exploratory Data Analysis
- Analyzed price distributions, feature correlations, and outliers.
- Investigated geographical patterns in property valuations.
- Identified important predictors such as living area, grade, and waterfront status.

### 2. Tabular Baseline Modeling
Evaluated multiple regression algorithms:
- Linear Regression
- Ridge Regression
- Random Forest Regressor

Random Forest emerged as the strongest tabular baseline.

### 3. Satellite Image Acquisition
- Retrieved satellite images programmatically using geographic coordinates.
- Stored images locally and validated their availability.
- Prepared images for CNN-based feature extraction.

### 4. CNN-Based Feature Extraction
- Used pretrained **ResNet-18** as a feature extractor.
- Removed the final classification layer.
- Generated **512-dimensional embeddings** for individual satellite images.
- Used transfer learning on a CPU-only system.

### 5. Multimodal Fusion
Evaluated three approaches to combine tabular and visual representations:

1. Random Forest + raw CNN embeddings.
2. MLP + raw CNN embeddings.
3. PCA-reduced features + Ridge Regression.

### 6. Explainability with Grad-CAM
Applied Grad-CAM to visualize image regions influencing CNN feature extraction, identifying activations around water bodies, green spaces, and road infrastructure.

---

## 📊 Model Performance

| Model | RMSE | R² |
|---|---:|---:|
| **Tabular Random Forest** | **125,838** | **0.87** |
| Random Forest + CNN Embeddings | 159,758 | 0.78 |
| PCA + Ridge (Multimodal) | 170,288 | 0.74 |

<text-placeholder />

**Final Model Selected:** Tabular Random Forest Regressor.

Despite incorporating additional visual information, the multimodal architectures did not outperform the tabular baseline. The final prediction file was therefore generated using the tabular-only model.

---

## 🧠 Explainability and Visual Insights

Grad-CAM visualizations revealed that the CNN captured meaningful environmental features from satellite imagery:

- **Water bodies:** Visual proximity to lakes and rivers.
- **Green cover:** Vegetation and surrounding green spaces.
- **Infrastructure:** Road networks and neighborhood layouts.

These observations provided qualitative evidence that satellite imagery contains useful neighborhood-level information, even though its integration did not improve numerical prediction performance.

<!-- Add actual project-generated Grad-CAM images here -->
<!-- ![Grad-CAM Visualizations](assets/gradcam_results.png) -->

---

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy, GeoPandas |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Deep Learning | PyTorch, ResNet-18 |
| Image Processing | PIL |
| Explainability | Grad-CAM |
| Image Acquisition | Mapbox API |

---

## 📁 Project Structure

```text
satellite-property-valuation/
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── images/
│   └── image_embeddings.npy
│
├── notebooks/
│   ├── eda.ipynb
│   ├── preprocessing.ipynb
│   └── model_training.ipynb
│
├── src/
│   └── data_fetcher.py
│
├── predictions.csv
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

**1. Clone the repository**

```bash
git clone <repository-url>
cd satellite-property-valuation
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Configure Mapbox API credentials**

Set up your Mapbox access token before executing the satellite image acquisition pipeline. Keep credentials outside version control.

**4. Run the notebooks**

Execute the notebooks in the following order:

1. `eda.ipynb`
2. `preprocessing.ipynb`
3. `model_training.ipynb`

The final predictions are saved in `predictions.csv`.

---

## 💡 Key Learnings

- Strong tabular features can outperform naive multimodal fusion.
- High-dimensional visual embeddings require careful integration and regularization.
- Pretrained CNN representations may not always align with domain-specific prediction tasks.
- Explainability can provide valuable insights even when predictive performance does not improve.
- Model complexity should be justified through empirical improvements.

---

## 👨‍💻 Author

**Manan Loomba**  
B.Tech, Chemical Engineering | IIT Roorkee

[GitHub](https://github.com/iitMaan) · [Portfolio](https://manan-loomba.vercel.app/)