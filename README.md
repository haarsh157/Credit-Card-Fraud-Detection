# 💳 Credit Card Fraud Detection using Logistic Regression & Autoencoder

This project focuses on detecting fraudulent credit card transactions using both a **Supervised Machine Learning model (Logistic Regression)** and an **Unsupervised Deep Learning model (Autoencoder)**.

Credit card fraud is extremely rare (<0.2% of all transactions), making the dataset **highly imbalanced**. Traditional accuracy metrics fail in such cases, so anomaly detection works better.  
The goal of this project is to compare a baseline supervised model vs an anomaly detection approach.

---

## Project Overview

Credit card fraud detection is a classic anomaly detection challenge due to extreme class imbalance and subtle fraud patterns.  
This project focuses on:

- Building a robust preprocessing and feature engineering pipeline  
- Using multiple feature selection techniques  
- Training and evaluating several machine learning models  
- Optimizing for high recall and precision-recall AUC  
- Interpreting data behavior through PCA and visualization

---

## 📊 Dataset

Dataset used: [**Kaggle – Credit Card Fraud Detection**](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)  
It contains:
- **284,807 transactions**
- **492 fraud cases (~0.172%)**
- Features are **PCA-transformed** for privacy reasons

Class distribution is extremely imbalanced.

---

## 🧠 Models Used

### 1️⃣ Logistic Regression (Supervised)
- Used as a baseline classifier
- Trained on labeled fraud/non-fraud data
- Works well in accuracy (due to class imbalance)
- Fails to catch many fraud transactions (high false negatives)

### 2️⃣ Autoencoder (Unsupervised)
- A deep neural network trained **only on normal transactions**
- Learns compressed representation of normal patterns
- Fraud transactions have **high reconstruction error**
- Performs better on imbalance and unknown fraud patterns
- Does not require fraud labels for training

---

## 🚀 Workflow

### 1. Exploratory Data Analysis (EDA)
- Checked missing values
- Visualized class distribution
- Correlation analysis
- Feature understanding (PCA components)

### 2. Data Preprocessing
- Standard scaling
- Train–test split
- Handling imbalance
- Reconstruction error thresholds

### 3. Model Training
- Logistic Regression classifier
- Autoencoder built with TensorFlow/Keras
- Loss: MSE reconstruction loss

### 4. Evaluation Metrics
Used metrics suitable for imbalanced data:
- Precision / Recall
- F1-Score
- ROC-AUC
- Confusion matrix
- Reconstruction error threshold

Accuracy is not the right metric due to imbalance.

---

## 🏁 Results (Summary)

| Model                | Performance |
|----------------------|-------------|
| Logistic Regression  | High accuracy but poor fraud detection (many false negatives) |
| Autoencoder          | Better fraud detection due to anomaly-based learning |

**Conclusion:**  
Even though Logistic Regression reports higher accuracy, the **Autoencoder is better suited** for real-world fraud detection scenarios where fraud cases are rare and evolving.

---

## Feature engineering
* PCA / Chi-Square / RFE selections
* Class-weight adjustments
* Threshold tuning
* Full results, graphs, and analyses are available in the notebook.

## Future Improvements
* Integration of Gradient Boosting models (XGBoost / LightGBM)
* Autoencoder-based anomaly detection
* Hybrid supervised–unsupervised pipelines
* Deployment-ready API using FastAPI or Streamlit

## 🛠️ Tech Stack

- Python
- NumPy, Pandas
- Scikit-Learn
- TensorFlow / Keras
- Matplotlib / Seaborn
- Jupyter Notebook

---