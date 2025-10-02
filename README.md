# 🩺 PredictDiabetes  
*Early Detection of Diabetes Risk with Machine Learning*

[![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)](https://www.python.org/)  
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit)](https://streamlit.io/)  
[![Scikit-learn](https://img.shields.io/badge/ML-Scikit--learn-F7931E?logo=scikitlearn)](https://scikit-learn.org/stable/)  
[![Status](https://img.shields.io/badge/Status-Completed-success?style=flat)]()  

---

## 📖 Overview  
**PredictDiabetes** is a machine learning project that predicts the likelihood of a person having **diabetes** based on medical and lifestyle factors.  
It integrates an **ML pipeline** (Logistic Regression & RandomForest) into a **Streamlit web app**, making diabetes risk prediction **accessible, fast, and interactive**.  

---

## 📊 Dataset  
The dataset includes health and demographic details:  

- `gender` (Male, Female, Other)  
- `age`  
- `hypertension` (0 = No, 1 = Yes)  
- `heart_disease` (0 = No, 1 = Yes)  
- `smoking_history` (never, current, former, etc.)  
- `bmi`  
- `HbA1c_level`  
- `blood_glucose_level`  
- `diabetes` (Target: 0 = Non-diabetic, 1 = Diabetic)  

---

## ⚙️ Workflow  

1. **Data Preprocessing**  
   - Standard scaling for numeric features  
   - One-hot encoding for categorical features  

2. **Model Training**  
   - Logistic Regression (baseline)  
   - RandomForest Classifier  
   - Metrics evaluation (Accuracy, Precision, Recall, F1, AUC)  

3. **Evaluation & Results**  
   - Confusion Matrix  
   - ROC Curve  
   - Metrics comparison  

4. **Deployment**  
   - Exported best model as `final_model.pkl`  
   - Built a **Streamlit app** for real-time predictions  

---

## 📊 Model Performance  

| Model              | Accuracy | Precision | Recall | F1   | AUC   |
|--------------------|----------|-----------|--------|------|-------|
| Logistic Regression | 0.889    | 0.426     | 0.894  | 0.577| 0.963 |
| RandomForest       | **0.971**| **0.948** | 0.691  | 0.799| **0.964** |

🏆 **Best Model:** RandomForest Classifier  

---

## 🖼️ User Interface  

### 🔹 Prediction Form & Results  
<img src="results/UI_Overview.png" width="800"/>  

---

## 🚀 Getting Started  

### 1️⃣ Clone the Repository  
```bash
git clone https://github.com/your-username/PredictDiabetes.git
cd PredictDiabetes
```

### 2️⃣ Install Dependencies  
```bash
pip install -r requirements.txt
```

### 3️⃣ Run the App  
```bash
cd app
streamlit run app.py
```

### 4️⃣ Open in Browser  
```
http://localhost:8501
```

---

## 📂 Project Structure  

```
05_PredictDiabetes/
├─ app/
│  ├─ model/
│  │  └─ final_model.pkl      # Best trained ML model
│  └─ app.py                  # Streamlit web app
├─ data/
│  └─ diabetes_prediction_dataset.csv
├─ notebook/
│  └─ PredictDiabetes.ipynb   # Full EDA + ML pipeline
├─ results/
│  ├─ confusion_matrix.png
│  ├─ roc_curve.png
│  ├─ example_predictions.csv
│  ├─ metrics.json
│  └─ UI_Overview.png
├─ requirements.txt
└─ .gitignore
```

---

## 🌍 Deployment  

Easily deploy on **Streamlit Cloud**:  
```bash
streamlit run app/app.py
```

👉 Suggested deployment URL:  
**https://predictdiabetes.streamlit.app/**  

---

## ✨ Future Enhancements  
- Add more ML models (XGBoost, LightGBM).  
- Support additional clinical features.  
- Save patient prediction history to database.  
- Multi-language support for broader accessibility.  

---

## 👨‍💻 Author  

**Mubasshir Ahmed**  
*Data Science Enthusiast | ML & AI Learner*  
🔗 [GitHub](https://github.com/mubasshirahmed-3712) | [LinkedIn](https://www.linkedin.com/)  

---
