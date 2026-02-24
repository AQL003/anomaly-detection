# Anomaly Detection on Semiconductor Test Data (SECOM)
# Detección de Anomalías en Datos de Pruebas de Semiconductores (SECOM)

---

## 🔎 Overview / Resumen

### English
This project applies unsupervised anomaly detection techniques to the SECOM semiconductor manufacturing dataset, using Python and scikit‑learn’s Isolation Forest model.
The objective is to detect rare failure cases in high‑dimensional sensor data, prioritizing high recall, explainability, and robust preprocessing.

### Español
Este proyecto aplica técnicas de detección de anomalías no supervisada al dataset SECOM de manufactura de semiconductores, utilizando Python y el modelo Isolation Forest de scikit‑learn.
El objetivo es identificar fallas raras en datos de sensores de alta dimensión, priorizando alto recall, explicabilidad y preprocesamiento robusto.

---

## 📊 Dataset

- SECOM (UCI Machine Learning Repository): ~1567 registros, ~590 señales por unidad, etiqueta Pass/Fail (−1 = pass, 1 = fail).
- Fuente oficial: https://archive.ics.uci.edu/ml/datasets/SECOM

Este dataset contiene señales ruidosas, valores faltantes y una distribución altamente desbalanceada, típica de procesos reales en manufactura de semiconductores.

---

## 🧠 Methodology / Metodología

### English
1. Median imputation + standard scaling  
2. Isolation Forest for unsupervised anomaly detection  
   - decision_function(): >0 ≈ normal, <0 ≈ anomalous  
   - contamination approximates failure rarity  
3. Metrics:
   - ROC‑AUC  
   - PR‑AUC  
   - Threshold tuning for best F1  
   - Confusion matrix  
   - Top anomaly ranking  
   - Feature correlation for explainability  

### Español
1. Imputación por mediana + estandarización  
2. Isolation Forest para detección no supervisada  
   - decision_function(): >0 ≈ normal, <0 ≈ anómalo  
   - contamination aproxima rareza de fallas  
3. Métricas:
   - ROC‑AUC  
   - PR‑AUC  
   - Selección de umbral óptimo por F1  
   - Matriz de confusión  
   - Ranking de anomalías  
   - Correlación de señales

---

## 📂 Project Structure / Estructura del Proyecto

ANOMALY DETECTION/
├─ data/
│  ├─ secom.data
│  ├─ secom_labels.data
│  ├─ secom.names
│  └─ uci-secom.csv
├─ notebooks/
│  └─ 01_secom_iforest.ipynb
├─ src/
│  ├─ prepare_secom_csv.py
│  └─ train_iforest.py
├─ reports/
│  ├─ figures/
│  └─ secom_iforest_eval.md
├─ README.md
└─ requirements.txt

---

## ▶️ How to Reproduce / Cómo Reproducir

### 1) Environment / Entorno
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt

---

### 2) Convert SECOM raw files to CSV / Convertir archivos SECOM a CSV

python src/prepare_secom_csv.py

Esto genera:
data/uci-secom.csv

---

### 3) Run full pipeline / Ejecutar pipeline completo

python src/train_iforest.py --data ./data/uci-secom.csv --save_figs

Salida:
- reports/secom_iforest_eval.md
- reports/figures/ (pr_curve.png, roc_curve.png, top_signals.png)

---

### 4) Optional Notebook / Notebook opcional
jupyter notebook notebooks/01_secom_iforest.ipynb

---

## 📈 Results / Resultados

El análisis genera:
- ROC‑AUC y PR‑AUC
- Umbral óptimo por F1
- Matriz de confusión
- Ranking de anomalías
- Señales más correlacionadas

Los resultados se guardan automáticamente en la carpeta reports/.

---