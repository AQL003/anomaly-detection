# ============================================
# Proyecto: Detección de anomalías – SECOM (semiconductores)
# Autor: Alberto Quesada
# Descripción: Pipeline reproducible con Isolation Forest
# ============================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    roc_auc_score, average_precision_score, precision_recall_curve,
    roc_curve, confusion_matrix, classification_report
)

# -----------------------
# 0) Cargar datos
# -----------------------
# Cambia la ruta a tu archivo descargado de UCI.
CSV_PATH = "./data/uci-secom.csv"

df = pd.read_csv(CSV_PATH)

# Normalizar nombres de columnas
df.columns = [str(c).strip() for c in df.columns]

# Identificar la columna objetivo (algunas versiones usan "Pass/Fail", otras "Class")
target_candidates = [c for c in df.columns if c.lower() in ["pass/fail", "class", "target", "label"]]
assert len(target_candidates) >= 1, "No se encontró columna de etiqueta (Pass/Fail o Class)."
TARGET_COL = target_candidates[-1]

# Mapear etiqueta a 0/1 -> 1 = fail (anomalía), 0 = pass
y_raw = df[TARGET_COL].copy()
if set(np.unique(y_raw)) <= {-1, 1}:
    y = (y_raw == 1).astype(int)
else:
    # por si vienen strings "pass"/"fail"
    mapping = {"pass": 0, "fail": 1, "Pass": 0, "Fail": 1}
    y = y_raw.map(mapping).astype(int)

# Quitar columnas no numéricas irrelevantes (p.ej., "Time")
non_numeric = df.select_dtypes(exclude=[np.number]).columns.tolist()
feature_cols = [c for c in df.columns if c not in ([TARGET_COL] + non_numeric)]
X = df[feature_cols].copy()

print(f"Shape X: {X.shape} | #fails (1): {y.sum()} ({100*y.mean():.2f}%)")

# -----------------------
# 1) Train / Test split
# -----------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# -----------------------
# 2) Pipeline de preprocesamiento
# -----------------------
preproc = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler(with_mean=True, with_std=True))
])

X_train_p = preproc.fit_transform(X_train)
X_test_p  = preproc.transform(X_test)

# -----------------------
# 3) Modelo: Isolation Forest
# -----------------------
# Usamos contaminación ≈ prevalencia de fallas en entrenamiento
contam = max(1e-3, min(0.49, y_train.mean()))
iso = IsolationForest(
    n_estimators=300, max_samples="auto", contamination=contam,
    random_state=42, n_jobs=-1
)
iso.fit(X_train_p)

# decision_function: valores mayores => más "normal"; menores/negativos => más anómalo
# Convertimos a "anomaly_score" = -decision_function (mayor = más anómalo)
score_train = -iso.decision_function(X_train_p)
score_test  = -iso.decision_function(X_test_p)

# -----------------------
# 4) Métricas (no supervisado evaluado con labels)
# -----------------------
roc_auc = roc_auc_score(y_test, score_test)
pr_auc  = average_precision_score(y_test, score_test)

print(f"ROC-AUC: {roc_auc:.3f} | PR-AUC: {pr_auc:.3f}")

# Curva PR y selección de umbral por F1
prec, rec, thr = precision_recall_curve(y_test, score_test)
f1 = 2 * (prec * rec) / (prec + rec + 1e-9)
best_idx = np.argmax(f1)
best_thr = thr[max(0, best_idx-1)] if len(thr) else score_test.mean()

print(f"Umbral óptimo (F1): {best_thr:.4f} | Precisión: {prec[best_idx]:.3f} | Recall: {rec[best_idx]:.3f}")

# Curvas
plt.figure(figsize=(6,5))
plt.plot(rec, prec, label=f"PR (AUC={pr_auc:.3f})")
plt.axvline(rec[best_idx], color="gray", ls="--", alpha=0.6)
plt.axhline(prec[best_idx], color="gray", ls="--", alpha=0.6)
plt.title("Curva Precisión-Recall (clase: Fallo)")
plt.xlabel("Recall")
plt.ylabel("Precisión")
plt.legend()
plt.tight_layout()
plt.show()

fpr, tpr, roc_thr = roc_curve(y_test, score_test)
plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, label=f"ROC (AUC={roc_auc:.3f})")
plt.plot([0,1],[0,1], 'k--', alpha=0.4)
plt.title("Curva ROC (clase: Fallo)")
plt.xlabel("FPR")
plt.ylabel("TPR (Recall)")
plt.legend()
plt.tight_layout()
plt.show()

# -----------------------
# 5) Matriz de confusión al umbral seleccionado
# -----------------------
y_pred = (score_test >= best_thr).astype(int)
cm = confusion_matrix(y_test, y_pred, labels=[0,1])
print("Matriz de confusión [rows=true, cols=pred]:\n", cm)
print("\nReporte:\n", classification_report(y_test, y_pred, digits=3))

# -----------------------
# 6) Top anomalías y señales más asociadas
# -----------------------
# Top-N por score
N = 15
top_idx = np.argsort(-score_test)[:N]
top_anoms = X_test.iloc[top_idx].copy()
top_anoms["score_anomalia"] = score_test[top_idx]
top_anoms["es_fallo_real"] = y_test.iloc[top_idx].values
print("\nTop anomalías (muestra):")
print(top_anoms.head(10))

# Señales más correlacionadas con el score (heurística explicable)
X_test_num = pd.DataFrame(X_test_p, columns=feature_cols, index=X_test.index)
corr = pd.Series(np.corrcoef(X_test_num.T, score_test)[-1, :-1], index=feature_cols)
top_feats = corr.abs().sort_values(ascending=False).head(15)
print("\nSeñales más asociadas (|correlación| con score):")
print(top_feats)

plt.figure(figsize=(7,5))
sns.barplot(x=top_feats.values, y=top_feats.index, orient='h', color='#1f77b4')
plt.title("Top señales asociadas al score de anomalía")
plt.xlabel("|Correlación| con score")
plt.ylabel("Señal")
plt.tight_layout()
plt.show()