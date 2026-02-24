#!/usr/bin/env python3
"""
Convierte los archivos originales de UCI SECOM (secom.data + secom_labels.data)
en un único CSV: data/uci-secom.csv

- Genera nombres genéricos: feature_0 ... feature_589
- Une la etiqueta como columna 'Pass/Fail' (1=fail, -1=pass)
- Conserva 'Time' si existe en labels (algunas versiones traen timestamp)
"""

from pathlib import Path
import pandas as pd
import numpy as np

DATA_DIR = Path("data")
DATA_FILE = DATA_DIR / "secom.data"
LABELS_FILE = DATA_DIR / "secom_labels.data"
OUT_CSV = DATA_DIR / "uci-secom.csv"

def main():
    # 1) Cargar features
    # Los valores faltantes vienen como "NaN" separados por espacios.
    X = pd.read_csv(
        DATA_FILE,
        delim_whitespace=True,
        header=None,
        na_values=["NaN", "nan", "NA"]
    )
    n_features = X.shape[1]
    X.columns = [f"feature_{i}" for i in range(n_features)]

    # 2) Cargar labels (+ posible timestamp)
    # Formato típico: <label> <timestamp>  (label en {-1, 1})
    ydf = pd.read_csv(
        LABELS_FILE,
        delim_whitespace=True,
        header=None
    )
    # Manejar si vienen 1 o 2 columnas (algunas copias traen solo label)
    if ydf.shape[1] == 2:
        ydf.columns = ["Pass/Fail", "Time"]
    else:
        ydf.columns = ["Pass/Fail"]

    # 3) Unir por índice (mismo orden)
    df = pd.concat([X, ydf], axis=1)

    # 4) Guardar CSV final
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"✔ CSV generado: {OUT_CSV} | shape={df.shape}")

if __name__ == "__main__":
    main()