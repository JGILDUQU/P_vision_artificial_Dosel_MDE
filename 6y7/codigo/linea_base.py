"""
Etapa 6. Línea base: NDVI + Otsu

Calcula NDVI por recorte, umbral de Otsu sobre entrenamiento,
evalúa en validación y prueba (puntos), y separa recortes con pasto.
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    jaccard_score,
    cohen_kappa_score,
    confusion_matrix,
)
from skimage.filters import threshold_otsu
from tqdm import tqdm

# ─── Rutas ──────────────────────────────────────────────────────────────
import os

# Permitir sobrescribir la ruta base con variable de entorno
BASE_ENV = os.environ.get("PROYECTO_DATOS")
if BASE_ENV:
    BASE = Path(BASE_ENV)
else:
    # Fallback: carpeta extraída del zip
    BASE = Path(__file__).resolve().parent.parent.parent / "Proyecto_Dosel_VC-20261211T214056Z-1-002" / "Proyecto_Dosel_VC"

ETIQUETAS = BASE / "etiquetas"
RECORTES_DIR = ETIQUETAS / "recortes"
RESULTADOS = Path(__file__).resolve().parent.parent / "resultados"
FIGURAS = RESULTADOS / "figuras"

RESULTADOS.mkdir(parents=True, exist_ok=True)
FIGURAS.mkdir(parents=True, exist_ok=True)

# Verificar que existan los archivos necesarios
for f in ["recortes.csv", "puntos.csv", "etiquetas_Esteban.csv"]:
    if not (ETIQUETAS / f).exists():
        raise FileNotFoundError(
            f"No se encuentra {ETIQUETAS / f}. "
            f"Verifica que la carpeta de datos esté en {BASE} "
            f"o define la variable de entorno PROYECTO_DATOS."
        )
if not RECORTES_DIR.exists():
    raise FileNotFoundError(f"No se encuentra carpeta de recortes: {RECORTES_DIR}")

# ─── Cargar metadatos ───────────────────────────────────────────────────
def cargar_datos():
    # recortes.csv: id, particion, motivo, etc.
    recortes_df = pd.read_csv(ETIQUETAS / "recortes.csv")
    # puntos.csv: id_punto, recorte, px, py, x, y
    puntos_df = pd.read_csv(ETIQUETAS / "puntos.csv")
    # etiquetas_Esteban.csv: recorte, px, py, clase
    etiquetas_df = pd.read_csv(ETIQUETAS / "etiquetas_Esteban.csv")

    # Unir puntos con etiquetas
    pts = puntos_df.merge(etiquetas_df[["recorte", "px", "py", "clase"]],
                          on=["recorte", "px", "py"], how="left")
    # Unir con partición y motivo del recorte
    pts = pts.merge(recortes_df[["id", "particion", "motivo"]],
                    left_on="recorte", right_on="id", how="left")

    # Filtrar inciertos
    pts = pts[pts["clase"].isin(["dosel", "no_dosel"])].copy()
    pts["y_true"] = (pts["clase"] == "dosel").astype(int)

    return recortes_df, pts


def leer_recorte(recorte_id):
    """Lee recorte y devuelve (R, G, B, NIR) como float32 [0,1]"""
    ruta = RECORTES_DIR / f"{recorte_id}.tif"
    with rasterio.open(ruta) as src:
        img = src.read().astype(np.float32) / 255.0  # (4, 512, 512)
    return img  # orden: R, G, B, NIR


def calcular_ndvi(img):
    """img: (4, H, W) con bandas R,G,B,NIR en [0,1]"""
    R = img[0]
    NIR = img[3]
    denom = NIR + R
    denom[denom == 0] = 1e-6
    ndvi = (NIR - R) / denom
    return ndvi  # (H, W)


def evaluar_puntos(pts, umbral, nombre_umbral, resultados_lista):
    """Evalúa un umbral dado sobre un subconjunto de puntos"""
    y_pred = (pts["ndvi"] > umbral).astype(int)
    y_true = pts["y_true"].values

    n = len(y_true)
    if n == 0:
        return

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    iou = jaccard_score(y_true, y_pred, zero_division=0)
    kappa = cohen_kappa_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    resultados_lista.append({
        "umbral": nombre_umbral,
        "particion": pts["particion"].iloc[0] if "particion" in pts.columns else "desconocida",
        "n": n,
        "exactitud": round(acc, 4),
        "precision": round(prec, 4),
        "sensibilidad": round(rec, 4),
        "F1": round(f1, 4),
        "IoU": round(iou, 4),
        "kappa": round(kappa, 4),
        "TN": int(cm[0,0]) if cm.shape == (2,2) else 0,
        "FP": int(cm[0,1]) if cm.shape == (2,2) else 0,
        "FN": int(cm[1,0]) if cm.shape == (2,2) else 0,
        "TP": int(cm[1,1]) if cm.shape == (2,2) else 0,
    })


def main():
    print("[INFO] Cargando datos...")
    recortes_df, pts = cargar_datos()

    # ─── Calcular NDVI por punto ────────────────────────────────────────
    print("[INFO] Calculando NDVI en cada punto...")
    ndvi_vals = []
    for _, row in tqdm(pts.iterrows(), total=len(pts)):
        img = leer_recorte(row["recorte"])
        ndvi = calcular_ndvi(img)
        py, px = int(row["py"]), int(row["px"])
        ndvi_vals.append(ndvi[py, px])

    pts["ndvi"] = ndvi_vals

    # ─── Umbral de Otsu sobre entrenamiento ────────────────────────────
    print("[INFO] Calculando umbral de Otsu (solo entrenamiento)...")
    ndvi_entrenamiento = pts[pts["particion"] == "entrenamiento"]["ndvi"].values
    # Submuestreo si es muy grande (opcional, aquí no hace falta)
    umbral_otsu = threshold_otsu(ndvi_entrenamiento)
    print(f"   Umbral Otsu = {umbral_otsu:.4f}")

    # Guardar umbral
    with open(RESULTADOS / "umbral_ndvi.txt", "w") as f:
        f.write(f"{umbral_otsu:.6f}")

    # ─── Histograma NDVI entrenamiento ──────────────────────────────────
    plt.figure(figsize=(8, 4))
    plt.hist(ndvi_entrenamiento, bins=80, alpha=0.7, edgecolor='black')
    plt.axvline(umbral_otsu, color='red', linestyle='--', linewidth=2,
                label=f'Otsu = {umbral_otsu:.3f}')
    plt.axvline(0.29, color='orange', linestyle=':', linewidth=2,
                label='Umbral fijo 0.29')
    plt.xlabel("NDVI")
    plt.ylabel("Frecuencia")
    plt.title("Histograma NDVI - Recortes de entrenamiento")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURAS / "hist_ndvi_entrenamiento.png", dpi=150)
    plt.close()
    print(f"   Figura guardada: {FIGURAS / 'hist_ndvi_entrenamiento.png'}")

    # ─── Evaluación ─────────────────────────────────────────────────────
    resultados = []

    # Particiones a evaluar
    for particion in ["validacion", "prueba"]:
        subset = pts[pts["particion"] == particion]
        if len(subset) == 0:
            continue

        # Otsu
        evaluar_puntos(subset, umbral_otsu, "Otsu", resultados)
        # Fijo 0.29
        evaluar_puntos(subset, 0.29, "Fijo_0.29", resultados)

        # Solo pasto
        subset_pasto = subset[subset["motivo"] == "pasto"]
        if len(subset_pasto) > 0:
            evaluar_puntos(subset_pasto, umbral_otsu, "Otsu", resultados)
            evaluar_puntos(subset_pasto, 0.29, "Fijo_0.29", resultados)

    # ─── Guardar CSV ────────────────────────────────────────────────────
    df_res = pd.DataFrame(resultados)
    # Reordenar columnas
    cols = ["umbral", "particion", "n", "exactitud", "precision", "sensibilidad",
            "F1", "IoU", "kappa", "TN", "FP", "FN", "TP"]
    df_res = df_res[cols]
    df_res.to_csv(RESULTADOS / "linea_base.csv", index=False)
    print(f"\n[OK] Resultados guardados en: {RESULTADOS / 'linea_base.csv'}")
    print(df_res.to_string(index=False))

    # ─── Resumen para informe ───────────────────────────────────────────
    print("\n[INFO] Resumen para informe:")
    print(f"   Umbral Otsu: {umbral_otsu:.4f}")
    print(f"   Umbral fijo: 0.29")
    prueba_otsu = df_res[(df_res["particion"] == "prueba") & (df_res["umbral"] == "Otsu")]
    prueba_fijo = df_res[(df_res["particion"] == "prueba") & (df_res["umbral"] == "Fijo_0.29")]
    if len(prueba_otsu) > 0:
        r = prueba_otsu.iloc[0]
        print(f"   Prueba (Otsu):  F1={r['F1']:.3f}, IoU={r['IoU']:.3f}, Prec={r['precision']:.3f}, Rec={r['sensibilidad']:.3f}")
    if len(prueba_fijo) > 0:
        r = prueba_fijo.iloc[0]
        print(f"   Prueba (0.29):  F1={r['F1']:.3f}, IoU={r['IoU']:.3f}, Prec={r['precision']:.3f}, Rec={r['sensibilidad']:.3f}")

    pasto_otsu = df_res[(df_res["particion"] == "prueba") & (df_res["umbral"] == "Otsu") & (df_res["n"] < 600)]
    if len(pasto_otsu) > 0:
        r = pasto_otsu.iloc[0]
        print(f"   Prueba-pasto (Otsu): F1={r['F1']:.3f}, IoU={r['IoU']:.3f} (n={r['n']})")


if __name__ == "__main__":
    main()