"""
Etapa 6. Línea base: NDVI + Otsu

Calcula NDVI por recorte, umbral de Otsu sobre entrenamiento,
evalúa en validación y prueba (puntos), y separa recortes con pasto.
"""

import argparse

if __package__:
    from .rutas import DATA_ROOT, ETIQUETAS, FIGURAS, RESULTADOS
else:
    from rutas import DATA_ROOT, ETIQUETAS, FIGURAS, RESULTADOS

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
RECORTES_DIR = ETIQUETAS / "recortes"

ARCHIVOS_REQUERIDOS = ("recortes.csv", "puntos.csv", "etiquetas_Esteban.csv")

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


def calcular_ndvi_puntos(pts):
    """Calcula el NDVI de los puntos leyendo cada recorte una sola vez."""
    valores = pd.Series(index=pts.index, dtype=np.float32)
    grupos = pts.groupby("recorte", sort=False)
    for recorte_id, puntos_recorte in tqdm(
        grupos, total=pts["recorte"].nunique(), desc="NDVI en puntos"
    ):
        ndvi = calcular_ndvi(leer_recorte(recorte_id))
        py = puntos_recorte["py"].to_numpy(dtype=int)
        px = puntos_recorte["px"].to_numpy(dtype=int)
        valores.loc[puntos_recorte.index] = ndvi[py, px]
    return valores


def calcular_ndvi_entrenamiento(recortes_df, muestra_cada=1):
    """Devuelve NDVI de píxeles válidos, con submuestreo aleatorio opcional."""
    if muestra_cada < 1:
        raise ValueError("muestra_cada debe ser un entero positivo.")

    ids_entrenamiento = (
        recortes_df.loc[recortes_df["particion"] == "entrenamiento", "id"]
        .dropna()
        .astype(str)
    )
    if ids_entrenamiento.empty:
        raise ValueError("No hay recortes de entrenamiento para calcular Otsu.")

    valores = []
    rng = np.random.default_rng(42)
    for recorte_id in tqdm(ids_entrenamiento, desc="NDVI en píxeles de entrenamiento"):
        img = leer_recorte(recorte_id)
        ndvi = calcular_ndvi(img)
        validos = np.any(img != 0, axis=0) & ((img[0] + img[3]) > 0)
        if validos.any():
            pixeles = ndvi[validos]
            if muestra_cada > 1:
                n_muestra = max(1, int(np.ceil(pixeles.size / muestra_cada)))
                indices = rng.choice(pixeles.size, size=n_muestra, replace=False)
                pixeles = pixeles[indices]
            valores.append(pixeles)

    if not valores:
        raise ValueError("Los recortes de entrenamiento no contienen píxeles válidos.")
    return np.concatenate(valores)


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


def validar_insumos():
    faltantes = [ETIQUETAS / nombre for nombre in ARCHIVOS_REQUERIDOS
                 if not (ETIQUETAS / nombre).is_file()]
    if not RECORTES_DIR.is_dir():
        faltantes.append(RECORTES_DIR)
    if faltantes:
        detalle = "\n".join(f"  - {ruta}" for ruta in faltantes)
        raise FileNotFoundError(
            "Faltan insumos de la etapa 6:\n"
            f"{detalle}\n"
            f"Verifica PROYECTO_DATOS (actual: {DATA_ROOT})."
        )


def main(muestra_cada=1):
    validar_insumos()
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    FIGURAS.mkdir(parents=True, exist_ok=True)

    print("[INFO] Cargando datos...")
    recortes_df, pts = cargar_datos()

    # ─── Calcular NDVI en los puntos para evaluación ────────────────────
    print("[INFO] Calculando NDVI en cada punto...")
    pts["ndvi"] = calcular_ndvi_puntos(pts)

    # ─── Umbral de Otsu sobre todos los píxeles de entrenamiento ────────
    print("[INFO] Calculando Otsu con píxeles de entrenamiento...")
    ndvi_entrenamiento = calcular_ndvi_entrenamiento(
        recortes_df, muestra_cada=muestra_cada
    )
    print(f"   Píxeles válidos: {ndvi_entrenamiento.size:,}")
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--muestra-cada",
        type=int,
        default=1,
        metavar="N",
        help="Usa una muestra aleatoria de 1/N píxeles válidos; por defecto usa todos.",
    )
    args = parser.parse_args()
    if args.muestra_cada < 1:
        parser.error("--muestra-cada debe ser un entero positivo.")
    main(muestra_cada=args.muestra_cada)