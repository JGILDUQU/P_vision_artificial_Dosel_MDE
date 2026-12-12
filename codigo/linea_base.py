"""
Etapa 6. Línea base: NDVI con umbral de Otsu.

El umbral se calcula con los píxeles de los recortes de entrenamiento y se
evalúa en los puntos de validación y prueba, sin inciertos. Se reporta también
el umbral fijo de 0,29 (histograma de toda la ciudad) y, por separado, los
recortes elegidos por tener mucho pasto.

Uso (desde la raíz del proyecto):  python codigo/linea_base.py

Salidas:
  resultados/umbral_ndvi.txt
  resultados/linea_base.csv
  resultados/figuras/hist_ndvi_entrenamiento.png
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import rasterio
from skimage.filters import threshold_otsu
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, jaccard_score, precision_score, recall_score)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BASE = Path(__file__).resolve().parent.parent
ETIQUETAS = BASE / "etiquetas"
RESULTADOS = BASE / "resultados"
FIGURAS = RESULTADOS / "figuras"

UMBRAL_FIJO = 0.29
PASO_MUESTRA = 7


def leer_ndvi(rid):
    with rasterio.open(ETIQUETAS / "recortes" / f"{rid}.tif") as src:
        r, _, _, n = src.read().astype("float32")
    return (n - r) / (n + r + 1e-6)


def cargar_puntos():
    recortes = pd.read_csv(ETIQUETAS / "recortes.csv", dtype={"comuna": str})
    etiquetas = pd.read_csv(ETIQUETAS / "etiquetas_Esteban.csv")
    pts = etiquetas.merge(recortes[["id", "particion", "motivo"]],
                          left_on="recorte", right_on="id", how="left")
    pts = pts[pts["clase"].isin(["dosel", "no_dosel"])].copy()
    pts["y"] = (pts["clase"] == "dosel").astype(int)
    return recortes, pts


def metricas(y, p):
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return {
        "n": len(y),
        "exactitud": accuracy_score(y, p),
        "precision": precision_score(y, p, zero_division=0),
        "sensibilidad": recall_score(y, p, zero_division=0),
        "F1": f1_score(y, p, zero_division=0),
        "IoU": jaccard_score(y, p, zero_division=0),
        "kappa": cohen_kappa_score(y, p),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    }


def main():
    RESULTADOS.mkdir(exist_ok=True)
    FIGURAS.mkdir(parents=True, exist_ok=True)
    recortes, pts = cargar_puntos()

    ndvi_pts = np.empty(len(pts), dtype="float32")
    muestra = []
    for rid, grupo in pts.groupby("recorte"):
        ndvi = leer_ndvi(rid)
        ndvi_pts[pts.index.get_indexer(grupo.index)] = ndvi[grupo["py"], grupo["px"]]
    pts["ndvi"] = ndvi_pts

    for rid in recortes.loc[recortes["particion"] == "entrenamiento", "id"]:
        muestra.append(leer_ndvi(rid).ravel()[::PASO_MUESTRA])
    muestra = np.concatenate(muestra)
    umbral = float(threshold_otsu(muestra))
    (RESULTADOS / "umbral_ndvi.txt").write_text(f"{umbral:.4f}\n")
    print(f"Umbral de Otsu: {umbral:.4f}  ({len(muestra):,} píxeles de entrenamiento)")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(muestra, bins=120, range=(-0.5, 1), color="#7a9a86")
    ax.axvline(umbral, color="#a9531f", lw=2, label=f"Otsu = {umbral:.3f}")
    ax.axvline(UMBRAL_FIJO, color="#1e3a33", lw=1.5, ls="--", label=f"fijo = {UMBRAL_FIJO}")
    ax.set_xlabel("NDVI")
    ax.set_ylabel("píxeles")
    ax.set_title("NDVI en los recortes de entrenamiento")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURAS / "hist_ndvi_entrenamiento.png", dpi=150)
    plt.close(fig)

    grupos = {
        "validacion": pts["particion"] == "validacion",
        "prueba": pts["particion"] == "prueba",
        "validacion_pasto": (pts["particion"] == "validacion") & (pts["motivo"] == "pasto"),
        "prueba_pasto": (pts["particion"] == "prueba") & (pts["motivo"] == "pasto"),
    }
    filas = []
    for nombre_umbral, u in (("otsu", umbral), ("fijo_0.29", UMBRAL_FIJO)):
        for nombre, sel in grupos.items():
            if not sel.any():
                continue
            sub = pts[sel]
            m = metricas(sub["y"].values, (sub["ndvi"] > u).astype(int).values)
            filas.append({"umbral": nombre_umbral, "valor": round(u, 4), "grupo": nombre, **m})

    tabla = pd.DataFrame(filas).round(4)
    tabla.to_csv(RESULTADOS / "linea_base.csv", index=False)
    print(tabla[["umbral", "grupo", "n", "precision", "sensibilidad", "F1", "IoU", "kappa"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
