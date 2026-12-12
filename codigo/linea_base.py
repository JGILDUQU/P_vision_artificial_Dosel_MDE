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

import argparse

import matplotlib
import numpy as np
import pandas as pd
import rasterio
from skimage.filters import threshold_otsu
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, jaccard_score, precision_score, recall_score)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

if __package__:
    from .rutas import ETIQUETAS, FIGURAS, RESULTADOS
else:
    from rutas import ETIQUETAS, FIGURAS, RESULTADOS

UMBRAL_FIJO = 0.29


def leer_ndvi(rid):
    with rasterio.open(ETIQUETAS / "recortes" / f"{rid}.tif") as src:
        imagen = src.read().astype(np.float32)
    rojo, infrarrojo = imagen[0], imagen[3]
    denominador = rojo + infrarrojo
    validos = np.any(imagen != 0, axis=0) & (denominador > 0)
    ndvi = np.zeros_like(denominador)
    np.divide(
        infrarrojo - rojo,
        denominador,
        out=ndvi,
        where=validos,
    )
    return ndvi, validos


def cargar_muestra(recortes, muestra_cada):
    if muestra_cada < 1:
        raise ValueError("--muestra-cada debe ser un entero positivo.")

    rng = np.random.default_rng(42)
    valores = []
    for recorte_id in recortes:
        ndvi, validos = leer_ndvi(recorte_id)
        pixeles = ndvi[validos]
        if muestra_cada > 1 and pixeles.size:
            cantidad = max(1, int(np.ceil(pixeles.size / muestra_cada)))
            indices = rng.choice(pixeles.size, size=cantidad, replace=False)
            pixeles = pixeles[indices]
        if pixeles.size:
            valores.append(pixeles)
    if not valores:
        raise ValueError("Los recortes de entrenamiento no contienen píxeles válidos.")
    return np.concatenate(valores)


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


def main(muestra_cada=1):
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    FIGURAS.mkdir(parents=True, exist_ok=True)
    recortes, pts = cargar_puntos()

    ndvi_pts = np.empty(len(pts), dtype="float32")
    for rid, grupo in pts.groupby("recorte"):
        ndvi, _ = leer_ndvi(rid)
        ndvi_pts[pts.index.get_indexer(grupo.index)] = ndvi[grupo["py"], grupo["px"]]
    pts["ndvi"] = ndvi_pts

    ids_entrenamiento = recortes.loc[
        recortes["particion"] == "entrenamiento", "id"
    ].dropna().astype(str)
    if ids_entrenamiento.empty:
        raise ValueError("No hay recortes de entrenamiento para calcular Otsu.")
    muestra = cargar_muestra(ids_entrenamiento, muestra_cada)
    umbral = float(threshold_otsu(muestra))
    (RESULTADOS / "umbral_ndvi.txt").write_text(f"{umbral:.6f}\n")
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--muestra-cada",
        type=int,
        default=1,
        metavar="N",
        help="Muestrea uno de cada N píxeles válidos; por defecto usa todos.",
    )
    args = parser.parse_args()
    if args.muestra_cada < 1:
        parser.error("--muestra-cada debe ser un entero positivo.")
    main(muestra_cada=args.muestra_cada)
