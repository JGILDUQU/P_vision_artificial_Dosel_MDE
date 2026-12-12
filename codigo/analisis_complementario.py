"""
Análisis complementarios de la presentación final.

Reúne las cifras que no salen de las etapas 6 a 9:
  - firmas espectrales, NDVI y textura del infrarrojo por grupo de puntos;
  - correlación entre bandas, para confirmar que la cuarta es infrarrojo;
  - relación entre la densidad del inventario y la vegetación por comuna;
  - especies más frecuentes del inventario;
  - prueba de McNemar y bootstrap por recorte en los puntos de prueba;
  - métricas en los recortes de validación con pasto;
  - IoU de cada método en los 25 recortes con máscara;
  - tiempo activo de etiquetado.

Necesita las salidas de las etapas 6 y 9 (umbral_ndvi.txt, dosel/ y
dosel_por_comuna.csv). La predicción de la U-Net se lee de las teselas de la
etapa 9, por eso el F1 en puntos puede diferir en milésimas del de la etapa 8.

Uso (desde la raíz del proyecto):  python codigo/analisis_complementario.py

Salidas:
  resultados/analisis_complementario.json
  resultados/firmas_por_grupo.csv
  resultados/iou_por_recorte.csv
  resultados/figuras/firmas_ndvi.png
"""

import argparse
import json
from collections import Counter

import matplotlib
import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from rasterio.windows import Window
from scipy.stats import binomtest, spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

if __package__:
    from .linea_base import leer_ndvi, metricas
    from .rutas import DATOS, ETIQUETAS, FIGURAS, RESULTADOS
else:
    from linea_base import leer_ndvi, metricas
    from rutas import DATOS, ETIQUETAS, FIGURAS, RESULTADOS

TAM = 512
VENTANA_TEXTURA = 9
PAUSA_MAXIMA_S = 600
COLORES = {"dosel": "#2f7350", "pasto": "#c38633", "otro": "#7d8a83"}
NOMBRES = {"dosel": "Dosel", "pasto": "No dosel en recortes con pasto",
           "otro": "No dosel, resto"}


def leer_recorte(rid):
    with rasterio.open(ETIQUETAS / "recortes" / f"{rid}.tif") as src:
        return src.read().astype(np.float32)


def leer_unet(recorte):
    """Ventana del recorte en la tesela de la etapa 9 (banda 1 = U-Net)."""
    with rasterio.open(RESULTADOS / "dosel" / f"{recorte['mosaico']}.tif") as src:
        banda = src.read(1, window=Window(int(recorte["ox"]), int(recorte["oy"]), TAM, TAM))
    return banda == 1


def cargar_puntos(recortes):
    etiquetas = pd.read_csv(ETIQUETAS / "etiquetas_Esteban.csv")
    pts = etiquetas.merge(recortes[["id", "particion", "motivo"]],
                          left_on="recorte", right_on="id", how="left")
    seguros = pts[pts["clase"].isin(["dosel", "no_dosel"])].copy()
    seguros["y"] = (seguros["clase"] == "dosel").astype(int)
    seguros["grupo"] = np.where(seguros["y"] == 1, "dosel",
                                np.where(seguros["motivo"] == "pasto", "pasto", "otro"))
    return etiquetas, seguros


def valores_en_puntos(pts, recortes, umbral):
    """Bandas, textura del NIR y predicción de ambos métodos en cada punto."""
    por_id = recortes.set_index("id")
    medio = VENTANA_TEXTURA // 2
    bandas = np.zeros((len(pts), 4), dtype=np.float32)
    textura = np.zeros(len(pts))
    pred_ndvi = np.zeros(len(pts), dtype=int)
    pred_unet = np.zeros(len(pts), dtype=int)

    for rid, grupo in pts.groupby("recorte"):
        imagen = leer_recorte(rid)
        ndvi, _ = leer_ndvi(rid)
        unet = leer_unet(por_id.loc[rid])
        pos = pts.index.get_indexer(grupo.index)
        filas, cols = grupo["py"].to_numpy(), grupo["px"].to_numpy()
        bandas[pos] = imagen[:, filas, cols].T
        pred_ndvi[pos] = (ndvi[filas, cols] > umbral).astype(int)
        pred_unet[pos] = unet[filas, cols].astype(int)
        for k, f, c in zip(pos, filas, cols):
            bloque = imagen[3, max(f - medio, 0):f + medio + 1, max(c - medio, 0):c + medio + 1]
            textura[k] = bloque.std()

    pts = pts.copy()
    pts[["R", "G", "B", "NIR"]] = bandas
    suma = pts["NIR"] + pts["R"]
    pts["ndvi"] = np.where(suma > 0, (pts["NIR"] - pts["R"]) / suma.where(suma > 0, 1), 0)
    pts["textura_nir"] = textura
    pts["pred_ndvi"] = pred_ndvi
    pts["pred_unet"] = pred_unet
    return pts


def firmas(pts, umbral):
    filas = []
    for g in ("dosel", "pasto", "otro"):
        sub = pts[pts["grupo"] == g]
        fila = {"grupo": g, "n": len(sub)}
        for b in ("R", "G", "B", "NIR"):
            fila[f"{b}_media"] = sub[b].mean()
            fila[f"{b}_p25"] = sub[b].quantile(0.25)
            fila[f"{b}_p75"] = sub[b].quantile(0.75)
        fila["ndvi_mediana"] = sub["ndvi"].median()
        fila["sobre_umbral"] = (sub["ndvi"] > umbral).mean()
        fila["textura_nir_mediana"] = sub["textura_nir"].median()
        filas.append(fila)
    return pd.DataFrame(filas)


def figura_firmas(pts, tabla, umbral):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    bandas = ["R", "G", "B", "NIR"]
    x = np.arange(4)
    for _, fila in tabla.iterrows():
        g = fila["grupo"]
        bajo = [fila[f"{b}_p25"] for b in bandas]
        alto = [fila[f"{b}_p75"] for b in bandas]
        ax1.fill_between(x, bajo, alto, color=COLORES[g], alpha=0.15)
        ax1.plot(x, [fila[f"{b}_media"] for b in bandas], "o-", color=COLORES[g],
                 lw=2, label=f"{NOMBRES[g]} ({fila['n']})")
    ax1.set_xticks(x, bandas)
    ax1.set_ylabel("valor digital")
    ax1.set_title("Valor medio por banda (banda: percentiles 25-75)")
    ax1.legend(fontsize=8)

    for g in ("otro", "pasto", "dosel"):
        ax2.hist(pts.loc[pts["grupo"] == g, "ndvi"], bins=40, range=(-0.4, 0.8),
                 density=True, alpha=0.4, color=COLORES[g], label=NOMBRES[g])
    ax2.axvline(umbral, color="#a9531f", lw=2, ls="--", label=f"Otsu = {umbral:.3f}")
    ax2.set_xlabel("NDVI")
    ax2.set_title("Distribución del NDVI por grupo")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURAS / "firmas_ndvi.png", dpi=150)
    plt.close(fig)


def correlacion_bandas(recortes, paso=50):
    muestras = []
    for rid in recortes["id"]:
        pixeles = leer_recorte(rid).reshape(4, -1)[:, ::paso]
        muestras.append(pixeles[:, np.any(pixeles != 0, axis=0)])
    return np.corrcoef(np.concatenate(muestras, axis=1))


def inventario_y_comunas():
    comunas = pd.read_csv(RESULTADOS / "dosel_por_comuna.csv", dtype={"comuna": str})
    comunas = comunas[comunas["comuna"] != "total"].copy()
    comunas["arboles_km2"] = comunas["numero_arboles"] / comunas["area_km2"]
    rho, p = spearmanr(comunas["arboles_km2"], comunas["vegetacion_ndvi_pct"])

    arboles = pd.read_csv(DATOS / "arboles_medellin_urbano.csv")
    especies = Counter(str(n).split(",")[0] for n in arboles["nombre_comun"])
    especies.pop("_", None)
    return {
        "spearman_rho": float(rho),
        "spearman_p": float(p),
        "comunas": comunas[["nombre_comuna", "arboles_km2", "vegetacion_ndvi_pct"]]
        .round(2).to_dict("records"),
        "arboles": int(len(arboles)),
        "especies_distintas": len(especies),
        "especies_frecuentes": especies.most_common(5),
    }


def mcnemar(y, a, b):
    """Prueba exacta: solo cuentan los puntos en que los métodos discrepan."""
    acierta_a, acierta_b = a == y, b == y
    solo_a = int((acierta_a & ~acierta_b).sum())
    solo_b = int((~acierta_a & acierta_b).sum())
    p = binomtest(min(solo_a, solo_b), solo_a + solo_b, 0.5).pvalue if solo_a + solo_b else 1.0
    return {"solo_ndvi": solo_a, "solo_unet": solo_b, "p": float(p)}


def bootstrap_por_recorte(sub, repeticiones, semilla=2026):
    """Remuestrea recortes completos para respetar la dependencia espacial."""
    rng = np.random.default_rng(semilla)
    grupos = {rid: g.index.to_numpy() for rid, g in sub.groupby("recorte")}
    ids = list(grupos)
    f1_ndvi, f1_unet = [], []
    for _ in range(repeticiones):
        indices = np.concatenate([grupos[r] for r in rng.choice(ids, len(ids))])
        muestra = sub.loc[indices]
        f1_ndvi.append(metricas(muestra["y"], muestra["pred_ndvi"])["F1"])
        f1_unet.append(metricas(muestra["y"], muestra["pred_unet"])["F1"])
    dif = np.array(f1_unet) - np.array(f1_ndvi)
    intervalo = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {
        "repeticiones": repeticiones,
        "ic95_f1_ndvi": intervalo(f1_ndvi),
        "ic95_f1_unet": intervalo(f1_unet),
        "ic95_diferencia": intervalo(dif),
        "fraccion_diferencia_positiva": float((dif > 0).mean()),
    }


def iou_por_recorte(recortes, umbral):
    por_id = recortes.set_index("id")
    filas = []
    for archivo in sorted((DATOS / "mascaras" / "SegmentationClass").glob("*.png")):
        rid = archivo.stem
        real = np.array(Image.open(archivo).convert("RGB")).any(axis=2)
        ndvi, validos = leer_ndvi(rid)
        pred = {"ndvi": (ndvi > umbral) & validos, "unet": leer_unet(por_id.loc[rid])}
        fila = {"recorte": rid, "comuna": por_id.loc[rid, "nombre_comuna"],
                "dosel_real_pct": real.mean() * 100}
        for nombre, p in pred.items():
            fila[f"iou_{nombre}"] = (real & p).sum() / max((real | p).sum(), 1)
        filas.append(fila)
    tabla = pd.DataFrame(filas)
    tabla["diferencia"] = tabla["iou_unet"] - tabla["iou_ndvi"]
    return tabla.sort_values("diferencia").round(4)


def tiempo_etiquetado(etiquetas):
    fechas = pd.to_datetime(etiquetas["fecha"].dropna()).sort_values()
    pausas = fechas.diff().dt.total_seconds().dropna()
    activas = pausas[pausas < PAUSA_MAXIMA_S]
    return {
        "horas_activas": float(activas.sum() / 3600),
        "segundos_por_punto_mediana": float(activas.median()),
        "dias": int(fechas.dt.date.nunique()),
    }


def main(repeticiones=5000):
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    FIGURAS.mkdir(parents=True, exist_ok=True)
    umbral = float((RESULTADOS / "umbral_ndvi.txt").read_text())
    recortes = pd.read_csv(ETIQUETAS / "recortes.csv", dtype={"comuna": str})
    etiquetas, pts = cargar_puntos(recortes)
    pts = valores_en_puntos(pts, recortes, umbral)

    tabla_firmas = firmas(pts, umbral)
    tabla_firmas.round(4).to_csv(RESULTADOS / "firmas_por_grupo.csv", index=False)
    figura_firmas(pts, tabla_firmas, umbral)

    prueba = pts[pts["particion"] == "prueba"]
    pasto = pts[(pts["particion"] == "validacion") & (pts["motivo"] == "pasto")]
    tabla_iou = iou_por_recorte(recortes, umbral)
    tabla_iou.to_csv(RESULTADOS / "iou_por_recorte.csv", index=False)
    corr = correlacion_bandas(recortes)

    resumen = {
        "umbral_otsu": umbral,
        "correlacion_bandas": np.round(corr, 3).tolist(),
        "inventario": inventario_y_comunas(),
        "prueba": {
            "ndvi": metricas(prueba["y"], prueba["pred_ndvi"]),
            "unet": metricas(prueba["y"], prueba["pred_unet"]),
            "mcnemar": mcnemar(prueba["y"].to_numpy(), prueba["pred_ndvi"].to_numpy(),
                               prueba["pred_unet"].to_numpy()),
            "bootstrap": bootstrap_por_recorte(prueba, repeticiones),
        },
        "validacion_pasto": {
            "ndvi": metricas(pasto["y"], pasto["pred_ndvi"]),
            "unet": metricas(pasto["y"], pasto["pred_unet"]),
        },
        "mascaras": {
            "recortes": len(tabla_iou),
            "unet_mayor_iou": int((tabla_iou["diferencia"] > 0).sum()),
        },
        "etiquetado": tiempo_etiquetado(etiquetas),
    }
    with open(RESULTADOS / "analisis_complementario.json", "w", encoding="utf-8") as fh:
        json.dump(resumen, fh, indent=1, ensure_ascii=False, default=float)

    print(tabla_firmas[["grupo", "n", "ndvi_mediana", "sobre_umbral", "textura_nir_mediana"]]
          .round(3).to_string(index=False))
    print(f"\nCorrelación NIR con R, G, B: {corr[3, :3].round(2)}")
    inv = resumen["inventario"]
    print(f"Spearman árboles/km² vs. vegetación: rho = {inv['spearman_rho']:.2f}, "
          f"p = {inv['spearman_p']:.3f}")
    p = resumen["prueba"]
    print(f"\nF1 en prueba: NDVI {p['ndvi']['F1']:.3f} · U-Net {p['unet']['F1']:.3f}")
    print(f"McNemar: {p['mcnemar']['solo_unet']} solo U-Net, {p['mcnemar']['solo_ndvi']} "
          f"solo NDVI, p = {p['mcnemar']['p']:.3f}")
    b = p["bootstrap"]
    print(f"Bootstrap: IC 95 % de la diferencia [{b['ic95_diferencia'][0]:.3f}; "
          f"{b['ic95_diferencia'][1]:.3f}], positiva en {b['fraccion_diferencia_positiva']:.0%}")
    v = resumen["validacion_pasto"]
    print(f"Pasto (validación): precisión NDVI {v['ndvi']['precision']:.2f} · "
          f"U-Net {v['unet']['precision']:.2f}")
    m = resumen["mascaras"]
    print(f"Máscaras: la U-Net tiene mayor IoU en {m['unet_mayor_iou']} de {m['recortes']}")
    e = resumen["etiquetado"]
    print(f"Etiquetado: {e['horas_activas']:.1f} h activas en {e['dias']} días")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repeticiones",
        type=int,
        default=5000,
        metavar="N",
        help="Remuestreos del bootstrap por recorte.",
    )
    args = parser.parse_args()
    if args.repeticiones < 1:
        parser.error("--repeticiones debe ser un entero positivo.")
    main(repeticiones=args.repeticiones)
