"""
Prepara el etiquetado del dosel a partir de los mosaicos de datos/orto32.

- Divide cada mosaico en recortes de 512 x 512 px y descarta los que quedan
  fuera de la zona urbana o con zonas sin datos.
- Agrupa los mosaicos en bloques espaciales y asigna cada bloque a
  entrenamiento, validación o prueba.
- Elige los recortes a etiquetar repartidos por comuna, más algunos con mucho
  pasto (los casos difíciles del NDVI).
- Pone una cuadrícula de puntos en cada recorte y asigna los recortes a
  la persona encargada del etiquetado.
- Marca los recortes de prueba que llevan máscara completa y los exporta en
  PNG para CVAT.

Salidas en etiquetas/:
  recortes.csv, puntos.csv, recortes/*.tif, cvat/*.png

pip install rasterio shapely numpy pillow
"""

import csv
import json
import random
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.windows import Window
from shapely.geometry import box, shape
from shapely.ops import unary_union

BASE = Path(__file__).resolve().parent.parent
DATOS = BASE / "datos"
ORTO = DATOS / "orto32"
SALIDA = BASE / "etiquetas"

PRINCIPAL = "Esteban"
EQUIPO = ["Sara", "Juan Andrés", "Juan Diego", "Jaider"]
INTEGRANTES = [PRINCIPAL] + EQUIPO

TAM = 512
OFFSETS = [0, 744, 1488]          # 3 x 3 recortes por mosaico de 2000 px
PIXEL = 0.32
BLOQUE = 3                        # bloques de 3 x 3 mosaicos (1,92 km)
PARTICION = {"entrenamiento": 0.70, "validacion": 0.15, "prueba": 0.15}

N_RECORTES = 150                  # muestreo estratificado por comuna
MIN_POR_COMUNA = 6
N_PASTO = 20                      # recortes extra con mucho pasto
N_MASCARAS = 25                   # recortes de prueba con máscara completa
PUNTOS_LADO = 5                   # cuadrícula de 5 x 5 puntos
FRAC_DOBLE = 0.0                  # 0.10 para que el equipo repita el 10 %
UMBRAL_NDVI = 0.29
SEMILLA = 2026


def cargar_comunas():
    gj = json.loads((DATOS / "comunas.geojson").read_text(encoding="utf-8"))
    comunas = {}
    for f in gj["features"]:
        cod = str(f["properties"].get("comuna") or "").strip()
        if cod.isdigit() and int(cod) < 50:
            nombre = f["properties"].get("nombre") or cod
            comunas[cod] = (nombre, shape(f["geometry"]))
    return comunas


def estirar(a):
    a = a.astype("float32")
    lo, hi = np.percentile(a, (2, 98))
    return np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)


def describir(datos):
    """Fracción sin datos, de vegetación y de vegetación lisa (pasto probable)."""
    r, g, b, n = datos.astype("float32")
    sin_datos = (datos == 0).all(axis=0).mean()
    ndvi = (n - r) / (n + r + 1e-6)
    veg = ndvi > UMBRAL_NDVI
    bloques = n.reshape(TAM // 8, 8, TAM // 8, 8)
    desv = bloques.std(axis=(1, 3))
    veg_b = veg.reshape(TAM // 8, 8, TAM // 8, 8).mean(axis=(1, 3)) > 0.8
    liso = (veg_b & (desv < 6)).mean()
    return sin_datos, veg.mean(), liso


def candidatos(comunas):
    zona = unary_union([g for _, g in comunas.values()])
    filas = []
    with open(DATOS / "indice_mosaicos.csv", newline="") as fh:
        indice = list(csv.DictReader(fh))
    for k, m in enumerate(indice, 1):
        ruta = ORTO / f"{m['mosaico']}.tif"
        i, j = (int(v) for v in m["mosaico"].split("_")[1:])
        with rasterio.open(ruta) as src:
            for oy in OFFSETS:
                for ox in OFFSETS:
                    win = Window(ox, oy, TAM, TAM)
                    x0, y1 = src.transform * (ox, oy)
                    x1, y0 = src.transform * (ox + TAM, oy + TAM)
                    caja = box(x0, y0, x1, y1)
                    if caja.intersection(zona).area / caja.area < 0.9:
                        continue
                    centro = caja.centroid
                    cod = next((c for c, (_, g) in comunas.items()
                                if g.contains(centro)), None)
                    if cod is None:
                        continue
                    sin_datos, veg, liso = describir(src.read(window=win))
                    if sin_datos > 0.01:
                        continue
                    filas.append({
                        "mosaico": m["mosaico"], "fila_m": i, "col_m": j,
                        "ox": ox, "oy": oy,
                        "xmin": x0, "ymin": y0, "xmax": x1, "ymax": y1,
                        "comuna": cod, "nombre_comuna": comunas[cod][0],
                        "veg": veg, "pasto": liso,
                    })
        if k % 50 == 0:
            print(f"mosaicos revisados {k}/{len(indice)}")
    return filas


def asignar_bloques(cands, rng):
    bloques = sorted({(c["fila_m"] // BLOQUE, c["col_m"] // BLOQUE) for c in cands})
    rng.shuffle(bloques)
    n = len(bloques)
    cortes = [round(n * PARTICION["entrenamiento"]),
              round(n * (PARTICION["entrenamiento"] + PARTICION["validacion"]))]
    destino = {}
    for k, b in enumerate(bloques):
        destino[b] = ("entrenamiento" if k < cortes[0]
                      else "validacion" if k < cortes[1] else "prueba")
    for c in cands:
        c["bloque"] = f"{c['fila_m'] // BLOQUE}_{c['col_m'] // BLOQUE}"
        c["particion"] = destino[(c["fila_m"] // BLOQUE, c["col_m"] // BLOQUE)]


def elegir(cands, rng):
    por_comuna = {}
    for c in cands:
        por_comuna.setdefault(c["comuna"], []).append(c)
    total = len(cands)
    cuota = {cod: max(MIN_POR_COMUNA, round(N_RECORTES * len(lst) / total))
             for cod, lst in por_comuna.items()}
    elegidos = []
    for cod, lst in por_comuna.items():
        rng.shuffle(lst)
        elegidos += lst[:cuota[cod]]
    for c in elegidos:
        c["motivo"] = "aleatorio"

    usados = {id(c) for c in elegidos}
    resto = sorted((c for c in cands if id(c) not in usados),
                   key=lambda c: c["pasto"], reverse=True)
    for c in resto[:N_PASTO]:
        c["motivo"] = "pasto"
        elegidos.append(c)

    prueba = [c for c in elegidos if c["particion"] == "prueba"]
    if len(prueba) < N_MASCARAS:
        usados = {id(c) for c in elegidos}
        extra = [c for c in cands if c["particion"] == "prueba" and id(c) not in usados]
        rng.shuffle(extra)
        for c in extra[:N_MASCARAS - len(prueba)]:
            c["motivo"] = "mascara"
            elegidos.append(c)
        prueba = [c for c in elegidos if c["particion"] == "prueba"]
    rng.shuffle(prueba)
    con_mascara = {id(c) for c in prueba[:N_MASCARAS]}
    for c in elegidos:
        c["mascara"] = "si" if id(c) in con_mascara else "no"
    return elegidos


def repartir(elegidos, rng):
    elegidos.sort(key=lambda c: (c["comuna"], c["mosaico"], c["oy"], c["ox"]))
    for k, c in enumerate(elegidos):
        c["id"] = f"r{k + 1:03d}"
        c["etiquetador"] = PRINCIPAL
        c["etiquetador2"] = ""
        c["mascara_por"] = ""
    dobles = rng.sample(elegidos, round(len(elegidos) * FRAC_DOBLE))
    for k, c in enumerate(dobles):
        c["etiquetador2"] = EQUIPO[k % len(EQUIPO)]
    con_mascara = [c for c in elegidos if c["mascara"] == "si"]
    for c in con_mascara:
        c["mascara_por"] = PRINCIPAL


def puntos_de(c, rng):
    paso = TAM / PUNTOS_LADO
    pts = []
    for a in range(PUNTOS_LADO):
        for b in range(PUNTOS_LADO):
            px = int(paso * (b + 0.5) + rng.uniform(-paso / 4, paso / 4))
            py = int(paso * (a + 0.5) + rng.uniform(-paso / 4, paso / 4))
            x = c["xmin"] + (px + 0.5) * PIXEL
            y = c["ymax"] - (py + 0.5) * PIXEL
            pts.append((f"{c['id']}_{a * PUNTOS_LADO + b + 1:02d}", px, py, x, y))
    return pts


def exportar(elegidos, rng):
    (SALIDA / "recortes").mkdir(parents=True, exist_ok=True)
    (SALIDA / "cvat").mkdir(exist_ok=True)
    for c in elegidos:
        with rasterio.open(ORTO / f"{c['mosaico']}.tif") as src:
            win = Window(c["ox"], c["oy"], TAM, TAM)
            datos = src.read(window=win)
            perfil = src.profile.copy()
            perfil.update(width=TAM, height=TAM,
                          transform=src.window_transform(win),
                          blockxsize=256, blockysize=256)
        with rasterio.open(SALIDA / "recortes" / f"{c['id']}.tif", "w", **perfil) as dst:
            dst.write(datos)
        if c["mascara"] == "si":
            rgb = np.dstack([estirar(datos[0]), estirar(datos[1]), estirar(datos[2])])
            Image.fromarray((rgb * 255).astype("uint8")).save(SALIDA / "cvat" / f"{c['id']}.png")

    campos = ["id", "mosaico", "ox", "oy", "xmin", "ymin", "xmax", "ymax", "comuna",
              "nombre_comuna", "bloque", "particion", "motivo", "mascara",
              "etiquetador", "etiquetador2", "mascara_por", "veg", "pasto"]
    with open(SALIDA / "recortes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=campos, extrasaction="ignore")
        w.writeheader()
        for c in elegidos:
            fila = dict(c)
            for k in ("xmin", "ymin", "xmax", "ymax"):
                fila[k] = round(fila[k], 2)
            fila["veg"] = round(fila["veg"], 3)
            fila["pasto"] = round(fila["pasto"], 3)
            w.writerow(fila)

    with open(SALIDA / "puntos.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id_punto", "recorte", "px", "py", "x", "y"])
        for c in elegidos:
            for p in puntos_de(c, rng):
                w.writerow([p[0], c["id"], p[1], p[2], round(p[3], 2), round(p[4], 2)])


def resumen(elegidos):
    n_pts = len(elegidos) * PUNTOS_LADO ** 2
    print(f"\nRecortes elegidos: {len(elegidos)}  ({n_pts} puntos)")
    for part in PARTICION:
        print(f"  {part:14s} {sum(c['particion'] == part for c in elegidos)}")
    print(f"  con máscara    {sum(c['mascara'] == 'si' for c in elegidos)}")
    print(f"  por pasto      {sum(c['motivo'] == 'pasto' for c in elegidos)}")
    print("\nCarga por integrante:")
    for p in INTEGRANTES:
        recs = sum(p in (c["etiquetador"], c["etiquetador2"]) for c in elegidos)
        masc = sum(c["mascara_por"] == p for c in elegidos)
        print(f"  {p:12s} {recs:3d} recortes ({recs * PUNTOS_LADO ** 2} puntos), {masc} máscaras")
    print(f"\nArchivos en {SALIDA}")


def main():
    rng = random.Random(SEMILLA)
    comunas = cargar_comunas()
    print(f"Comunas urbanas: {len(comunas)}")
    cands = candidatos(comunas)
    print(f"Recortes candidatos: {len(cands)}")
    asignar_bloques(cands, rng)
    elegidos = elegir(cands, rng)
    repartir(elegidos, rng)
    exportar(elegidos, rng)
    resumen(elegidos)


if __name__ == "__main__":
    main()
