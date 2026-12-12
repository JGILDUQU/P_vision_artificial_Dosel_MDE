"""
Extrae del GeoPackage de Árbol Urbano los árboles activos de la zona urbana de
Medellín y los guarda en un CSV con coordenadas EPSG:9377 (las de la ortofoto).

Lee datos/arbol_urbano.gpkg. Si no está, lo busca dentro de un .zip en datos/
o en la raíz del proyecto y lo descomprime en datos/.
"""

import csv
import sqlite3
import struct
import zipfile

if __package__:
    from .rutas import DATOS
else:
    from rutas import DATOS

BASE = DATOS
GPKG = BASE / "arbol_urbano.gpkg"
SALIDA = BASE / "arboles_medellin_urbano.csv"

COLUMNAS = ["OBJECTID", "s_especie", "nombre_comun", "s_estado_arbol",
            "s_intervencion", "comuna", "barrio", "fecha_actualizacion"]


def punto(blob):
    # cabecera GeoPackage + WKB (viene como MultiPoint de un solo punto)
    env = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(blob[3] >> 1) & 7]
    o = 8 + env
    orden = "<" if blob[o] == 1 else ">"
    tipo = struct.unpack(orden + "I", blob[o + 1:o + 5])[0]
    if tipo in (4, 1004):
        o += 9
        orden = "<" if blob[o] == 1 else ">"
    return struct.unpack(orden + "dd", blob[o + 5:o + 21])


def buscar_gpkg():
    if GPKG.exists():
        return GPKG
    encontrados = list(BASE.rglob("*.gpkg"))
    if encontrados:
        return encontrados[0]
    carpeta = BASE.parent
    zips = list(BASE.rglob("*.zip")) + list(carpeta.glob("*.zip"))
    for zip_ in zips:
        with zipfile.ZipFile(zip_) as z:
            internos = [n for n in z.namelist() if n.lower().endswith(".gpkg")]
            if internos:
                print("Descomprimiendo", zip_.name)
                BASE.mkdir(exist_ok=True)
                z.extract(internos[0], BASE)
                return BASE / internos[0]
    print(f"Contenido de {BASE}:")
    for p in sorted(BASE.rglob("*")) if BASE.exists() else []:
        print("  ", p.relative_to(BASE))
    raise SystemExit("No encontré ningún .gpkg ni un .zip que lo contenga.")


def main():
    ruta = buscar_gpkg()
    print("Leyendo", ruta.name)
    con = sqlite3.connect(ruta.resolve().as_uri() + "?mode=ro", uri=True)
    sql = (f"SELECT Shape, {', '.join(COLUMNAS)} FROM arbol_urbano "
           "WHERE municipio = 'MEDELLÍN' AND s_estado_individuo = 'Activo' "
           "AND comuna NOT LIKE 'Corregimiento%'")
    n = 0
    with open(SALIDA, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["x", "y"] + COLUMNAS)
        for fila in con.execute(sql):
            if fila[0] is None:
                continue
            x, y = punto(fila[0])
            w.writerow([round(x, 2), round(y, 2), *fila[1:]])
            n += 1
    print(f"{n} árboles activos en la zona urbana -> {SALIDA.name}")


if __name__ == "__main__":
    main()
