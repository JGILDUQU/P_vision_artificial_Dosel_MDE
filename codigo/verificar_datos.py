"""Verifica que los insumos requeridos por las etapas 6 y 7 estén disponibles."""

import pandas as pd
import rasterio

if __package__:
    from .rutas import ETIQUETAS
else:
    from rutas import ETIQUETAS

RECORTES_DIR = ETIQUETAS / "recortes"
ARCHIVOS_CSV = (
    ETIQUETAS / "recortes.csv",
    ETIQUETAS / "puntos.csv",
    ETIQUETAS / "etiquetas_Esteban.csv",
)


def main() -> int:
    print("[INFO] Verificando estructura de datos...\n")

    faltantes = [ruta for ruta in ARCHIVOS_CSV if not ruta.is_file()]
    if not RECORTES_DIR.is_dir():
        faltantes.append(RECORTES_DIR)

    if faltantes:
        for ruta in faltantes:
            print(f"[FALTA] {ruta}")
        return 1

    recortes = pd.read_csv(ARCHIVOS_CSV[0])
    puntos = pd.read_csv(ARCHIVOS_CSV[1])
    etiquetas = pd.read_csv(ARCHIVOS_CSV[2])

    columnas = {
        ARCHIVOS_CSV[0]: {"id", "particion"},
        ARCHIVOS_CSV[1]: {"id_punto", "recorte", "px", "py"},
        ARCHIVOS_CSV[2]: {"id_punto", "recorte", "px", "py", "clase"},
    }
    problemas = []
    for ruta, requeridas in columnas.items():
        df = pd.read_csv(ruta, nrows=0)
        ausentes = requeridas.difference(df.columns)
        if ausentes:
            problemas.append(f"{ruta.name}: faltan columnas {sorted(ausentes)}")

    if problemas:
        for problema in problemas:
            print(f"[ERROR] {problema}")
        return 1

    recortes_ids = recortes["id"].dropna().astype(str).tolist()
    faltan_tiffs = [
        recorte_id
        for recorte_id in recortes_ids
        if not (RECORTES_DIR / f"{recorte_id}.tif").is_file()
    ]
    if faltan_tiffs:
        print(f"[FALTA] GeoTIFF para {len(faltan_tiffs)} recortes.")
        print("  " + ", ".join(faltan_tiffs[:10]))
        return 1

    if recortes_ids:
        ruta_ejemplo = RECORTES_DIR / f"{recortes_ids[0]}.tif"
        with rasterio.open(ruta_ejemplo) as src:
            print(f"[OK] Recortes: {len(recortes_ids)}")
            print(
                f"     Ejemplo: {src.width}x{src.height}, "
                f"{src.count} bandas, CRS={src.crs}"
            )

    pts = puntos.merge(
        etiquetas[["recorte", "px", "py", "clase"]],
        on=["recorte", "px", "py"],
        how="left",
    )
    print(f"[INFO] Puntos con etiqueta: {pts['clase'].notna().sum()} / {len(pts)}")
    print(f"[INFO] Particiones: {recortes['particion'].value_counts().to_dict()}")
    print("[OK] Insumos de las etapas 6 y 7 disponibles.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
