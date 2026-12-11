"""
Verificación rápida de que la estructura de datos es correcta para etapas 6 y 7.
Ejecuta: python codigo/verificar_datos.py
"""

from pathlib import Path
import pandas as pd
import rasterio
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

def main():
    print("[INFO] Verificando estructura de datos...\n")

    # 1. Archivos CSV requeridos
    archivos_csv = [
        "recortes.csv",
        "puntos.csv",
        "etiquetas_Esteban.csv"
    ]
    for f in archivos_csv:
        ruta = ETIQUETAS / f
        if ruta.exists():
            df = pd.read_csv(ruta)
            print(f"[OK] {f}: {len(df)} filas, columnas: {list(df.columns)}")
        else:
            print(f"[FALTA] {f}: NO ENCONTRADO en {ruta}")

    # 2. Recortes TIFF
    tiffs = list(RECORTES_DIR.glob("*.tif"))
    print(f"\n[INFO] Recortes TIFF encontrados: {len(tiffs)}")
    if tiffs:
        # Verificar uno
        with rasterio.open(tiffs[0]) as src:
            print(f"   Ejemplo {tiffs[0].name}: {src.width}x{src.height}, {src.count} bandas, dtype={src.dtypes[0]}")
            print(f"   CRS: {src.crs}, Transform: {src.transform}")
            print(f"   Descripciones: {src.descriptions}")

    # 3. Particiones en recortes.csv
    if (ETIQUETAS / "recortes.csv").exists():
        df_rec = pd.read_csv(ETIQUETAS / "recortes.csv")
        print(f"\n[INFO] Particiones en recortes.csv:")
        print(df_rec["particion"].value_counts())
        print(f"\n   Motivos:")
        print(df_rec["motivo"].value_counts())

    # 4. Clases en etiquetas_Esteban.csv
    if (ETIQUETAS / "etiquetas_Esteban.csv").exists():
        df_etq = pd.read_csv(ETIQUETAS / "etiquetas_Esteban.csv")
        print(f"\n[INFO] Clases en etiquetas_Esteban.csv:")
        print(df_etq["clase"].value_counts())

    # 5. Unir puntos + etiquetas
    if all((ETIQUETAS / f).exists() for f in ["puntos.csv", "etiquetas_Esteban.csv", "recortes.csv"]):
        pts = pd.read_csv(ETIQUETAS / "puntos.csv")
        etq = pd.read_csv(ETIQUETAS / "etiquetas_Esteban.csv")
        rec = pd.read_csv(ETIQUETAS / "recortes.csv")

        merged = pts.merge(etq[["recorte", "px", "py", "clase"]],
                           on=["recorte", "px", "py"], how="left")
        merged = merged.merge(rec[["id", "particion", "motivo"]],
                              left_on="recorte", right_on="id", how="left")

        print(f"\n[INFO] Puntos con etiqueta: {merged['clase'].notna().sum()} / {len(merged)}")
        print(f"   Distribución por clase:")
        print(merged["clase"].value_counts(dropna=False))
        print(f"\n   Por partición:")
        print(merged.groupby(["particion", "clase"]).size().unstack(fill_value=0))

    print("\n[OK] Verificación completada.")


if __name__ == "__main__":
    main()