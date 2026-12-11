#!/usr/bin/env python
"""
Ejecutor secuencial de etapas 6 y 7.
Útil para correr todo de una vez en local (etapa 6) y luego etapa 7 en Colab.
"""

import subprocess
import sys
import os
from pathlib import Path

CODIGO = Path(__file__).parent / "codigo"

# Pasar PROYECTO_DATOS a los subprocess si está definido
ENV = os.environ.copy()
if "PROYECTO_DATOS" in ENV:
    print(f"[INFO] Usando PROYECTO_DATOS={ENV['PROYECTO_DATOS']}")

def run_script(script_name, description):
    """Ejecuta un script y reporta resultado"""
    script_path = CODIGO / script_name
    print(f"\n{'='*60}")
    print(f"[INFO] {description}")
    print(f"   Ejecutando: {script_path}")
    print(f"{'='*60}")

    try:
        result = subprocess.run(
            [sys.executable, str(script_path)],
            capture_output=False,  # Mostrar output en tiempo real
            text=True,
            cwd=Path(__file__).parent,
            env=ENV
        )
        if result.returncode == 0:
            print(f"\n[OK] {description} completado exitosamente")
            return True
        else:
            print(f"\n[ERROR] {description} falló (código {result.returncode})")
            return False
    except Exception as e:
        print(f"\n[ERROR] Error ejecutando {script_name}: {e}")
        return False


def main():
    print("[INFO] EJECUTOR ETAPAS 6 Y 7")
    print("="*60)

    # Verificar datos primero
    print("\n[INFO] Paso 0: Verificando datos...")
    run_script("verificar_datos.py", "Verificación de datos")

    # Etapa 6
    print("\n[INFO] Paso 1: Etapa 6 - Línea base NDVI + Otsu")
    ok6 = run_script("linea_base.py", "Etapa 6: NDVI + Otsu")

    if not ok6:
        print("\n⚠️  Etapa 6 falló. Revisa errores antes de continuar.")
        return

    # Etapa 7 - solo avisar, se recomienda Colab
    print("\n" + "="*60)
    print("[INFO] Paso 2: Etapa 7 - Entrenamiento U-Net")
    print("="*60)
    print("""
⚠️  RECOMENDACIÓN: Ejecutar etapa 7 en Google Colab con GPU T4.

Opciones:
  1. Notebook (recomendado para Colab):
     - Sube 'codigo/entrenar_unet.ipynb' a Colab
     - Monta Google Drive
     - Ajusta PROJECT_PATH en la celda 2
     - Ejecuta todas las celdas

  2. Script local (si tienes GPU):
     python codigo/entrenar_unet.py

El script entrenar_unet.py también funciona en local si tienes CUDA.
Tarda ~10 min en T4, más en CPU.
""")

    # Verificar salidas esperadas
    print("\n[INFO] Verificando salidas generadas...")
    RESULTADOS = Path(__file__).parent / "resultados"
    MODELOS = Path(__file__).parent / "modelos"

    esperados_etapa6 = [
        RESULTADOS / "umbral_ndvi.txt",
        RESULTADOS / "linea_base.csv",
        RESULTADOS / "figuras" / "hist_ndvi_entrenamiento.png",
    ]

    print("\nEtapa 6:")
    for f in esperados_etapa6:
        status = "[OK]" if f.exists() else "[FALTA]"
        print(f"  {status} {f.relative_to(Path(__file__).parent)}")

    esperados_etapa7 = [
        MODELOS / "unet_dosel.pt",
        RESULTADOS / "entrenamiento.csv",
        RESULTADOS / "figuras" / "curva_entrenamiento.png",
    ]

    print("\nEtapa 7 (se generan al ejecutar en Colab/local):")
    for f in esperados_etapa7:
        status = "[OK]" if f.exists() else "[PENDIENTE]"
        print(f"  {status} {f.relative_to(Path(__file__).parent)}")

    print("\n[OK] Proceso completado. Revisa la carpeta 'resultados/' y 'modelos/'.")


if __name__ == "__main__":
    main()