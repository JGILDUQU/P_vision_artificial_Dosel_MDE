"""Ejecutor opcional de verificación, línea base y entrenamiento."""

import argparse
import subprocess
import sys

if __package__:
    from .rutas import PROJECT_ROOT
else:
    from rutas import PROJECT_ROOT

CODIGO = PROJECT_ROOT / "codigo"


def run_script(script_name: str, description: str) -> bool:
    script_path = CODIGO / script_name
    print(f"\n[INFO] {description}: {script_path.relative_to(PROJECT_ROOT)}")
    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=PROJECT_ROOT,
        check=False,
    )
    if result.returncode:
        print(f"[ERROR] {description} falló (código {result.returncode}).")
        return False
    print(f"[OK] {description} completado.")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--entrenar",
        action="store_true",
        help="Ejecuta también el entrenamiento U-Net después de la línea base.",
    )
    args = parser.parse_args()

    if not run_script("verificar_datos.py", "Verificación de datos"):
        return 1
    if not run_script("linea_base.py", "Etapa 6: NDVI + Otsu"):
        return 1
    if args.entrenar and not run_script("entrenar_unet.py", "Etapa 7: U-Net"):
        return 1
    if not args.entrenar:
        print(
            "\n[INFO] Para entrenar la U-Net, usa `python codigo/entrenar_unet.py` "
            "o repite con `--entrenar`."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())