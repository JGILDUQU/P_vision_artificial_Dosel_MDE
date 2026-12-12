"""Rutas compartidas del proyecto y de sus datos de entrada."""

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("PROYECTO_DATOS", PROJECT_ROOT)).expanduser().resolve()

DATOS = DATA_ROOT / "datos"
ETIQUETAS = DATA_ROOT / "etiquetas"
RESULTADOS = PROJECT_ROOT / "resultados"
FIGURAS = RESULTADOS / "figuras"
MODELOS = PROJECT_ROOT / "modelos"
