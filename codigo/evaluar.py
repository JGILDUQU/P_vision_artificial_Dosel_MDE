"""Estructura inicial para la evaluación de la etapa 8.

Ejecutar desde la raíz del proyecto con:
    python codigo/evaluar.py

Las rutas del proyecto se resuelven desde la ubicación de este archivo.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

if __package__:
    from .rutas import DATA_ROOT, PROJECT_ROOT
else:
    from rutas import DATA_ROOT, PROJECT_ROOT


@dataclass(frozen=True)
class EvaluationPaths:
    """Ubicaciones de los insumos y productos de la etapa 8."""

    crops_csv: Path
    labels_csv: Path
    crops_dir: Path
    masks_dir: Path
    ndvi_threshold: Path
    unet_checkpoint: Path
    metrics_csv: Path
    mask_areas_csv: Path
    figures_dir: Path
    confusion_matrix_figure: Path

    @classmethod
    def from_project_root(cls, root: Path = PROJECT_ROOT) -> "EvaluationPaths":
        root = root.resolve()
        data_root = DATA_ROOT if root == PROJECT_ROOT else root
        results_dir = root / "resultados"
        masks_dir = (
            data_root / "etiquetas" / "mascaras" / "SegmentationClass"
        )
        if not masks_dir.is_dir():
            masks_dir = data_root / "datos" / "mascaras" / "SegmentationClass"
        return cls(
            crops_csv=data_root / "etiquetas" / "recortes.csv",
            labels_csv=data_root / "etiquetas" / "etiquetas_Esteban.csv",
            crops_dir=data_root / "etiquetas" / "recortes",
            masks_dir=masks_dir,
            ndvi_threshold=results_dir / "umbral_ndvi.txt",
            unet_checkpoint=root / "modelos" / "unet_dosel.pt",
            metrics_csv=results_dir / "metricas.csv",
            mask_areas_csv=results_dir / "area_mascaras.csv",
            figures_dir=results_dir / "figuras",
            confusion_matrix_figure=(
                results_dir / "figuras" / "matriz_confusion.png"
            ),
        )


def get_test_crop_ids(crops_csv: Path) -> list[str]:
    """Lee los identificadores de los recortes de prueba desde recortes.csv."""
    with crops_csv.open("r", newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        required_columns = {"id", "particion"}
        if reader.fieldnames is None or not required_columns.issubset(reader.fieldnames):
            raise ValueError(
                f"{crops_csv} debe contener las columnas 'id' y 'particion'."
            )
        crop_ids = [
            row["id"]
            for row in reader
            if row["particion"] == "prueba" and row["id"]
        ]

    if not crop_ids:
        raise ValueError(f"No se encontraron recortes de prueba en {crops_csv}.")
    return crop_ids


def validate_inputs(paths: EvaluationPaths, include_masks: bool = False) -> list[Path]:
    """Devuelve los insumos faltantes para la modalidad solicitada."""
    required_files = [
        paths.crops_csv,
        paths.labels_csv,
        paths.ndvi_threshold,
        paths.unet_checkpoint,
    ]
    missing = [path for path in required_files if not path.is_file()]

    if not paths.crops_dir.is_dir():
        missing.append(paths.crops_dir)
    if include_masks and paths.crops_csv.is_file():
        if not paths.masks_dir.is_dir():
            missing.append(paths.masks_dir)
        else:
            missing.extend(
                paths.masks_dir / f"{crop_id}.png"
                for crop_id in get_test_crop_ids(paths.crops_csv)
                if not (paths.masks_dir / f"{crop_id}.png").is_file()
            )

    return missing


def load_unet(checkpoint_path: Path):
    """Crea la U-Net con encoder_weights=None y carga pesos y normalización."""
    raise NotImplementedError("Falta implementar la carga del modelo U-Net.")


def load_ndvi_threshold(threshold_path: Path) -> float:
    """Lee el umbral de Otsu producido en la etapa 6."""
    raise NotImplementedError("Falta implementar la lectura del umbral NDVI.")


def predict_ndvi(crop_path: Path, threshold: float):
    """Genera la máscara binaria NDVI, clasificando dosel si NDVI > umbral."""
    raise NotImplementedError("Falta implementar la predicción NDVI de la etapa 8.")


def predict_unet(crop_path: Path, model: object):
    """Normaliza, aplica softmax y genera la máscara binaria U-Net."""
    raise NotImplementedError("Falta implementar la inferencia U-Net de la etapa 8.")


def evaluate_points(
    predictions: Sequence[object],
    labels_csv: Path,
    crops_csv: Path,
) -> list[dict[str, object]]:
    """Evalúa puntos seguros y resume falsos positivos NDVI asociados al pasto."""
    raise NotImplementedError("Falta implementar la evaluación por puntos.")


def evaluate_masks(
    predictions: Sequence[object],
    masks_dir: Path,
    crops_csv: Path,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Calcula métricas agregadas y áreas reales/predichas por recorte."""
    raise NotImplementedError("Falta implementar la evaluación por máscaras.")


def create_comparison_figures(
    predictions: Sequence[object],
    crops_csv: Path,
    figures_dir: Path,
    masks_dir: Path | None = None,
) -> None:
    """Guarda de 6 a 8 comparaciones RGB, NDVI, U-Net y máscara manual."""
    raise NotImplementedError("Falta implementar la generación de figuras.")


def create_confusion_matrix_figure(
    point_metrics: Sequence[dict[str, object]],
    output_path: Path,
) -> None:
    """Guarda las matrices de confusión de ambos métodos en los puntos."""
    raise NotImplementedError("Falta implementar la figura de matrices de confusión.")


def save_metrics(rows: Sequence[dict[str, object]], output_path: Path) -> None:
    """Guarda método, referencia, n y métricas de evaluación."""
    raise NotImplementedError("Falta implementar la escritura de metricas.csv.")


def save_mask_areas(rows: Sequence[dict[str, object]], output_path: Path) -> None:
    """Guarda el porcentaje de dosel real y predicho por recorte con máscara."""
    raise NotImplementedError("Falta implementar la escritura de area_mascaras.csv.")


def run_evaluation(paths: EvaluationPaths, include_masks: bool = False) -> None:
    missing = validate_inputs(paths, include_masks=include_masks)
    if missing:
        formatted = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(
            "No se puede iniciar la evaluación; faltan estos insumos:\n" + formatted
        )

    raise NotImplementedError(
        "La estructura está preparada, pero la evaluación aún no está implementada. "
        "Completa primero las etapas 6 y 7 y conecta sus formatos de salida."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluación de NDVI + Otsu y U-Net (etapa 8)."
    )
    parser.add_argument(
        "--con-mascaras",
        action="store_true",
        help="Exige las máscaras de la etapa 5 para incluir evaluación por píxel.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = EvaluationPaths.from_project_root()
    try:
        run_evaluation(paths, include_masks=args.con_mascaras)
    except (FileNotFoundError, NotImplementedError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
