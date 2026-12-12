"""Evaluación de NDVI + Otsu y U-Net en los recortes de prueba."""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import torch
from PIL import Image
from matplotlib.colors import ListedColormap

if __package__:
    from .rutas import DATA_ROOT, PROJECT_ROOT
else:
    from rutas import DATA_ROOT, PROJECT_ROOT

PIXEL_AREA_M2 = 0.1024
FIXED_NDVI_THRESHOLD = 0.29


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
        masks_dir = data_root / "etiquetas" / "mascaras" / "SegmentationClass"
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
            confusion_matrix_figure=results_dir / "figuras" / "matriz_confusion.png",
        )


@dataclass(frozen=True)
class LoadedUNet:
    model: torch.nn.Module
    mean: np.ndarray
    std: np.ndarray
    device: torch.device


@dataclass(frozen=True)
class CropPrediction:
    crop_id: str
    rgb: np.ndarray
    ndvi: np.ndarray
    valid: np.ndarray
    ndvi_otsu: np.ndarray
    ndvi_fixed: np.ndarray
    unet: np.ndarray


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
    required_files = (
        paths.crops_csv,
        paths.labels_csv,
        paths.ndvi_threshold,
        paths.unet_checkpoint,
    )
    missing = [path for path in required_files if not path.is_file()]
    if not paths.crops_dir.is_dir():
        missing.append(paths.crops_dir)

    if paths.crops_csv.is_file():
        crop_ids = get_test_crop_ids(paths.crops_csv)
        missing.extend(
            paths.crops_dir / f"{crop_id}.tif"
            for crop_id in crop_ids
            if not (paths.crops_dir / f"{crop_id}.tif").is_file()
        )
        if include_masks:
            if not paths.masks_dir.is_dir():
                missing.append(paths.masks_dir)
            else:
                missing.extend(
                    paths.masks_dir / f"{crop_id}.png"
                    for crop_id in crop_ids
                    if not (paths.masks_dir / f"{crop_id}.png").is_file()
                )
    return missing


def load_unet(checkpoint_path: Path) -> LoadedUNet:
    """Carga el modelo y las estadísticas de normalización del checkpoint."""
    try:
        import segmentation_models_pytorch as smp
    except ImportError as error:
        raise ImportError("Instala: pip install segmentation-models-pytorch") from error

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError(f"El checkpoint no tiene un state_dict válido: {checkpoint_path}")

    mean = np.asarray(checkpoint.get("mean"), dtype=np.float32)
    std = np.asarray(checkpoint.get("std"), dtype=np.float32)
    if mean.shape != (4,) or std.shape != (4,):
        raise ValueError("El checkpoint debe incluir media y desviación de 4 bandas.")
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError("El checkpoint contiene estadísticas de normalización inválidas.")

    model = smp.Unet(
        encoder_name=checkpoint.get("encoder", "resnet18"),
        encoder_weights=None,
        in_channels=4,
        classes=2,
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return LoadedUNet(model=model, mean=mean, std=std, device=device)


def load_ndvi_threshold(threshold_path: Path) -> float:
    """Lee y valida el umbral NDVI producido en la etapa 6."""
    try:
        threshold = float(threshold_path.read_text(encoding="utf-8").strip())
    except ValueError as error:
        raise ValueError(f"Umbral NDVI inválido en {threshold_path}.") from error
    if not math.isfinite(threshold) or not -1 <= threshold <= 1:
        raise ValueError(f"Umbral NDVI fuera del rango [-1, 1]: {threshold}")
    return threshold


def _read_crop(crop_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with rasterio.open(crop_path) as source:
        if source.count < 4:
            raise ValueError(f"{crop_path} debe tener cuatro bandas; tiene {source.count}.")
        image = source.read((1, 2, 3, 4)).astype(np.float32) / 255.0

    valid = np.any(image != 0, axis=0)
    red, nir = image[0], image[3]
    denominator = red + nir
    ndvi_valid = valid & (denominator > 0)
    ndvi = np.zeros_like(denominator, dtype=np.float32)
    np.divide(nir - red, denominator, out=ndvi, where=ndvi_valid)
    return image, valid, ndvi


def _predict_ndvi(image: np.ndarray, threshold: float) -> np.ndarray:
    valid = np.any(image != 0, axis=0)
    denominator = image[0] + image[3]
    valid &= denominator > 0
    ndvi = np.zeros_like(denominator, dtype=np.float32)
    np.divide(image[3] - image[0], denominator, out=ndvi, where=valid)
    return (ndvi > threshold) & valid


def predict_ndvi(crop_path: Path, threshold: float) -> np.ndarray:
    """Genera una máscara NDVI, excluyendo píxeles sin datos."""
    image, _, _ = _read_crop(crop_path)
    return _predict_ndvi(image, threshold)


def _predict_unet(image: np.ndarray, loaded: LoadedUNet) -> np.ndarray:
    normalized = (image - loaded.mean[:, None, None]) / loaded.std[:, None, None]
    tensor = torch.from_numpy(np.ascontiguousarray(normalized[None])).to(loaded.device)
    with torch.inference_mode():
        probability = torch.softmax(loaded.model(tensor), dim=1)[0, 1]
    return (probability > 0.5).cpu().numpy()


def predict_unet(crop_path: Path, model: LoadedUNet) -> np.ndarray:
    """Normaliza, aplica softmax y genera la máscara binaria U-Net."""
    image, valid, _ = _read_crop(crop_path)
    return _predict_unet(image, model) & valid


def _confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int, int]:
    y_true = np.asarray(y_true, dtype=bool).ravel()
    y_pred = np.asarray(y_pred, dtype=bool).ravel()
    tp = int(np.count_nonzero(y_true & y_pred))
    fp = int(np.count_nonzero(~y_true & y_pred))
    fn = int(np.count_nonzero(y_true & ~y_pred))
    tn = int(np.count_nonzero(~y_true & ~y_pred))
    return tn, fp, fn, tp


def _metric_row(
    method: str,
    partition: str,
    group: str,
    reference: str,
    counts: tuple[int, int, int, int],
) -> dict[str, object]:
    tn, fp, fn, tp = counts
    n = tn + fp + fn + tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    accuracy = (tp + tn) / n if n else 0.0
    if n:
        observed = accuracy
        expected = (
            (tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)
        ) / (n * n)
        kappa = (observed - expected) / (1 - expected) if expected < 1 else 0.0
    else:
        kappa = 0.0
    return {
        "metodo": method,
        "particion": partition,
        "grupo": group,
        "referencia": reference,
        "n": n,
        "exactitud": accuracy,
        "precision": precision,
        "sensibilidad": sensitivity,
        "F1": f1,
        "IoU": iou,
        "kappa": kappa,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
    }


def evaluate_points(
    predictions: Sequence[CropPrediction],
    labels_csv: Path,
    crops_csv: Path,
) -> list[dict[str, object]]:
    """Evalúa NDVI y U-Net en puntos seguros de prueba y en puntos de pasto."""
    labels = pd.read_csv(labels_csv, dtype={"recorte": str})
    crops = pd.read_csv(crops_csv, dtype={"id": str})
    required_labels = {"recorte", "px", "py", "clase"}
    if not required_labels.issubset(labels.columns):
        raise ValueError(f"{labels_csv} debe incluir {sorted(required_labels)}.")
    if not {"id", "particion", "motivo"}.issubset(crops.columns):
        raise ValueError(f"{crops_csv} debe incluir id, particion y motivo.")

    metadata = crops[["id", "particion", "motivo"]].rename(columns={"id": "recorte"})
    points = labels.merge(metadata, on="recorte", how="left", validate="many_to_one")
    points = points[
        (points["particion"] == "prueba")
        & points["clase"].isin(["dosel", "no_dosel"])
    ].copy()
    if points.empty:
        raise ValueError("No hay puntos seguros etiquetados en la partición de prueba.")

    prediction_by_id = {prediction.crop_id: prediction for prediction in predictions}
    missing = sorted(set(points["recorte"]) - prediction_by_id.keys())
    if missing:
        raise ValueError(f"Faltan predicciones para recortes de prueba: {missing}")

    groups = [("prueba", points)]
    grass_points = points[points["motivo"] == "pasto"]
    if not grass_points.empty:
        groups.append(("prueba_pasto", grass_points))

    methods = (
        ("NDVI_Otsu", "ndvi_otsu"),
        ("NDVI_0.29", "ndvi_fixed"),
        ("U-Net", "unet"),
    )
    rows = []
    for group_name, group in groups:
        y_true = group["clase"].eq("dosel").to_numpy()
        rows_idx = group["recorte"].to_numpy()
        ys = group["py"].to_numpy(dtype=int)
        xs = group["px"].to_numpy(dtype=int)
        for method, prediction_field in methods:
            y_pred = np.fromiter(
                (
                    getattr(prediction_by_id[crop_id], prediction_field)[y, x]
                    for crop_id, y, x in zip(rows_idx, ys, xs)
                ),
                dtype=bool,
                count=len(group),
            )
            rows.append(
                _metric_row(
                    method,
                    "prueba",
                    group_name,
                    "puntos",
                    _confusion_counts(y_true, y_pred),
                )
            )
    return rows


def _read_manual_mask(mask_path: Path, expected_shape: tuple[int, int]) -> np.ndarray:
    with Image.open(mask_path) as image:
        rgb = np.asarray(image.convert("RGB"))
    if rgb.shape[:2] != expected_shape:
        raise ValueError(
            f"La máscara {mask_path} tiene tamaño {rgb.shape[:2]}, "
            f"se esperaba {expected_shape}."
        )
    return np.any(rgb != 0, axis=2)


def evaluate_masks(
    predictions: Sequence[CropPrediction],
    masks_dir: Path,
    crops_csv: Path,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Calcula métricas agregadas y áreas reales/predichas por recorte."""
    crop_ids = set(get_test_crop_ids(crops_csv))
    selected = [prediction for prediction in predictions if prediction.crop_id in crop_ids]
    methods = (
        ("NDVI_Otsu", "ndvi_otsu"),
        ("NDVI_0.29", "ndvi_fixed"),
        ("U-Net", "unet"),
    )
    totals = {method: [0, 0, 0, 0] for method, _ in methods}
    area_rows = []
    found = 0

    for prediction in selected:
        mask_path = masks_dir / f"{prediction.crop_id}.png"
        if not mask_path.is_file():
            continue
        found += 1
        reference = _read_manual_mask(mask_path, prediction.valid.shape)
        valid = prediction.valid
        y_true = reference[valid]
        n_valid = int(valid.sum())
        real_pixels = int(y_true.sum())
        row: dict[str, object] = {
            "recorte": prediction.crop_id,
            "pixeles_validos": n_valid,
            "area_real_m2": real_pixels * PIXEL_AREA_M2,
            "dosel_real_pct": 100 * real_pixels / n_valid if n_valid else 0.0,
        }

        for method, field in methods:
            predicted = getattr(prediction, field)[valid]
            counts = _confusion_counts(y_true, predicted)
            totals[method] = [
                total + count for total, count in zip(totals[method], counts)
            ]
            pixels = int(predicted.sum())
            area_m2 = pixels * PIXEL_AREA_M2
            row[f"area_{method}_m2"] = area_m2
            row[f"dosel_{method}_pct"] = (
                100 * pixels / n_valid if n_valid else 0.0
            )
            row[f"diferencia_{method}_m2"] = area_m2 - row["area_real_m2"]
        area_rows.append(row)

    if not found:
        raise ValueError(f"No se encontraron máscaras PNG en {masks_dir}.")
    rows = [
        _metric_row(
            method,
            "prueba",
            "todos_con_mascara",
            "mascaras",
            tuple(counts),
        )
        for method, counts in totals.items()
    ]
    return rows, area_rows


def _choose_figure_ids(crops_csv: Path, limit: int = 8) -> list[str]:
    crops = pd.read_csv(crops_csv, dtype={"id": str})
    test = crops[crops["particion"] == "prueba"].copy()
    if test.empty:
        return []
    chosen: list[str] = []
    if "motivo" in test.columns and "pasto" in test.columns:
        grass = test[test["motivo"] == "pasto"].sort_values(
            "pasto", ascending=False, kind="stable"
        )
        chosen.extend(grass["id"].astype(str).head(limit // 2).tolist())

    remaining = test[~test["id"].astype(str).isin(chosen)].sort_values("id")
    needed = min(limit - len(chosen), len(remaining))
    if needed:
        positions = np.linspace(0, len(remaining) - 1, needed, dtype=int)
        chosen.extend(remaining.iloc[positions]["id"].astype(str).tolist())
    return chosen[:limit]


def create_comparison_figures(
    predictions: Sequence[CropPrediction],
    crops_csv: Path,
    figures_dir: Path,
    masks_dir: Path | None = None,
) -> None:
    """Guarda comparaciones RGB, NDVI + Otsu, U-Net y máscara manual."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    by_id = {prediction.crop_id: prediction for prediction in predictions}
    color_map = ListedColormap(["#292929", "#2f7d4a"])
    for crop_id in _choose_figure_ids(crops_csv):
        prediction = by_id.get(crop_id)
        if prediction is None:
            continue
        figure, axes = plt.subplots(1, 4, figsize=(16, 4))
        axes[0].imshow(np.clip(prediction.rgb, 0, 1))
        axes[0].set_title("Ortofoto RGB")
        axes[1].imshow(prediction.ndvi_otsu, cmap=color_map, vmin=0, vmax=1)
        axes[1].set_title("NDVI + Otsu")
        axes[2].imshow(prediction.unet, cmap=color_map, vmin=0, vmax=1)
        axes[2].set_title("U-Net")
        mask_path = masks_dir / f"{crop_id}.png" if masks_dir else None
        if mask_path is not None and mask_path.is_file():
            manual = _read_manual_mask(mask_path, prediction.valid.shape)
            axes[3].imshow(manual, cmap=color_map, vmin=0, vmax=1)
            axes[3].set_title("Máscara manual")
        else:
            axes[3].text(0.5, 0.5, "Sin máscara manual", ha="center", va="center")
            axes[3].set_title("Referencia")
        for axis in axes:
            axis.axis("off")
        figure.suptitle(crop_id)
        figure.tight_layout()
        figure.savefig(figures_dir / f"comparacion_{crop_id}.png", dpi=150)
        plt.close(figure)


def create_confusion_matrix_figure(
    point_metrics: Sequence[dict[str, object]],
    output_path: Path,
) -> None:
    """Guarda las matrices de confusión de los métodos en puntos de prueba."""
    rows = [
        row
        for row in point_metrics
        if row["particion"] == "prueba" and row["grupo"] == "prueba"
    ]
    if not rows:
        raise ValueError("No hay métricas de puntos de prueba para la matriz.")
    figure, axes = plt.subplots(1, len(rows), figsize=(4 * len(rows), 4))
    axes = np.atleast_1d(axes)
    for axis, row in zip(axes, rows):
        matrix = np.array([[row["TN"], row["FP"]], [row["FN"], row["TP"]]])
        axis.imshow(matrix, cmap="Blues")
        axis.set_title(str(row["metodo"]))
        axis.set_xticks([0, 1], labels=["No dosel", "Dosel"])
        axis.set_yticks([0, 1], labels=["No dosel", "Dosel"])
        axis.set_xlabel("Predicción")
        axis.set_ylabel("Referencia")
        for (y, x), value in np.ndenumerate(matrix):
            axis.text(x, y, str(value), ha="center", va="center")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def save_metrics(rows: Sequence[dict[str, object]], output_path: Path) -> None:
    """Guarda métodos, particiones, referencias y métricas."""
    if not rows:
        raise ValueError("No hay métricas para guardar.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "metodo", "particion", "grupo", "referencia", "n", "exactitud",
        "precision", "sensibilidad", "F1", "IoU", "kappa", "TN", "FP", "FN", "TP",
    ]
    pd.DataFrame(rows).reindex(columns=columns).round(4).to_csv(
        output_path, index=False
    )


def save_mask_areas(rows: Sequence[dict[str, object]], output_path: Path) -> None:
    """Guarda áreas reales y estimadas por cada recorte con máscara."""
    if not rows:
        raise ValueError("No hay áreas de máscaras para guardar.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).round(4).to_csv(output_path, index=False)


def run_evaluation(
    paths: EvaluationPaths,
    include_masks: bool | None = None,
) -> None:
    if include_masks is None:
        include_masks = paths.masks_dir.is_dir()
    missing = validate_inputs(paths, include_masks=include_masks)
    if missing:
        formatted = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(
            "No se puede iniciar la evaluación; faltan estos insumos:\n" + formatted
        )

    model = load_unet(paths.unet_checkpoint)
    threshold = load_ndvi_threshold(paths.ndvi_threshold)
    predictions = []
    for crop_id in get_test_crop_ids(paths.crops_csv):
        crop_path = paths.crops_dir / f"{crop_id}.tif"
        image, valid, ndvi = _read_crop(crop_path)
        unet = _predict_unet(image, model) & valid
        predictions.append(
            CropPrediction(
                crop_id=crop_id,
                rgb=np.moveaxis(image[:3], 0, -1),
                ndvi=ndvi,
                valid=valid,
                ndvi_otsu=_predict_ndvi(image, threshold),
                ndvi_fixed=_predict_ndvi(image, FIXED_NDVI_THRESHOLD),
                unet=unet,
            )
        )

    point_rows = evaluate_points(predictions, paths.labels_csv, paths.crops_csv)
    metric_rows = list(point_rows)
    area_rows = []
    if include_masks:
        mask_rows, area_rows = evaluate_masks(
            predictions, paths.masks_dir, paths.crops_csv
        )
        metric_rows.extend(mask_rows)
        save_mask_areas(area_rows, paths.mask_areas_csv)

    save_metrics(metric_rows, paths.metrics_csv)
    create_confusion_matrix_figure(point_rows, paths.confusion_matrix_figure)
    create_comparison_figures(
        predictions,
        paths.crops_csv,
        paths.figures_dir,
        paths.masks_dir if include_masks else None,
    )
    print(f"Métricas guardadas en {paths.metrics_csv}")
    if include_masks:
        print(f"Áreas con máscaras guardadas en {paths.mask_areas_csv}")
    print(pd.DataFrame(metric_rows).to_string(index=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluación de NDVI + Otsu y U-Net (etapa 8)."
    )
    mask_options = parser.add_mutually_exclusive_group()
    mask_options.add_argument(
        "--con-mascaras",
        dest="include_masks",
        action="store_true",
        help="Exige máscaras para incluir la evaluación por píxel.",
    )
    mask_options.add_argument(
        "--sin-mascaras",
        dest="include_masks",
        action="store_false",
        help="Evalúa solo los puntos, aunque existan máscaras.",
    )
    parser.set_defaults(include_masks=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = EvaluationPaths.from_project_root()
    try:
        run_evaluation(paths, include_masks=args.include_masks)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
