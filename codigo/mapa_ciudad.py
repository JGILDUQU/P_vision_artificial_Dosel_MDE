"""Predicción de dosel por mosaico y resumen urbano por comuna (etapa 9)."""

from __future__ import annotations

import argparse
import json
import math
import unicodedata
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
from matplotlib.colors import ListedColormap
from rasterio.features import rasterize
from rasterio.enums import Resampling
from rasterio.transform import rowcol
from tqdm import tqdm

if __package__:
    from .evaluar import LoadedUNet, load_ndvi_threshold, load_unet
    from .rutas import DATA_ROOT, PROJECT_ROOT
else:
    from evaluar import LoadedUNet, load_ndvi_threshold, load_unet
    from rutas import DATA_ROOT, PROJECT_ROOT

MOSAIC_COUNT = 304
MOSAIC_SIZE = 2000
WINDOW_SIZE = 512
WINDOW_OFFSETS = (0, 512, 1024, 1488)
PIXEL_AREA_M2 = 0.1024
NODATA_VALUE = 255
MAP_DOWNSAMPLE = 10


@dataclass(frozen=True)
class MapPaths:
    """Ubicaciones de las entradas y productos de la etapa 9."""

    mosaics_dir: Path
    mosaic_index_csv: Path
    communes_geojson: Path
    trees_csv: Path
    unet_checkpoint: Path
    ndvi_threshold: Path
    canopy_dir: Path
    commune_summary_csv: Path
    city_map_figure: Path
    commune_chart_figure: Path

    @classmethod
    def from_project_root(cls, root: Path = PROJECT_ROOT) -> "MapPaths":
        root = root.resolve()
        data_root = DATA_ROOT if root == PROJECT_ROOT else root
        results_dir = root / "resultados"
        figures_dir = results_dir / "figuras"
        return cls(
            mosaics_dir=data_root / "datos" / "orto32",
            mosaic_index_csv=data_root / "datos" / "indice_mosaicos.csv",
            communes_geojson=data_root / "datos" / "comunas.geojson",
            trees_csv=data_root / "datos" / "arboles_medellin_urbano.csv",
            unet_checkpoint=root / "modelos" / "unet_dosel.pt",
            ndvi_threshold=results_dir / "umbral_ndvi.txt",
            canopy_dir=results_dir / "dosel",
            commune_summary_csv=results_dir / "dosel_por_comuna.csv",
            city_map_figure=figures_dir / "mapa_dosel.png",
            commune_chart_figure=figures_dir / "dosel_por_comuna.png",
        )


def get_window_origins() -> tuple[tuple[int, int], ...]:
    """Devuelve las 16 (fila, columna) iniciales usadas por mosaico."""
    return tuple(
        (row, column)
        for row in WINDOW_OFFSETS
        for column in WINDOW_OFFSETS
    )


def validate_inputs(paths: MapPaths) -> list[str]:
    """Describe los insumos faltantes o incompletos para procesar la ciudad."""
    required_files = (
        paths.mosaic_index_csv,
        paths.communes_geojson,
        paths.trees_csv,
        paths.unet_checkpoint,
        paths.ndvi_threshold,
    )
    problems = [
        f"Falta el archivo requerido: {path}"
        for path in required_files
        if not path.is_file()
    ]
    if not paths.mosaics_dir.is_dir():
        problems.append(f"Falta la carpeta de mosaicos: {paths.mosaics_dir}")
    else:
        mosaic_paths = tuple(paths.mosaics_dir.glob("*.tif"))
        if len(mosaic_paths) != MOSAIC_COUNT:
            problems.append(
                f"Se esperaban {MOSAIC_COUNT} mosaicos GeoTIFF en "
                f"{paths.mosaics_dir}, pero se encontraron {len(mosaic_paths)}."
            )
    if paths.mosaic_index_csv.is_file():
        index = pd.read_csv(paths.mosaic_index_csv, dtype={"mosaico": str})
        required_columns = {"mosaico", "xmin", "ymin", "xmax", "ymax"}
        if not required_columns.issubset(index.columns):
            problems.append(
                f"{paths.mosaic_index_csv} debe incluir "
                f"{sorted(required_columns)}."
            )
        elif len(index) != MOSAIC_COUNT or index["mosaico"].duplicated().any():
            problems.append(
                f"{paths.mosaic_index_csv} debe tener {MOSAIC_COUNT} mosaicos únicos."
            )
    return problems


def _accumulate_batch(
    loaded: LoadedUNet,
    batch: list[tuple[int, int, np.ndarray, np.ndarray]],
    probability_sum: np.ndarray,
    prediction_count: np.ndarray,
) -> None:
    images = torch.from_numpy(
        np.stack([item[3] for item in batch]).astype(np.float32, copy=False)
    ).to(loaded.device)
    with torch.inference_mode():
        probabilities = torch.softmax(loaded.model(images), dim=1)[:, 1]
    probabilities = probabilities.float().cpu().numpy()

    for (row, column, valid, _), probability in zip(batch, probabilities):
        row_slice = slice(row, row + WINDOW_SIZE)
        column_slice = slice(column, column + WINDOW_SIZE)
        target_sum = probability_sum[row_slice, column_slice]
        target_count = prediction_count[row_slice, column_slice]
        target_sum[valid] += probability[valid]
        target_count[valid] += 1


def process_mosaic(
    mosaic_path: Path,
    model: LoadedUNet,
    threshold: float,
    output_dir: Path | None = None,
) -> Path:
    """Predice U-Net y NDVI, promedia probabilidades en las ventanas solapadas."""
    with rasterio.open(mosaic_path) as source:
        if source.count < 4:
            raise ValueError(f"{mosaic_path} debe tener cuatro bandas.")
        if (source.height, source.width) != (MOSAIC_SIZE, MOSAIC_SIZE):
            raise ValueError(
                f"{mosaic_path} debe medir {MOSAIC_SIZE}x{MOSAIC_SIZE}; "
                f"mide {source.width}x{source.height}."
            )
        image = source.read((1, 2, 3, 4))
        profile = source.profile.copy()

    valid = np.any(image != 0, axis=0)
    red = image[0].astype(np.float32)
    nir = image[3].astype(np.float32)
    denominator = red + nir
    denominator_valid = valid & (denominator > 0)
    ndvi = np.zeros_like(denominator, dtype=np.float32)
    np.divide(nir - red, denominator, out=ndvi, where=denominator_valid)

    probability_sum = np.zeros((MOSAIC_SIZE, MOSAIC_SIZE), dtype=np.float32)
    prediction_count = np.zeros((MOSAIC_SIZE, MOSAIC_SIZE), dtype=np.uint8)
    batch_size = 4 if model.device.type == "cuda" else 1
    batch: list[tuple[int, int, np.ndarray, np.ndarray]] = []

    for row, column in get_window_origins():
        crop = image[
            :,
            row : row + WINDOW_SIZE,
            column : column + WINDOW_SIZE,
        ].astype(np.float32) / 255.0
        crop_valid = valid[
            row : row + WINDOW_SIZE,
            column : column + WINDOW_SIZE,
        ]
        normalized = (crop - model.mean[:, None, None]) / model.std[:, None, None]
        batch.append((row, column, crop_valid, normalized))
        if len(batch) == batch_size:
            _accumulate_batch(model, batch, probability_sum, prediction_count)
            batch.clear()
    if batch:
        _accumulate_batch(model, batch, probability_sum, prediction_count)

    covered = prediction_count > 0
    if np.any(valid & ~covered):
        raise RuntimeError(f"Hay píxeles válidos sin predicción en {mosaic_path}.")
    mean_probability = np.zeros_like(probability_sum)
    np.divide(
        probability_sum,
        prediction_count,
        out=mean_probability,
        where=covered,
    )

    output = np.full((2, MOSAIC_SIZE, MOSAIC_SIZE), NODATA_VALUE, dtype=np.uint8)
    output[0, valid] = (mean_probability[valid] > 0.5).astype(np.uint8)
    output[1, valid] = (ndvi[valid] > threshold).astype(np.uint8)

    output_dir = output_dir or (PROJECT_ROOT / "resultados" / "dosel")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / mosaic_path.name
    profile.update(
        count=2,
        dtype="uint8",
        nodata=NODATA_VALUE,
        compress="deflate",
        photometric="MINISBLACK",
    )
    with rasterio.open(output_path, "w", **profile) as destination:
        destination.write(output)
        destination.set_band_description(1, "U-Net: dosel")
        destination.set_band_description(2, "NDVI: vegetacion")
    return output_path


def _load_communes(geojson_path: Path) -> list[dict[str, object]]:
    data = json.loads(geojson_path.read_text(encoding="utf-8"))
    communes = []
    for feature in data.get("features", []):
        properties = feature.get("properties", {})
        try:
            code_int = int(str(properties.get("comuna", "")).strip())
        except ValueError:
            continue
        if code_int >= 50:
            continue
        communes.append(
            {
                "code": f"{code_int:02d}",
                "code_int": code_int,
                "name": str(properties.get("nombre") or f"{code_int:02d}"),
                "geometry": feature["geometry"],
            }
        )
    if not communes:
        raise ValueError(f"No hay geometrías de comunas urbanas en {geojson_path}.")
    return communes


def calculate_commune_metrics(
    canopy_paths: Sequence[Path],
    mosaic_index_csv: Path,
    communes_geojson: Path,
) -> list[dict[str, object]]:
    """Acumula píxeles válidos, dosel y vegetación por comuna y área."""
    mosaic_names = set(
        pd.read_csv(mosaic_index_csv, dtype={"mosaico": str})["mosaico"].astype(str)
    )
    communes = _load_communes(communes_geojson)
    shapes = [
        (commune["geometry"], commune["code_int"])
        for commune in communes
    ]
    totals = {
        str(commune["code"]): {
            "pixeles_validos": 0,
            "dosel_unet_pixeles": 0,
            "vegetacion_ndvi_pixeles": 0,
        }
        for commune in communes
    }

    for canopy_path in canopy_paths:
        if canopy_path.stem not in mosaic_names:
            raise ValueError(f"Mosaico no registrado en el índice: {canopy_path.stem}")
        with rasterio.open(canopy_path) as source:
            prediction = source.read()
            zone = rasterize(
                shapes,
                out_shape=(source.height, source.width),
                transform=source.transform,
                fill=0,
                dtype=np.uint8,
                all_touched=False,
            )
        valid = (prediction[0] != NODATA_VALUE) & (prediction[1] != NODATA_VALUE)
        for commune in communes:
            code = str(commune["code"])
            selected = valid & (zone == commune["code_int"])
            totals[code]["pixeles_validos"] += int(selected.sum())
            totals[code]["dosel_unet_pixeles"] += int(
                np.count_nonzero(selected & (prediction[0] == 1))
            )
            totals[code]["vegetacion_ndvi_pixeles"] += int(
                np.count_nonzero(selected & (prediction[1] == 1))
            )

    rows = []
    for commune in communes:
        code = str(commune["code"])
        counts = totals[code]
        valid_pixels = counts["pixeles_validos"]
        rows.append(
            {
                "comuna": code,
                "nombre_comuna": commune["name"],
                **counts,
                "area_km2": valid_pixels * PIXEL_AREA_M2 / 1_000_000,
                "dosel_unet_pct": (
                    100 * counts["dosel_unet_pixeles"] / valid_pixels
                    if valid_pixels
                    else 0.0
                ),
                "vegetacion_ndvi_pct": (
                    100 * counts["vegetacion_ndvi_pixeles"] / valid_pixels
                    if valid_pixels
                    else 0.0
                ),
            }
        )
    return rows


def _normalize_name(value: object) -> str:
    decomposed = unicodedata.normalize("NFKD", str(value))
    ascii_name = decomposed.encode("ascii", "ignore").decode("ascii").casefold()
    return "".join(character for character in ascii_name if character.isalnum())


def evaluate_tree_inventory(
    canopy_paths: Sequence[Path],
    trees_csv: Path,
    mosaic_index_csv: Path | None = None,
    communes_geojson: Path | None = None,
) -> list[dict[str, object]]:
    """Calcula árboles sobre dosel dentro de una ventana de 3 x 3 píxeles."""
    paths = MapPaths.from_project_root()
    communes_geojson = communes_geojson or paths.communes_geojson
    communes = _load_communes(communes_geojson)
    name_to_code = {
        _normalize_name(commune["name"]): str(commune["code"])
        for commune in communes
    }
    laureles_code = name_to_code.get(_normalize_name("Laureles"))
    if laureles_code is not None:
        name_to_code[_normalize_name("Laureles Estadio")] = laureles_code

    trees = pd.read_csv(trees_csv)
    required = {"x", "y", "comuna"}
    if not required.issubset(trees.columns):
        raise ValueError(f"{trees_csv} debe contener las columnas {sorted(required)}.")
    if "OBJECTID" in trees.columns:
        trees = trees.drop_duplicates("OBJECTID")
    trees = trees.dropna(subset=["x", "y", "comuna"]).reset_index(drop=True)
    trees["comuna_code"] = trees["comuna"].map(
        lambda value: name_to_code.get(_normalize_name(value))
    )
    unknown_names = sorted(
        set(trees.loc[trees["comuna_code"].isna(), "comuna"].astype(str))
    )
    if unknown_names:
        print(
            "[AVISO] Se excluyen comunas del inventario sin polígono: "
            + ", ".join(unknown_names[:10])
        )
    trees = trees[trees["comuna_code"].notna()].copy()

    x_values = trees["x"].to_numpy(dtype=np.float64)
    y_values = trees["y"].to_numpy(dtype=np.float64)
    codes = trees["comuna_code"].to_numpy(dtype=str)
    processed = np.zeros(len(trees), dtype=bool)
    counts = {
        str(commune["code"]): {
            "numero_arboles": 0,
            "arboles_dosel_unet": 0,
            "arboles_vegetacion_ndvi": 0,
        }
        for commune in communes
    }

    for canopy_path in canopy_paths:
        with rasterio.open(canopy_path) as source:
            prediction = source.read()
            bounds = source.bounds
            selected = np.flatnonzero(
                ~processed
                & (x_values >= bounds.left)
                & (x_values < bounds.right)
                & (y_values > bounds.bottom)
                & (y_values <= bounds.top)
            )
            if not selected.size:
                continue
            rows, columns = rowcol(
                source.transform,
                x_values[selected],
                y_values[selected],
            )
            rows = np.asarray(rows, dtype=int)
            columns = np.asarray(columns, dtype=int)
            inside = (
                (rows >= 0)
                & (rows < source.height)
                & (columns >= 0)
                & (columns < source.width)
            )
            selected = selected[inside]
            rows, columns = rows[inside], columns[inside]
            processed[selected] = True
            if not selected.size:
                continue

        valid_neighborhood = np.zeros(len(selected), dtype=bool)
        unet_hit = np.zeros(len(selected), dtype=bool)
        ndvi_hit = np.zeros(len(selected), dtype=bool)
        for row_offset in (-1, 0, 1):
            for column_offset in (-1, 0, 1):
                row_idx = rows + row_offset
                column_idx = columns + column_offset
                inside = (
                    (row_idx >= 0)
                    & (row_idx < prediction.shape[1])
                    & (column_idx >= 0)
                    & (column_idx < prediction.shape[2])
                )
                if not inside.any():
                    continue
                unet_values = prediction[
                    0, row_idx[inside], column_idx[inside]
                ]
                ndvi_values = prediction[
                    1, row_idx[inside], column_idx[inside]
                ]
                valid_values = (
                    (unet_values != NODATA_VALUE)
                    & (ndvi_values != NODATA_VALUE)
                )
                indexes = np.flatnonzero(inside)
                valid_neighborhood[indexes] |= valid_values
                unet_hit[indexes] |= unet_values == 1
                ndvi_hit[indexes] |= ndvi_values == 1

        for code in np.unique(codes[selected]):
            in_commune = (codes[selected] == code) & valid_neighborhood
            totals = counts[str(code)]
            totals["numero_arboles"] += int(in_commune.sum())
            totals["arboles_dosel_unet"] += int(
                np.count_nonzero(in_commune & unet_hit)
            )
            totals["arboles_vegetacion_ndvi"] += int(
                np.count_nonzero(in_commune & ndvi_hit)
            )

    rows_out = []
    for commune in communes:
        code = str(commune["code"])
        tree_counts = counts[code]
        number = tree_counts["numero_arboles"]
        rows_out.append(
            {
                "comuna": code,
                **tree_counts,
                "arboles_dosel_unet_pct": (
                    100 * tree_counts["arboles_dosel_unet"] / number
                    if number
                    else 0.0
                ),
                "arboles_vegetacion_ndvi_pct": (
                    100 * tree_counts["arboles_vegetacion_ndvi"] / number
                    if number
                    else 0.0
                ),
            }
        )
    return rows_out


def _merge_commune_metrics(
    pixel_rows: Sequence[dict[str, object]],
    tree_rows: Sequence[dict[str, object]],
) -> list[dict[str, object]]:
    trees_by_code = {str(row["comuna"]): row for row in tree_rows}
    merged = []
    for pixel_row in pixel_rows:
        tree_row = trees_by_code.get(str(pixel_row["comuna"]), {})
        merged.append({**pixel_row, **tree_row})
    return merged


def save_commune_summary(
    rows: Sequence[dict[str, object]],
    output_path: Path,
) -> None:
    """Guarda el resumen por comuna y agrega el total urbano."""
    if not rows:
        raise ValueError("No hay métricas por comuna para guardar.")
    data = list(rows)
    total_valid = sum(int(row["pixeles_validos"]) for row in data)
    total_unet = sum(int(row["dosel_unet_pixeles"]) for row in data)
    total_ndvi = sum(int(row["vegetacion_ndvi_pixeles"]) for row in data)
    total_trees = sum(int(row["numero_arboles"]) for row in data)
    total_tree_unet = sum(int(row["arboles_dosel_unet"]) for row in data)
    total_tree_ndvi = sum(int(row["arboles_vegetacion_ndvi"]) for row in data)
    data.append(
        {
            "comuna": "total",
            "nombre_comuna": "Total urbano",
            "pixeles_validos": total_valid,
            "dosel_unet_pixeles": total_unet,
            "vegetacion_ndvi_pixeles": total_ndvi,
            "area_km2": total_valid * PIXEL_AREA_M2 / 1_000_000,
            "dosel_unet_pct": 100 * total_unet / total_valid if total_valid else 0.0,
            "vegetacion_ndvi_pct": (
                100 * total_ndvi / total_valid if total_valid else 0.0
            ),
            "numero_arboles": total_trees,
            "arboles_dosel_unet": total_tree_unet,
            "arboles_vegetacion_ndvi": total_tree_ndvi,
            "arboles_dosel_unet_pct": (
                100 * total_tree_unet / total_trees if total_trees else 0.0
            ),
            "arboles_vegetacion_ndvi_pct": (
                100 * total_tree_ndvi / total_trees if total_trees else 0.0
            ),
        }
    )
    columns = [
        "comuna",
        "nombre_comuna",
        "area_km2",
        "dosel_unet_pct",
        "vegetacion_ndvi_pct",
        "pixeles_validos",
        "dosel_unet_pixeles",
        "vegetacion_ndvi_pixeles",
        "numero_arboles",
        "arboles_dosel_unet_pct",
        "arboles_vegetacion_ndvi_pct",
        "arboles_dosel_unet",
        "arboles_vegetacion_ndvi",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(data).reindex(columns=columns).round(4).to_csv(
        output_path, index=False
    )


def create_city_map(
    canopy_paths: Sequence[Path],
    mosaic_index_csv: Path,
    output_path: Path,
) -> None:
    """Genera los paneles de ciudad U-Net y NDVI a escala 1:10."""
    index = pd.read_csv(mosaic_index_csv, dtype={"mosaico": str})
    resolution = 0.32 * MAP_DOWNSAMPLE
    xmin, xmax = float(index["xmin"].min()), float(index["xmax"].max())
    ymin, ymax = float(index["ymin"].min()), float(index["ymax"].max())
    width = math.ceil((xmax - xmin) / resolution)
    height = math.ceil((ymax - ymin) / resolution)
    canvas_unet = np.full((height, width), NODATA_VALUE, dtype=np.uint8)
    canvas_ndvi = np.full_like(canvas_unet, NODATA_VALUE)
    paths_by_name = {path.stem: path for path in canopy_paths}
    tile_size = MOSAIC_SIZE // MAP_DOWNSAMPLE

    for row in index.itertuples(index=False):
        mosaic_path = paths_by_name.get(str(row.mosaico))
        if mosaic_path is None:
            raise FileNotFoundError(f"Falta el resultado para el mosaico {row.mosaico}.")
        with rasterio.open(mosaic_path) as source:
            unet = source.read(
                1,
                out_shape=(tile_size, tile_size),
                resampling=Resampling.nearest,
            )
            ndvi = source.read(
                2,
                out_shape=(tile_size, tile_size),
                resampling=Resampling.nearest,
            )
        column = int(round((float(row.xmin) - xmin) / resolution))
        row_index = int(round((ymax - float(row.ymax)) / resolution))
        row_end = min(row_index + tile_size, height)
        column_end = min(column + tile_size, width)
        tile_rows = row_end - row_index
        tile_columns = column_end - column
        if row_index < 0 or column < 0 or tile_rows <= 0 or tile_columns <= 0:
            raise ValueError(f"El mosaico {row.mosaico} cae fuera del mapa urbano.")
        canvas_unet[row_index:row_end, column:column_end] = unet[
            :tile_rows, :tile_columns
        ]
        canvas_ndvi[row_index:row_end, column:column_end] = ndvi[
            :tile_rows, :tile_columns
        ]

    cmap = ListedColormap(["#dedbc8", "#2f7d4a"])
    cmap.set_bad("#f7f7f4")
    figure, axes = plt.subplots(1, 2, figsize=(13, 8))
    extent = (xmin, xmax, ymin, ymax)
    for axis, data, title in (
        (axes[0], canvas_unet, "Dosel U-Net"),
        (axes[1], canvas_ndvi, "Vegetación NDVI + Otsu"),
    ):
        axis.imshow(
            np.ma.masked_equal(data, NODATA_VALUE),
            origin="upper",
            extent=extent,
            cmap=cmap,
            vmin=0,
            vmax=1,
            interpolation="nearest",
        )
        axis.set_title(title)
        axis.set_xlabel("Este (EPSG:9377)")
        axis.set_ylabel("Norte (EPSG:9377)")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def create_commune_chart(summary_csv: Path, output_path: Path) -> None:
    """Genera las barras de dosel U-Net y vegetación NDVI por comuna."""
    data = pd.read_csv(summary_csv, dtype={"comuna": str})
    data = data[data["comuna"] != "total"].sort_values("comuna")
    if data.empty:
        raise ValueError(f"No hay comunas para graficar en {summary_csv}.")
    positions = np.arange(len(data))
    width = 0.38
    figure, axis = plt.subplots(figsize=(13, 5))
    axis.bar(
        positions - width / 2,
        data["dosel_unet_pct"],
        width,
        label="Dosel U-Net",
        color="#2f7d4a",
    )
    axis.bar(
        positions + width / 2,
        data["vegetacion_ndvi_pct"],
        width,
        label="Vegetación NDVI",
        color="#d5a23f",
    )
    axis.set_xticks(positions, labels=data["nombre_comuna"], rotation=45, ha="right")
    axis.set_ylabel("Porcentaje de píxeles válidos")
    axis.legend()
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def run_city_map(paths: MapPaths) -> None:
    problems = validate_inputs(paths)
    if problems:
        raise FileNotFoundError(
            "No se puede iniciar el mapa de la ciudad:\n"
            + "\n".join(f"  - {problem}" for problem in problems)
        )

    index = pd.read_csv(paths.mosaic_index_csv, dtype={"mosaico": str})
    mosaic_paths = {path.stem: path for path in paths.mosaics_dir.glob("*.tif")}
    missing_mosaics = sorted(set(index["mosaico"]) - mosaic_paths.keys())
    if missing_mosaics:
        raise FileNotFoundError(
            "Faltan mosaicos indicados por el índice: "
            + ", ".join(missing_mosaics[:10])
        )

    model = load_unet(paths.unet_checkpoint)
    threshold = load_ndvi_threshold(paths.ndvi_threshold)
    paths.canopy_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for mosaic_id in tqdm(index["mosaico"].astype(str), desc="Mosaicos"):
        outputs.append(
            process_mosaic(
                mosaic_paths[mosaic_id],
                model,
                threshold,
                output_dir=paths.canopy_dir,
            )
        )

    pixel_metrics = calculate_commune_metrics(
        outputs, paths.mosaic_index_csv, paths.communes_geojson
    )
    tree_metrics = evaluate_tree_inventory(
        outputs,
        paths.trees_csv,
        paths.mosaic_index_csv,
        paths.communes_geojson,
    )
    summary = _merge_commune_metrics(pixel_metrics, tree_metrics)
    save_commune_summary(summary, paths.commune_summary_csv)
    create_city_map(outputs, paths.mosaic_index_csv, paths.city_map_figure)
    create_commune_chart(paths.commune_summary_csv, paths.commune_chart_figure)
    print(f"GeoTIFF por mosaico: {paths.canopy_dir}")
    print(f"Resumen por comuna: {paths.commune_summary_csv}")
    print(f"Mapa de ciudad: {paths.city_map_figure}")


def parse_args() -> argparse.Namespace:
    return argparse.ArgumentParser(
        description="Mapa de dosel arbóreo de Medellín (etapa 9)."
    ).parse_args()


def main() -> None:
    parse_args()
    paths = MapPaths.from_project_root()
    try:
        run_city_map(paths)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
