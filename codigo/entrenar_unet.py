"""Entrenamiento de una U-Net ResNet-18 de cuatro bandas con etiquetas dispersas."""

import argparse
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

if __package__:
    from .rutas import ETIQUETAS, FIGURAS, MODELOS, RESULTADOS
else:
    from rutas import ETIQUETAS, FIGURAS, MODELOS, RESULTADOS

try:
    import segmentation_models_pytorch as smp
except ImportError as error:
    raise ImportError("Instala: pip install segmentation-models-pytorch") from error

RECORTES_DIR = ETIQUETAS / "recortes"
IGNORAR = 255
RADIO = 1
SEMILLA = 2026
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"
NUM_WORKERS = 2 if USE_AMP else 0
PIN_MEMORY = USE_AMP
BATCH_SIZE = 4 if USE_AMP else 8
ACCUMULATION_STEPS = 2 if USE_AMP else 1

if USE_AMP:
    torch.backends.cudnn.benchmark = True
else:
    print("[AVISO] CUDA no está disponible; el entrenamiento usará CPU.")


def fijar_semilla(semilla):
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(semilla)


def leer_recorte(recorte_id):
    with rasterio.open(RECORTES_DIR / f"{recorte_id}.tif") as src:
        return src.read().astype(np.float32) / 255.0


def cargar_puntos():
    recortes = pd.read_csv(ETIQUETAS / "recortes.csv", dtype={"id": str})
    etiquetas = pd.read_csv(ETIQUETAS / "etiquetas_Esteban.csv")
    etiquetas = etiquetas.merge(
        recortes[["id", "particion"]],
        left_on="recorte",
        right_on="id",
        how="left",
        validate="many_to_one",
    )
    etiquetas = etiquetas[etiquetas["clase"].isin(["dosel", "no_dosel"])].copy()
    etiquetas["clase_id"] = (etiquetas["clase"] == "dosel").astype(np.int64)

    puntos = {
        str(recorte_id): grupo[["px", "py", "clase_id"]].to_numpy(dtype=np.int64)
        for recorte_id, grupo in etiquetas.groupby("recorte")
    }
    ids = {
        particion: [
            str(recorte_id)
            for recorte_id in recortes.loc[
                recortes["particion"] == particion, "id"
            ]
            if str(recorte_id) in puntos
        ]
        for particion in ("entrenamiento", "validacion")
    }
    if not ids["entrenamiento"] or not ids["validacion"]:
        raise ValueError("Se requieren recortes etiquetados de entrenamiento y validación.")
    return ids, puntos


class Recortes(Dataset):
    def __init__(self, ids, puntos, media, desviacion, aumentar=False):
        self.ids = ids
        self.puntos = puntos
        self.aumentar = aumentar
        self.imagenes = []
        self.mascaras = []

        for recorte_id in ids:
            imagen = leer_recorte(recorte_id)
            imagen = (imagen - media[:, None, None]) / desviacion[:, None, None]
            mascara = np.full((512, 512), IGNORAR, dtype=np.int64)
            for px, py, clase in puntos[recorte_id]:
                x0, x1 = max(px - RADIO, 0), min(px + RADIO + 1, 512)
                y0, y1 = max(py - RADIO, 0), min(py + RADIO + 1, 512)
                mascara[y0:y1, x0:x1] = clase
            self.imagenes.append(imagen)
            self.mascaras.append(mascara)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, indice):
        imagen = self.imagenes[indice].copy()
        mascara = self.mascaras[indice]

        if self.aumentar:
            rotacion = random.randint(0, 3)
            imagen = np.rot90(imagen, rotacion, axes=(1, 2))
            mascara = np.rot90(mascara, rotacion)
            if random.random() < 0.5:
                imagen = imagen[:, :, ::-1]
                mascara = mascara[:, ::-1]
            imagen = imagen.copy()
            imagen[:3] *= random.uniform(0.75, 1.25)

        return (
            torch.from_numpy(np.ascontiguousarray(imagen)),
            torch.from_numpy(np.ascontiguousarray(mascara)),
        )


def calcular_estadisticas(ids):
    sumas = np.zeros(4, dtype=np.float64)
    sumas_cuadradas = np.zeros(4, dtype=np.float64)
    n_pixeles = 0

    for recorte_id in ids:
        imagen = leer_recorte(recorte_id)
        sumas += imagen.sum(axis=(1, 2))
        sumas_cuadradas += np.square(imagen).sum(axis=(1, 2))
        n_pixeles += imagen.shape[1] * imagen.shape[2]

    media = sumas / n_pixeles
    desviacion = np.sqrt(sumas_cuadradas / n_pixeles - np.square(media))
    desviacion[desviacion == 0] = 1.0
    return media.astype(np.float32), desviacion.astype(np.float32)


def evaluar(modelo, datos, lote):
    modelo.eval()
    tp = fp = fn = 0
    cargador = DataLoader(
        datos,
        batch_size=lote,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )
    with torch.inference_mode():
        for imagenes, mascaras in cargador:
            imagenes = imagenes.to(DEVICE, non_blocking=PIN_MEMORY)
            with torch.autocast(device_type=DEVICE.type, enabled=USE_AMP):
                predicciones = torch.softmax(modelo(imagenes), dim=1)[:, 1] > 0.5
            predicciones = predicciones.cpu()
            validos = mascaras != IGNORAR
            verdaderos = mascaras[validos] == 1
            predichos = predicciones[validos]
            tp += int((verdaderos & predichos).sum())
            fp += int((~verdaderos & predichos).sum())
            fn += int((verdaderos & ~predichos).sum())

    precision = tp / (tp + fp) if tp + fp else 0.0
    sensibilidad = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * sensibilidad / (precision + sensibilidad)
        if precision + sensibilidad
        else 0.0
    )
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return f1, iou


def entrenar(ids_ent, ids_val, puntos, media, desviacion, epocas, lote, lr, guardar=True):
    entrenamiento = Recortes(ids_ent, puntos, media, desviacion, aumentar=True)
    validacion = Recortes(ids_val, puntos, media, desviacion)
    cargador = DataLoader(
        entrenamiento,
        batch_size=lote,
        shuffle=True,
        drop_last=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )
    if not len(cargador):
        raise ValueError("El lote elegido no permite formar ningún lote de entrenamiento.")

    clases = np.concatenate([puntos[recorte_id][:, 2] for recorte_id in ids_ent])
    peso_dosel = float((clases == 0).sum() / max((clases == 1).sum(), 1))
    peso_clases = torch.tensor([1.0, peso_dosel], dtype=torch.float32, device=DEVICE)
    modelo = smp.Unet(
        encoder_name="resnet18",
        encoder_weights="imagenet",
        in_channels=4,
        classes=2,
    ).to(DEVICE)
    perdida = nn.CrossEntropyLoss(weight=peso_clases, ignore_index=IGNORAR)
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=1e-4)
    planificador = torch.optim.lr_scheduler.CosineAnnealingLR(optimizador, T_max=epocas)
    escalador = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    historial = []
    mejor_f1 = -1.0
    mejor_epoca = 0

    for epoca in range(1, epocas + 1):
        modelo.train()
        perdida_total = 0.0
        optimizador.zero_grad(set_to_none=True)

        for indice, (imagenes, mascaras) in enumerate(cargador):
            imagenes = imagenes.to(DEVICE, non_blocking=PIN_MEMORY)
            mascaras = mascaras.to(DEVICE, non_blocking=PIN_MEMORY)

            inicio_grupo = (indice // ACCUMULATION_STEPS) * ACCUMULATION_STEPS
            tamano_grupo = min(
                ACCUMULATION_STEPS, len(cargador) - inicio_grupo
            )
            with torch.autocast(device_type=DEVICE.type, enabled=USE_AMP):
                logits = modelo(imagenes)
                perdida_lote = perdida(logits, mascaras)

            escalador.scale(perdida_lote / tamano_grupo).backward()
            perdida_total += perdida_lote.item()
            fin_grupo = (
                (indice + 1) % ACCUMULATION_STEPS == 0
                or indice + 1 == len(cargador)
            )
            if fin_grupo:
                escalador.step(optimizador)
                escalador.update()
                optimizador.zero_grad(set_to_none=True)

        planificador.step()
        f1_val, iou_val = evaluar(modelo, validacion, lote)
        historial.append(
            {
                "epoch": epoca,
                "train_loss": round(perdida_total / len(cargador), 4),
                "val_f1": round(f1_val, 4),
                "val_iou": round(iou_val, 4),
            }
        )
        print(
            f"Época {epoca:3d}/{epocas} | pérdida {historial[-1]['train_loss']:.4f} "
            f"| F1 val {f1_val:.4f} | IoU val {iou_val:.4f}"
        )

        if f1_val > mejor_f1:
            mejor_f1 = f1_val
            mejor_epoca = epoca
            if guardar:
                torch.save(
                    {
                        "state_dict": modelo.state_dict(),
                        "encoder": "resnet18",
                        "mean": media.tolist(),
                        "std": desviacion.tolist(),
                        "best_epoch": epoca,
                        "best_f1": f1_val,
                        "peso_dosel": peso_dosel,
                    },
                    MODELOS / "unet_dosel.pt",
                )

    return historial, mejor_f1, mejor_epoca


def guardar_curva(historial, mejor_epoca):
    datos = pd.DataFrame(historial)
    figura, ejes = plt.subplots(1, 2, figsize=(11, 3.8))
    ejes[0].plot(datos["epoch"], datos["train_loss"], color="#1e3a33")
    ejes[0].set_title("Pérdida de entrenamiento")
    ejes[0].set_xlabel("Época")
    ejes[1].plot(datos["epoch"], datos["val_f1"], color="#2f6e4c", label="F1")
    ejes[1].plot(datos["epoch"], datos["val_iou"], color="#a9531f", label="IoU")
    ejes[1].axvline(mejor_epoca, color="#5b6662", ls="--", label=f"Época {mejor_epoca}")
    ejes[1].set_title("Validación (puntos)")
    ejes[1].set_xlabel("Época")
    ejes[1].legend()
    figura.tight_layout()
    figura.savefig(FIGURAS / "curva_entrenamiento.png", dpi=150)
    plt.close(figura)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epocas", type=int, default=70)
    parser.add_argument("--lote", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--curva-aprendizaje",
        "--curva",
        dest="curva_aprendizaje",
        action="store_true",
        help="Entrena también con 25%%, 50%% y 100%% de los recortes.",
    )
    args = parser.parse_args()
    if args.epocas < 1 or args.lote < 1 or args.lr <= 0:
        parser.error("--epocas y --lote deben ser positivos; --lr debe ser mayor que cero.")

    faltantes = [
        ETIQUETAS / nombre
        for nombre in ("recortes.csv", "puntos.csv", "etiquetas_Esteban.csv")
        if not (ETIQUETAS / nombre).is_file()
    ]
    if not RECORTES_DIR.is_dir():
        faltantes.append(RECORTES_DIR)
    if faltantes:
        detalle = "\n".join(f"  - {ruta}" for ruta in faltantes)
        raise FileNotFoundError(f"Faltan insumos de entrenamiento:\n{detalle}")

    fijar_semilla(SEMILLA)
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    FIGURAS.mkdir(parents=True, exist_ok=True)
    MODELOS.mkdir(parents=True, exist_ok=True)
    print(f"Dispositivo: {DEVICE}")
    print(
        f"Lote: {args.lote}, acumulación: {ACCUMULATION_STEPS}, "
        f"lote efectivo: {args.lote * ACCUMULATION_STEPS}, AMP: {USE_AMP}"
    )

    ids, puntos = cargar_puntos()
    print(
        f"Recortes: {len(ids['entrenamiento'])} entrenamiento, "
        f"{len(ids['validacion'])} validación"
    )
    media, desviacion = calcular_estadisticas(ids["entrenamiento"])
    historial, mejor_f1, mejor_epoca = entrenar(
        ids["entrenamiento"],
        ids["validacion"],
        puntos,
        media,
        desviacion,
        args.epocas,
        args.lote,
        args.lr,
    )
    pd.DataFrame(historial).to_csv(RESULTADOS / "entrenamiento.csv", index=False)
    guardar_curva(historial, mejor_epoca)
    print(
        f"Mejor F1 de validación: {mejor_f1:.4f} (época {mejor_epoca}); "
        f"modelo guardado en {MODELOS / 'unet_dosel.pt'}"
    )

    if args.curva_aprendizaje:
        orden = ids["entrenamiento"][:]
        random.Random(SEMILLA).shuffle(orden)
        filas = []
        for fraccion in (0.25, 0.5, 1.0):
            n_recortes = round(len(orden) * fraccion)
            fijar_semilla(SEMILLA)
            _, f1, epoca = entrenar(
                orden[:n_recortes],
                ids["validacion"],
                puntos,
                media,
                desviacion,
                30,
                args.lote,
                args.lr,
                guardar=False,
            )
            filas.append(
                {
                    "fraccion": fraccion,
                    "recortes": n_recortes,
                    "f1_val": round(f1, 4),
                    "epoca": epoca,
                }
            )
        pd.DataFrame(filas).to_csv(
            RESULTADOS / "curva_aprendizaje.csv", index=False
        )


if __name__ == "__main__":
    main()
