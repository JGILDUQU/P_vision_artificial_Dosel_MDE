"""
Etapa 7. Entrenamiento de la U-Net para detección de dosel arbóreo

Entrena una U-Net (resnet18, 4 canales) con etiquetas dispersas (puntos 3x3).
Guarda el mejor modelo por F1 en validación.
Opcional: curva de aprendizaje (25%, 50%, 100% datos).
"""

import argparse
import random
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __package__:
    from .rutas import DATA_ROOT, ETIQUETAS, FIGURAS, MODELOS, RESULTADOS
else:
    from rutas import DATA_ROOT, ETIQUETAS, FIGURAS, MODELOS, RESULTADOS

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm

try:
    import segmentation_models_pytorch as smp
except ImportError:
    raise ImportError("Instala: pip install segmentation-models-pytorch")

# ─── Configuración ──────────────────────────────────────────────────────
RECORTES_DIR = ETIQUETAS / "recortes"

RESULTADOS.mkdir(parents=True, exist_ok=True)
FIGURAS.mkdir(parents=True, exist_ok=True)
MODELOS.mkdir(parents=True, exist_ok=True)

# Verificar que existan los archivos necesarios
for f in ["recortes.csv", "puntos.csv", "etiquetas_Esteban.csv"]:
    if not (ETIQUETAS / f).exists():
        raise FileNotFoundError(
            f"No se encuentra {ETIQUETAS / f}. "
            f"Verifica que la carpeta de datos esté en {DATA_ROOT} "
            f"o define la variable de entorno PROYECTO_DATOS."
        )
if not RECORTES_DIR.exists():
    raise FileNotFoundError(f"No se encuentra carpeta de recortes: {RECORTES_DIR}")

# Hiperparámetros
LR = 3e-4
WEIGHT_DECAY = 1e-4
EPOCHS = 70
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_WORKERS = 2 if DEVICE.type == "cuda" else 0
PIN_MEMORY = DEVICE.type == "cuda"
BATCH_SIZE = 4 if DEVICE.type == "cuda" else 8
ACCUMULATION_STEPS = 2 if DEVICE.type == "cuda" else 1
USE_AMP = DEVICE.type == "cuda"

if DEVICE.type == "cuda":
    torch.backends.cudnn.benchmark = True
else:
    print("[AVISO] CUDA no está disponible en PyTorch; el entrenamiento usará CPU.")

# Pesos de clase: no_dosel / dosel ≈ 2268/732 ≈ 3.1
CLASS_WEIGHT = torch.tensor([1.0, 3.1], dtype=torch.float32).to(DEVICE)

# Semillas para reproducibilidad
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if DEVICE.type == "cuda":
    torch.cuda.manual_seed(SEED)

print(f"[INFO] Dispositivo: {DEVICE}")


# ─── Dataset ────────────────────────────────────────────────────────────
class DoselDataset(Dataset):
    """Dataset de recortes con etiquetas dispersas (puntos 3x3)"""

    def __init__(self, recortes_ids, pts_df, mean, std, augment=False):
        self.recortes_ids = recortes_ids
        self.pts_df = pts_df[pts_df["recorte"].isin(recortes_ids)].copy()
        self.mean = mean
        self.std = std
        self.augment = augment

        # Pre-cargar imágenes en memoria (124 * 512*512*4 bytes ≈ 130 MB, OK)
        print(f"   Cargando {len(recortes_ids)} recortes en memoria...")
        self.imagenes = {}
        for rid in tqdm(recortes_ids, desc="   Leyendo recortes"):
            ruta = RECORTES_DIR / f"{rid}.tif"
            with rasterio.open(ruta) as src:
                img = src.read().astype(np.float32) / 255.0  # (4, 512, 512)
            self.imagenes[rid] = img

        # Normalizar
        for rid in self.imagenes:
            for c in range(4):
                self.imagenes[rid][c] = (self.imagenes[rid][c] - mean[c]) / std[c]

    def __len__(self):
        return len(self.recortes_ids)

    def __getitem__(self, idx):
        rid = self.recortes_ids[idx]
        img = self.imagenes[rid].copy()  # (4, 512, 512)

        # Etiqueta dispersa: 512x512 con 255 (ignore), 1=dosel, 0=no_dosel en bloques 3x3
        mask = np.full((512, 512), 255, dtype=np.int64)
        pts_rec = self.pts_df[self.pts_df["recorte"] == rid]
        for _, pt in pts_rec.iterrows():
            py, px = int(pt["py"]), int(pt["px"])
            clase = 1 if pt["clase"] == "dosel" else 0
            # Bloque 3x3 centrado en (py, px)
            y1, y2 = max(0, py-1), min(512, py+2)
            x1, x2 = max(0, px-1), min(512, px+2)
            mask[y1:y2, x1:x2] = clase

        # Aumentaciones (solo entrenamiento)
        if self.augment:
            img, mask = self._augment(img, mask)

        return torch.from_numpy(img), torch.from_numpy(mask)

    def _augment(self, img, mask):
        """Aumentaciones: rotaciones 90°, flip horizontal, brillo/contraste RGB"""
        # Rotación 0, 90, 180, 270
        k = random.randint(0, 3)
        if k > 0:
            img = np.rot90(img, k, axes=(1, 2)).copy()
            mask = np.rot90(mask, k, axes=(0, 1)).copy()

        # Flip horizontal
        if random.random() < 0.5:
            img = np.flip(img, axis=2).copy()
            mask = np.flip(mask, axis=1).copy()

        # Brillo/contraste solo en RGB (canales 0,1,2)
        factor = random.uniform(0.75, 1.25)
        img[:3] = np.clip(img[:3] * factor, 0, 1)

        return img, mask


def calcular_estadisticas(recortes_ids):
    """Calcula media y std por banda SOLO en recortes de entrenamiento"""
    print("[INFO] Calculando media y std por banda (entrenamiento)...")
    sumas = np.zeros(4, dtype=np.float64)
    sumas2 = np.zeros(4, dtype=np.float64)
    n_pix = 0

    for rid in tqdm(recortes_ids, desc="   Leyendo"):
        ruta = RECORTES_DIR / f"{rid}.tif"
        with rasterio.open(ruta) as src:
            img = src.read().astype(np.float32) / 255.0  # (4, 512, 512)
        sumas += img.sum(axis=(1, 2))
        sumas2 += (img ** 2).sum(axis=(1, 2))
        n_pix += img.shape[1] * img.shape[2]

    mean = sumas / n_pix
    std = np.sqrt(sumas2 / n_pix - mean ** 2)
    std[std == 0] = 1.0

    print(f"   Mean: {mean}")
    print(f"   Std:  {std}")
    return mean, std


# ─── Métricas ───────────────────────────────────────────────────────────
def calcular_metricas(pred, target):
    """Calcula F1 e IoU en píxeles válidos (target != 255)"""
    valid = target != 255
    if not valid.any():
        return 0.0, 0.0

    pred_v = pred[valid]
    target_v = target[valid]

    # Binario: dosel=1, no_dosel=0
    tp = ((pred_v == 1) & (target_v == 1)).sum().item()
    fp = ((pred_v == 1) & (target_v == 0)).sum().item()
    fn = ((pred_v == 0) & (target_v == 1)).sum().item()
    tn = ((pred_v == 0) & (target_v == 0)).sum().item()

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0

    return f1, iou


# ─── Entrenamiento ──────────────────────────────────────────────────────
def entrenar(model, train_loader, val_loader, optimizer, scheduler, criterion, epochs, mean, std):
    history = []
    best_f1 = 0.0
    best_epoch = 0
    best_state = None
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

    for epoch in range(1, epochs + 1):
        # ─── Entrenamiento ──────────────────────────────────────────────
        model.train()
        train_loss = 0.0
        n_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [train]", leave=False)
        optimizer.zero_grad(set_to_none=True)
        for batch_idx, (imgs, masks) in enumerate(pbar):
            imgs = imgs.to(DEVICE, non_blocking=PIN_MEMORY)
            masks = masks.to(DEVICE, non_blocking=PIN_MEMORY)

            with torch.autocast(device_type=DEVICE.type, enabled=USE_AMP):
                logits = model(imgs)  # (B, 2, 512, 512)
                loss = criterion(logits, masks)

            scaler.scale(loss / ACCUMULATION_STEPS).backward()
            should_step = (
                (batch_idx + 1) % ACCUMULATION_STEPS == 0
                or batch_idx + 1 == len(train_loader)
            )
            if should_step:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            train_loss += loss.item()
            n_batches += 1
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        avg_train_loss = train_loss / n_batches

        # ─── Validación ─────────────────────────────────────────────────
        model.eval()
        val_f1_list = []
        val_iou_list = []

        with torch.no_grad():
            for imgs, masks in tqdm(val_loader, desc=f"Epoch {epoch}/{epochs} [val]", leave=False):
                imgs = imgs.to(DEVICE, non_blocking=PIN_MEMORY)
                masks = masks.to(DEVICE, non_blocking=PIN_MEMORY)

                with torch.autocast(device_type=DEVICE.type, enabled=USE_AMP):
                    logits = model(imgs)
                    probs = torch.softmax(logits, dim=1)
                preds = (probs[:, 1] > 0.5).long()  # (B, 512, 512)

                for i in range(preds.shape[0]):
                    f1, iou = calcular_metricas(preds[i], masks[i])
                    val_f1_list.append(f1)
                    val_iou_list.append(iou)

        val_f1 = np.mean(val_f1_list) if val_f1_list else 0.0
        val_iou = np.mean(val_iou_list) if val_iou_list else 0.0

        scheduler.step()

        # Guardar historia
        history.append({
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 4),
            "val_f1": round(val_f1, 4),
            "val_iou": round(val_iou, 4)
        })

        print(f"Epoch {epoch:3d}/{epochs} | Loss: {avg_train_loss:.4f} | Val F1: {val_f1:.4f} | Val IoU: {val_iou:.4f}")

        # Guardar mejor modelo
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            best_state = {
                "state_dict": model.state_dict(),
                "encoder": "resnet18",
                "mean": mean.tolist(),
                "std": std.tolist(),
                "best_epoch": best_epoch,
                "best_f1": best_f1
            }
            torch.save(best_state, MODELOS / "unet_dosel.pt")
            print(f"   [OK] Nuevo mejor modelo (F1={best_f1:.4f}) guardado")

    return history, best_state


def curva_aprendizaje(recortes_ent, recortes_val, pts_df, mean, std, epochs=30):
    """Entrena con 25%, 50%, 100% de datos de entrenamiento"""
    print("\n[INFO] Curva de aprendizaje...")
    resultados = []

    for frac in [0.25, 0.50, 1.0]:
        n = int(len(recortes_ent) * frac)
        subset = recortes_ent[:n]
        print(f"\n   Entrenando con {frac*100:.0f}% ({n} recortes)...")

        train_ds = DoselDataset(subset, pts_df, mean, std, augment=True)
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                                  num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)

        model = smp.Unet(encoder_name="resnet18", encoder_weights="imagenet",
                         in_channels=4, classes=2).to(DEVICE)
        criterion = nn.CrossEntropyLoss(ignore_index=255, weight=CLASS_WEIGHT)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        best_f1 = 0.0
        for epoch in range(1, epochs + 1):
            model.train()
            for imgs, masks in train_loader:
                imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
                optimizer.zero_grad()
                loss = criterion(model(imgs), masks)
                loss.backward()
                optimizer.step()
            scheduler.step()

            # Validación rápida
            model.eval()
            val_f1_list = []
            val_ds = DoselDataset(recortes_val, pts_df, mean, std, augment=False)
            val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                                    num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
            with torch.no_grad():
                for imgs, masks in val_loader:
                    imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
                    probs = torch.softmax(model(imgs), dim=1)
                    preds = (probs[:, 1] > 0.5).long()
                    for i in range(preds.shape[0]):
                        f1, _ = calcular_metricas(preds[i], masks[i])
                        val_f1_list.append(f1)
            val_f1 = np.mean(val_f1_list) if val_f1_list else 0.0
            best_f1 = max(best_f1, val_f1)

        resultados.append({"porcentaje_datos": f"{frac*100:.0f}%", "n_recortes": n, "val_f1": round(best_f1, 4)})
        print(f"   Mejor F1 validación: {best_f1:.4f}")

    return resultados


# ─── Main ───────────────────────────────────────────────────────────────
def main(curva_aprendizaje_opcional=False):
    # ─── Cargar datos ───────────────────────────────────────────────────
    print("[INFO] Cargando metadatos...")
    recortes_df = pd.read_csv(ETIQUETAS / "recortes.csv")
    puntos_df = pd.read_csv(ETIQUETAS / "puntos.csv")
    etiquetas_df = pd.read_csv(ETIQUETAS / "etiquetas_Esteban.csv")

    # Unir puntos con etiquetas
    pts = puntos_df.merge(etiquetas_df[["recorte", "px", "py", "clase"]],
                          on=["recorte", "px", "py"], how="left")
    pts = pts[pts["clase"].isin(["dosel", "no_dosel"])].copy()

    # Particiones
    recortes_ent = recortes_df[recortes_df["particion"] == "entrenamiento"]["id"].tolist()
    recortes_val = recortes_df[recortes_df["particion"] == "validacion"]["id"].tolist()

    print(f"   Entrenamiento: {len(recortes_ent)} recortes")
    print(f"   Validación:    {len(recortes_val)} recortes")

    # ─── Estadísticas de normalización ──────────────────────────────────
    mean, std = calcular_estadisticas(recortes_ent)

    # ─── Datasets y Loaders ─────────────────────────────────────────────
    train_ds = DoselDataset(recortes_ent, pts, mean, std, augment=True)
    val_ds = DoselDataset(recortes_val, pts, mean, std, augment=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)

    # ─── Modelo ─────────────────────────────────────────────────────────
    model = smp.Unet(encoder_name="resnet18", encoder_weights="imagenet",
                     in_channels=4, classes=2).to(DEVICE)

    criterion = nn.CrossEntropyLoss(ignore_index=255, weight=CLASS_WEIGHT)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    print(f"\n[INFO] Iniciando entrenamiento ({EPOCHS} épocas)...")
    print(
        f"   Batch size: {BATCH_SIZE}, acumulación: {ACCUMULATION_STEPS}, "
        f"batch efectivo: {BATCH_SIZE * ACCUMULATION_STEPS}"
    )
    print(f"   AMP: {'sí' if USE_AMP else 'no'}, LR: {LR}, Weight decay: {WEIGHT_DECAY}")
    print(f"   Class weight: {CLASS_WEIGHT.cpu().numpy()}")

    # ─── Entrenar ───────────────────────────────────────────────────────
    history, best_state = entrenar(model, train_loader, val_loader,
                                    optimizer, scheduler, criterion,
                                    EPOCHS, mean, std)

    # ─── Guardar historia ───────────────────────────────────────────────
    hist_df = pd.DataFrame(history)
    hist_df.to_csv(RESULTADOS / "entrenamiento.csv", index=False)
    print(f"\n[INFO] Historia guardada: {RESULTADOS / 'entrenamiento.csv'}")

    # ─── Curva de entrenamiento ─────────────────────────────────────────
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(hist_df["epoch"], hist_df["train_loss"], label="Train Loss")
    plt.xlabel("Época")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(hist_df["epoch"], hist_df["val_f1"], label="Val F1", color="green")
    plt.plot(hist_df["epoch"], hist_df["val_iou"], label="Val IoU", color="orange")
    plt.axvline(best_state["best_epoch"], color="red", linestyle="--",
                label=f"Best epoch ({best_state['best_epoch']})")
    plt.xlabel("Época")
    plt.ylabel("Métrica")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIGURAS / "curva_entrenamiento.png", dpi=150)
    plt.close()
    print(f"[INFO] Figura guardada: {FIGURAS / 'curva_entrenamiento.png'}")

    if curva_aprendizaje_opcional:
        print("\n" + "="*60)
        curva = curva_aprendizaje(recortes_ent, recortes_val, pts, mean, std, epochs=30)
        curva_df = pd.DataFrame(curva)
        curva_df.to_csv(RESULTADOS / "curva_aprendizaje.csv", index=False)
        print(f"[INFO] Curva de aprendizaje guardada: {RESULTADOS / 'curva_aprendizaje.csv'}")

    # ─── Resumen final ──────────────────────────────────────────────────
    print("\n" + "="*60)
    print("[OK] ENTRENAMIENTO COMPLETADO")
    print(f"   Mejor época: {best_state['best_epoch']}")
    print(f"   Mejor F1 validación: {best_state['best_f1']:.4f}")
    print(f"   Modelo guardado en: {MODELOS / 'unet_dosel.pt'}")
    print(f"   Contenido del checkpoint:")
    for k, v in best_state.items():
        if k != "state_dict":
            print(f"      {k}: {v}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entrenamiento U-Net para detección de dosel.")
    parser.add_argument(
        "--curva-aprendizaje",
        action="store_true",
        help="Ejecuta además los tres entrenamientos de la curva de aprendizaje.",
    )
    args = parser.parse_args()
    main(curva_aprendizaje_opcional=args.curva_aprendizaje)