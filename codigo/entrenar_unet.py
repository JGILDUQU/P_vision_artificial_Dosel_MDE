"""
Etapa 7. U-Net (ResNet-18 preentrenado, 4 bandas) con etiquetas dispersas.

Cada punto etiquetado se marca como un bloque de 3 x 3 píxeles; el resto de la
máscara vale 255 y la pérdida lo ignora. El modelo se elige por el F1 en los
puntos de validación, acumulado sobre todos los recortes.

Uso (desde la raíz del proyecto, en Colab con GPU):
  !pip install -q segmentation-models-pytorch rasterio
  !python codigo/entrenar_unet.py
  !python codigo/entrenar_unet.py --curva      # agrega la curva de aprendizaje

Salidas:
  modelos/unet_dosel.pt
  resultados/entrenamiento.csv
  resultados/figuras/curva_entrenamiento.png
  resultados/curva_aprendizaje.csv             (con --curva)
"""

import argparse
import random
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import rasterio
import segmentation_models_pytorch as smp
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BASE = Path(__file__).resolve().parent.parent
ETIQUETAS = BASE / "etiquetas"
RESULTADOS = BASE / "resultados"
MODELOS = BASE / "modelos"

IGNORAR = 255
RADIO = 1
SEMILLA = 2026
DISP = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fijar_semilla(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def leer(rid):
    with rasterio.open(ETIQUETAS / "recortes" / f"{rid}.tif") as src:
        return src.read().astype("float32") / 255


def cargar_puntos():
    recortes = pd.read_csv(ETIQUETAS / "recortes.csv", dtype={"comuna": str})
    pts = pd.read_csv(ETIQUETAS / "etiquetas_Esteban.csv")
    pts = pts[pts["clase"].isin(["dosel", "no_dosel"])]
    pts = pts.assign(c=(pts["clase"] == "dosel").astype(int))
    por_recorte = {rid: g[["px", "py", "c"]].values for rid, g in pts.groupby("recorte")}
    ids = {p: [r for r in recortes.loc[recortes["particion"] == p, "id"] if r in por_recorte]
           for p in ("entrenamiento", "validacion")}
    return ids, por_recorte


class Recortes(Dataset):
    def __init__(self, ids, puntos, media, desv, aumentar=False):
        self.imgs = [(leer(r) - media[:, None, None]) / desv[:, None, None] for r in ids]
        self.mascaras = []
        for r in ids:
            m = np.full((512, 512), IGNORAR, dtype="int64")
            for px, py, c in puntos[r]:
                m[max(py - RADIO, 0):py + RADIO + 1, max(px - RADIO, 0):px + RADIO + 1] = c
            self.mascaras.append(m)
        self.aumentar = aumentar

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, k):
        x, y = self.imgs[k], self.mascaras[k]
        if self.aumentar:
            g = random.randint(0, 3)
            x, y = np.rot90(x, g, axes=(1, 2)), np.rot90(y, g)
            if random.random() < 0.5:
                x, y = x[:, :, ::-1], y[:, ::-1]
            x = x.copy()
            # la imagen ya está normalizada: se escala sin recortar
            x[:3] *= random.uniform(0.75, 1.25)
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y))


def evaluar(modelo, datos):
    modelo.eval()
    vp = fp = fn = 0
    with torch.no_grad():
        for x, m in DataLoader(datos, batch_size=8):
            p = (torch.softmax(modelo(x.to(DISP)), 1)[:, 1] > 0.5).cpu()
            sel = m != IGNORAR
            y, p = m[sel] == 1, p[sel]
            vp += int((y & p).sum())
            fp += int((~y & p).sum())
            fn += int((y & ~p).sum())
    prec = vp / (vp + fp) if vp + fp else 0.0
    sens = vp / (vp + fn) if vp + fn else 0.0
    f1 = 2 * prec * sens / (prec + sens) if prec + sens else 0.0
    iou = vp / (vp + fp + fn) if vp + fp + fn else 0.0
    return f1, iou


def entrenar(ids_ent, ids_val, puntos, media, desv, epocas, lote, lr, guardar=True):
    entren = Recortes(ids_ent, puntos, media, desv, aumentar=True)
    valid = Recortes(ids_val, puntos, media, desv)

    clases = np.concatenate([puntos[r][:, 2] for r in ids_ent])
    peso = (clases == 0).sum() / max((clases == 1).sum(), 1)

    modelo = smp.Unet("resnet18", encoder_weights="imagenet", in_channels=4, classes=2).to(DISP)
    perdida = nn.CrossEntropyLoss(weight=torch.tensor([1.0, peso], dtype=torch.float32, device=DISP),
                                  ignore_index=IGNORAR)
    opt = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epocas)
    cargador = DataLoader(entren, batch_size=lote, shuffle=True, drop_last=True,
                          num_workers=2 if DISP.type == "cuda" else 0)

    historial, mejor, mejor_ep = [], -1.0, 0
    for ep in range(1, epocas + 1):
        t0 = time.time()
        modelo.train()
        total = 0.0
        for x, y in cargador:
            x, y = x.to(DISP), y.to(DISP)
            opt.zero_grad()
            l = perdida(modelo(x), y)
            l.backward()
            opt.step()
            total += l.item()
        sched.step()
        f1, iou = evaluar(modelo, valid)
        historial.append({"epoca": ep, "perdida": round(total / len(cargador), 4),
                          "f1_val": round(f1, 4), "iou_val": round(iou, 4)})
        marca = ""
        if f1 > mejor:
            mejor, mejor_ep = f1, ep
            if guardar:
                torch.save({"state_dict": modelo.state_dict(), "encoder": "resnet18",
                            "mean": media.tolist(), "std": desv.tolist(),
                            "best_epoch": ep, "best_f1": f1, "peso_dosel": float(peso)},
                           MODELOS / "unet_dosel.pt")
            marca = "  *"
        print(f"época {ep:3d}  pérdida {historial[-1]['perdida']:.4f}  "
              f"F1 val {f1:.3f}  IoU val {iou:.3f}  ({time.time() - t0:.0f} s){marca}")
    return historial, mejor, mejor_ep, peso


def graficar(historial, mejor_ep):
    h = pd.DataFrame(historial)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(h["epoca"], h["perdida"], color="#1e3a33")
    ax[0].set_title("Pérdida de entrenamiento")
    ax[0].set_xlabel("época")
    ax[1].plot(h["epoca"], h["f1_val"], color="#2f6e4c", label="F1")
    ax[1].plot(h["epoca"], h["iou_val"], color="#a9531f", label="IoU")
    ax[1].axvline(mejor_ep, color="#5b6662", ls="--", lw=1, label=f"época {mejor_ep}")
    ax[1].set_title("Validación (puntos)")
    ax[1].set_xlabel("época")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(RESULTADOS / "figuras" / "curva_entrenamiento.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epocas", type=int, default=70)
    ap.add_argument("--lote", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--curva", action="store_true")
    args = ap.parse_args()

    fijar_semilla(SEMILLA)
    MODELOS.mkdir(exist_ok=True)
    (RESULTADOS / "figuras").mkdir(parents=True, exist_ok=True)
    print("Dispositivo:", DISP)

    ids, puntos = cargar_puntos()
    print(f"Recortes: {len(ids['entrenamiento'])} entrenamiento, {len(ids['validacion'])} validación")

    pila = np.stack([leer(r) for r in ids["entrenamiento"]])
    media = pila.mean(axis=(0, 2, 3))
    desv = pila.std(axis=(0, 2, 3))
    del pila

    historial, mejor, mejor_ep, peso = entrenar(ids["entrenamiento"], ids["validacion"], puntos,
                                                media, desv, args.epocas, args.lote, args.lr)
    pd.DataFrame(historial).to_csv(RESULTADOS / "entrenamiento.csv", index=False)
    graficar(historial, mejor_ep)
    print(f"\nPeso de la clase dosel: {peso:.2f}")
    print(f"Mejor F1 en validación: {mejor:.3f} (época {mejor_ep}) -> modelos/unet_dosel.pt")

    if args.curva:
        orden = ids["entrenamiento"][:]
        random.Random(SEMILLA).shuffle(orden)
        filas = []
        for frac in (0.25, 0.5, 1.0):
            n = round(len(orden) * frac)
            print(f"\nCurva de aprendizaje: {n} recortes ({frac:.0%})")
            fijar_semilla(SEMILLA)
            _, f1, ep, _ = entrenar(orden[:n], ids["validacion"], puntos, media, desv,
                                    30, args.lote, args.lr, guardar=False)
            filas.append({"fraccion": frac, "recortes": n, "f1_val": round(f1, 4), "epoca": ep})
        pd.DataFrame(filas).to_csv(RESULTADOS / "curva_aprendizaje.csv", index=False)
        print(pd.DataFrame(filas).to_string(index=False))


if __name__ == "__main__":
    main()
