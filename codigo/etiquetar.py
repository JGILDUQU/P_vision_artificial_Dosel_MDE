"""
Etiquetado de puntos sobre los recortes de la ortofoto.

Uso:  python codigo/etiquetar.py "Esteban"

Teclas
  d  dosel
  n  no dosel
  i  incierto
  z  deshacer el último
  c  cambiar entre color natural y falso color
  Esc  guardar y salir

Cada respuesta se guarda de inmediato en etiquetas/etiquetas_<nombre>.csv.
Si se cierra, al abrirlo de nuevo sigue donde quedó.

Criterio:
  dosel     copa de árbol o palma, aunque debajo haya vía o andén
  no dosel  techo, vía, andén, pasto, suelo, agua, arbusto bajo, seto,
            jardinera, sombra sobre el piso
  incierto  no se puede decidir
"""

import csv
import sys
from datetime import datetime

import matplotlib
import numpy as np
import rasterio

if __package__:
    from .rutas import ETIQUETAS
else:
    from rutas import ETIQUETAS

for k in list(matplotlib.rcParams):
    if k.startswith("keymap."):
        matplotlib.rcParams[k] = []

import matplotlib.pyplot as plt  # noqa: E402

BASE = ETIQUETAS
CLASES = {"d": "dosel", "n": "no_dosel", "i": "incierto"}
COLORES = {"dosel": "#2ecc71", "no_dosel": "#e67e22", "incierto": "#95a5a6"}
ZOOM = 40


def estirar(a):
    a = a.astype("float32")
    lo, hi = np.percentile(a, (2, 98))
    return np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)


class Etiquetador:
    def __init__(self, nombre):
        self.nombre = nombre
        self.archivo = BASE / f"etiquetas_{nombre.replace(' ', '_')}.csv"

        if not (BASE / "recortes.csv").exists():
            sys.exit("No existe etiquetas/recortes.csv. Corre primero: python codigo/preparar_etiquetado.py")
        with open(BASE / "recortes.csv", newline="", encoding="utf-8") as fh:
            mios = [r["id"] for r in csv.DictReader(fh)
                    if nombre in (r["etiquetador"], r["etiquetador2"])]
        if not mios:
            sys.exit(f"No hay recortes asignados a '{nombre}'. Revisa el nombre en recortes.csv")

        with open(BASE / "puntos.csv", newline="", encoding="utf-8") as fh:
            todos = list(csv.DictReader(fh))
        orden = {r: k for k, r in enumerate(mios)}
        self.puntos = sorted((p for p in todos if p["recorte"] in orden),
                             key=lambda p: (orden[p["recorte"]], p["id_punto"]))

        self.hechas = {}
        if self.archivo.exists():
            with open(self.archivo, newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    self.hechas[r["id_punto"]] = r
        self.k = next((n for n, p in enumerate(self.puntos)
                       if p["id_punto"] not in self.hechas), len(self.puntos))

        self.falso = False
        self.cache = {}
        self.fig, (self.ax, self.axz) = plt.subplots(
            1, 2, figsize=(13, 6.8), gridspec_kw={"width_ratios": [1.6, 1]})
        self.fig.canvas.mpl_connect("key_press_event", self.tecla)

    def imagen(self, rid):
        if rid not in self.cache:
            with rasterio.open(BASE / "recortes" / f"{rid}.tif") as src:
                r, g, b, n = src.read()
            self.cache = {rid: (
                np.dstack([estirar(r), estirar(g), estirar(b)]),
                np.dstack([estirar(n), estirar(r), estirar(g)]),
            )}
        return self.cache[rid][1 if self.falso else 0]

    def dibujar(self):
        self.ax.clear()
        self.axz.clear()
        if self.k >= len(self.puntos):
            self.ax.text(0.5, 0.5, "Terminado. Esc para salir.", ha="center",
                         va="center", fontsize=18, transform=self.ax.transAxes)
            self.ax.axis("off")
            self.axz.axis("off")
            self.fig.canvas.draw_idle()
            return

        p = self.puntos[self.k]
        rid = p["recorte"]
        img = self.imagen(rid)
        px, py = int(p["px"]), int(p["py"])

        self.ax.imshow(img)
        for q in self.puntos:
            if q["recorte"] != rid or q is p:
                continue
            hecho = self.hechas.get(q["id_punto"])
            color = COLORES[hecho["clase"]] if hecho else "white"
            self.ax.plot(int(q["px"]), int(q["py"]), "o", ms=5, mfc=color, mec="black", mew=0.6)
        self.ax.plot(px, py, "o", ms=16, mfc="none", mec="yellow", mew=2.5)
        self.ax.set_title(f"{rid}   punto {p['id_punto'][-2:]}/25", fontsize=11)
        self.ax.axis("off")

        x0, x1 = max(px - ZOOM, 0), min(px + ZOOM, img.shape[1])
        y0, y1 = max(py - ZOOM, 0), min(py + ZOOM, img.shape[0])
        self.axz.imshow(img[y0:y1, x0:x1], interpolation="nearest",
                        extent=(x0, x1, y1, y0))
        self.axz.axhline(py + 0.5, color="yellow", lw=0.8)
        self.axz.axvline(px + 0.5, color="yellow", lw=0.8)
        self.axz.plot(px + 0.5, py + 0.5, "s", ms=7, mfc="none", mec="yellow", mew=1.5)
        self.axz.set_title(f"Ampliación ({'falso color' if self.falso else 'color natural'})",
                           fontsize=11)
        self.axz.axis("off")

        hechos = sum(1 for q in self.puntos if q["id_punto"] in self.hechas)
        self.fig.suptitle(f"{self.nombre}: {hechos}/{len(self.puntos)} puntos   "
                          "d dosel · n no dosel · i incierto · z deshacer · c color · Esc salir",
                          fontsize=11)
        self.fig.canvas.draw_idle()

    def guardar(self):
        campos = ["id_punto", "recorte", "px", "py", "x", "y", "clase", "etiquetador", "fecha"]
        with open(self.archivo, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=campos)
            w.writeheader()
            for p in self.puntos:
                if p["id_punto"] in self.hechas:
                    w.writerow(self.hechas[p["id_punto"]])

    def tecla(self, ev):
        clave = (ev.key or "").lower()
        if clave == "escape":
            self.guardar()
            plt.close(self.fig)
            return
        if clave == "c":
            self.falso = not self.falso
        elif clave == "z" and self.k > 0:
            self.k -= 1
            self.hechas.pop(self.puntos[self.k]["id_punto"], None)
            self.guardar()
        elif clave in CLASES and self.k < len(self.puntos):
            p = self.puntos[self.k]
            self.hechas[p["id_punto"]] = {
                **{c: p[c] for c in ("id_punto", "recorte", "px", "py", "x", "y")},
                "clase": CLASES[clave], "etiquetador": self.nombre,
                "fecha": datetime.now().isoformat(timespec="seconds"),
            }
            self.guardar()
            self.k += 1
        else:
            return
        self.dibujar()

    def correr(self):
        self.dibujar()
        plt.show()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('Uso: python codigo/etiquetar.py "Nombre"')
    Etiquetador(sys.argv[1]).correr()
