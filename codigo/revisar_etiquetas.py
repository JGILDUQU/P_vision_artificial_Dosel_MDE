"""
Resumen de etiquetas/etiquetas_<nombre>.csv contra etiquetas/puntos.csv.

Uso:  python codigo/revisar_etiquetas.py "Esteban"
"""

import csv
import sys
from collections import Counter

if __package__:
    from .rutas import ETIQUETAS
else:
    from rutas import ETIQUETAS

BASE = ETIQUETAS

nombre = sys.argv[1] if len(sys.argv) > 1 else "Esteban"
archivo = BASE / f"etiquetas_{nombre.replace(' ', '_')}.csv"

with open(BASE / "puntos.csv", newline="", encoding="utf-8") as fh:
    puntos = {r["id_punto"] for r in csv.DictReader(fh)}
with open(archivo, newline="", encoding="utf-8") as fh:
    filas = list(csv.DictReader(fh))

ids = [r["id_punto"] for r in filas]
repetidos = [k for k, v in Counter(ids).items() if v > 1]
faltan = sorted(puntos - set(ids))
clases = Counter(r["clase"] for r in filas)

print(f"Puntos esperados:  {len(puntos)}")
print(f"Puntos etiquetados: {len(set(ids))}")
print(f"Repetidos: {len(repetidos)}   Faltan: {len(faltan)}")
for k in faltan[:20]:
    print("  ", k)

print()
for c in ("dosel", "no_dosel", "incierto"):
    n = clases.get(c, 0)
    print(f"  {c:10s} {n:5d}  ({100 * n / max(len(filas), 1):.1f} %)")

utiles = clases.get("dosel", 0) + clases.get("no_dosel", 0)
if utiles:
    print(f"\nDosel entre los puntos seguros: {100 * clases.get('dosel', 0) / utiles:.1f} %")

por_recorte = Counter()
for r in filas:
    if r["clase"] == "incierto":
        por_recorte[r["recorte"]] += 1
if por_recorte:
    print("\nRecortes con más inciertos:")
    for rec, n in por_recorte.most_common(5):
        print(f"  {rec}  {n}/25")
