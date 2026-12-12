# Detección del dosel arbóreo urbano en Medellín con visión por computador

Visión por Computador · Universidad Nacional de Colombia, Sede Medellín · 2026-2

**Pregunta de investigación.** ¿Puede un modelo de visión por computador identificar el dosel arbóreo en la ortofoto 2024 de Medellín y distinguirlo del pasto, las sombras y las superficies construidas?

---

## Estado actual

**Completas:** etapas 1 a 9. La etapa 3 tiene `recortes.csv` y los 184 GeoTIFF; la etapa 4, 4.600 puntos etiquetados. Para la etapa 5 están las 25 máscaras de prueba y sus IDs coinciden exactamente con los 25 recortes de prueba.

**Etapa 6:** ejecutada con los datos completos. Otsu = 0,2539; en los 601 puntos de prueba, F1 = 0,791 con Otsu y 0,800 con el umbral fijo 0,29. Resultados en `resultados/linea_base.csv`.
**Etapa 7:** completada en la GTX 1650 SUPER con CUDA 12.8: 70 épocas; mejor F1 de validación = 0,893 en la época 12. Modelo, historial y curva guardados.
**Etapa 8:** evaluación real completada en los 601 puntos y 25 máscaras. F1 U-Net = 0,831 en puntos y 0,771 por píxel; NDVI-Otsu = 0,791 y 0,707, respectivamente. El conjunto de prueba no contiene recortes marcados como `pasto`, así que no hay métrica de ese subgrupo.
**Etapa 9:** completada en los 304 mosaicos. Se generaron los GeoTIFF, métricas de las 16 comunas, validación del inventario y mapas. El total urbano estimado por U-Net es 28,21 % de píxeles válidos; el NDVI estima 33,81 %.
**Pendiente:** completar la etapa 10 con los resultados finales.

**Nota de inferencia:** las etapas 8 y 9 usan precisión completa sobre CUDA. La precisión mixta produjo valores NaN en algunos recortes de prueba, así que se desactivó para obtener predicciones válidas. El inventario contiene un registro de “La Madera” sin polígono de comuna, que se excluye; “Laureles Estadio” se asigna a “Laureles”.

Cada tarea terminada se marca con `[x]`, y esta sección se actualiza.

---

## Estructura de la carpeta

```
Proyecto_Dosel_VC/
├── LEEME.md
├── codigo/
│   ├── requirements.txt
│   ├── rutas.py                  rutas compartidas
│   ├── preparar_inventario.py    etapa 2
│   ├── preparar_etiquetado.py    etapa 3
│   ├── etiquetar.py              etapa 4
│   ├── revisar_etiquetas.py      etapa 4
│   ├── verificar_datos.py        etapas 6 y 7
│   ├── linea_base.py              etapa 6
│   ├── entrenar_unet.py           etapa 7
│   ├── entrenar_unet.ipynb        etapa 7, lanzador local opcional
│   ├── evaluar.py                 etapa 8
│   ├── mapa_ciudad.py             etapa 9
│   └── ejecutar_todo.py           lanzador de etapas 6 y 7
├── datos/
│   ├── comunas.geojson           límites de comunas, EPSG:9377
│   ├── indice_mosaicos.csv       304 mosaicos con sus límites
│   ├── arboles_medellin_urbano.csv   inventario, 189.263 árboles activos
│   ├── arbol_urbano.gpkg         inventario original de GeoMedellín
│   ├── orto32/                   304 mosaicos (3,3 GB, se comparte aparte)
│   └── mascaras/                 exportación CVAT (25 máscaras)
├── etiquetas/
│   ├── recortes.csv
│   ├── puntos.csv
│   ├── etiquetas_Esteban.csv
│   ├── recortes/                 184 GeoTIFF
│   ├── cvat/                     25 PNG de prueba
│   └── mascaras/                 ubicación preferida para futuras exportaciones CVAT
├── docs/                         propuesta y figuras
├── modelos/                      modelo de la etapa 7
└── resultados/                   salidas de las etapas 6 a 9
```

Todos los scripts se ejecutan desde la raíz del proyecto, por ejemplo `python codigo/revisar_etiquetas.py "Esteban"`. `codigo/rutas.py` centraliza las rutas: las entradas se leen de `datos/` y `etiquetas/`; los modelos y resultados se guardan en la raíz del proyecto. Para usar datos desde otra carpeta que contenga `datos/` y `etiquetas/`, define `PROYECTO_DATOS`; los resultados seguirán guardándose en este repositorio.

Instala las dependencias con `pip install -r codigo/requirements.txt`. El lanzador `python codigo/ejecutar_todo.py` verifica los insumos y ejecuta la etapa 6; `python codigo/ejecutar_todo.py --entrenar` ejecuta también la etapa 7. Para comprobar CUDA: `python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"`; el entrenamiento informa el dispositivo elegido. Si `torch.__version__` termina en `+cpu`, reemplaza esa compilación por la de CUDA 12.8 (Windows, driver 591.74 o superior): `python -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu128`. Consulta también el [selector oficial de PyTorch](https://pytorch.org/get-started/locally/). En una GTX 1650 SUPER de 4 GB se usa lote 4 con acumulación de 2 pasos y precisión mixta. Las etapas 8 y 9 aún no se pueden ejecutar: sus scripts contienen funciones sin implementar.

---

## Descripción de los datos

**Recortes** (`etiquetas/recortes/rNNN.tif`). GeoTIFF de 512 × 512 píxeles a 32 cm (164 m de lado), con 4 bandas uint8 en el orden **R, G, B, NIR**. Sistema de coordenadas EPSG:9377 (MAGNA-SIRGAS 2018, origen nacional).

**`recortes.csv`**, una fila por recorte:

| Columna | Contenido |
|---|---|
| `id` | r001 a r184 |
| `mosaico`, `ox`, `oy` | mosaico de origen y desplazamiento en píxeles dentro de él |
| `xmin`, `ymin`, `xmax`, `ymax` | límites en EPSG:9377 |
| `comuna`, `nombre_comuna` | comuna que contiene el centro del recorte |
| `bloque` | bloque espacial de 3 × 3 mosaicos (1,92 km) |
| `particion` | `entrenamiento`, `validacion` o `prueba` |
| `motivo` | `aleatorio` (muestreo por comuna), `pasto` (20 recortes elegidos por tener mucho pasto) o `mascara` |
| `mascara` | `si` en los 25 recortes de prueba con máscara completa |
| `veg`, `pasto` | fracción de NDVI > 0,29 y de vegetación lisa, calculadas al elegir los recortes |

**`puntos.csv`** y **`etiquetas_Esteban.csv`**, una fila por punto:

| Columna | Contenido |
|---|---|
| `id_punto` | recorte y número de punto (r001_01 a r184_25) |
| `recorte` | id del recorte |
| `px`, `py` | columna y fila del punto dentro del recorte (0 a 511) |
| `x`, `y` | coordenadas del punto en EPSG:9377 |
| `clase` | `dosel`, `no_dosel` o `incierto` (solo en etiquetas_Esteban.csv) |

**Reparto por partición.** La partición se hizo por bloques espaciales, para que puntos vecinos no queden en conjuntos distintos.

| Partición | Recortes | Dosel | No dosel | Incierto |
|---|---|---|---|---|
| entrenamiento | 124 | 732 | 2.268 | 100 |
| validación | 35 | 244 | 610 | 21 |
| prueba | 25 | 109 | 492 | 24 |
| **total** | **184** | **1.085** | **3.370** | **145** |

Los puntos `incierto` se excluyen del entrenamiento y de la evaluación. Los 25 recortes de prueba son los mismos que tienen PNG en `etiquetas/cvat/`.

**Mosaicos** (`datos/orto32/t_FF_CC.tif`). 2000 × 2000 píxeles a 32 cm (640 m de lado), con las mismas 4 bandas. Los píxeles con las cuatro bandas en 0 están fuera de la cobertura.

**Inventario** (`arboles_medellin_urbano.csv`). Columnas `x`, `y` en EPSG:9377, especie, estado, intervención, comuna y barrio.

---

## Lista de chequeo por etapas

### 1. Planteamiento
**Requiere:** revisión de antecedentes y de los datos abiertos de GeoMedellín.  

- [x] Pregunta de investigación y objetivos
- [x] Propuesta y presentación inicial (`docs/`)
- [x] Metodología: segmentación dosel / no dosel, NDVI + Otsu como línea base, U-Net como modelo

### 2. Datos
**Requiere:** internet, Python con `requests`, `rasterio` y `shapely`, y unos 4 GB libres.  
**Produce:** `datos/orto32/`, `comunas.geojson`, `indice_mosaicos.csv`, `arboles_medellin_urbano.csv`.

- [x] Ortofoto 2024 descargada a 32 cm: 304 mosaicos, 16 comunas, 100,3 km²
- [x] Verificación de mosaicos: 304 / 304 correctos
- [x] Banda 4 verificada como infrarrojo cercano (falso color y correlación con las bandas visibles)
- [x] Límites de comunas
- [x] Inventario Árbol Urbano filtrado: árboles activos de las 16 comunas
- [ ] Mosaicos compartidos en Drive (`datos/orto32.zip`)

### 3. Preparación del etiquetado
**Requiere:** mosaicos y `codigo/preparar_etiquetado.py`.  
**Produce:** `recortes.csv`, `puntos.csv`, `recortes/`, `cvat/`.

- [x] 184 recortes de 512 × 512 repartidos por comuna, incluidos 20 con mucho pasto
- [x] Partición 70 / 15 / 15 por bloques espaciales
- [x] Cuadrícula de 5 × 5 puntos con desplazamiento aleatorio por recorte: 4.600 puntos
- [x] 25 recortes de prueba exportados en PNG para máscaras

### 4. Etiquetado por puntos
**Requiere:** recortes y `codigo/etiquetar.py`.  
**Produce:** `etiquetas/etiquetas_Esteban.csv`.

- [x] 4.600 puntos etiquetados
- [x] Revisión con `codigo/revisar_etiquetas.py`: sin faltantes ni repetidos

### 5. Máscaras de prueba
**Requiere:** cuenta gratuita en app.cvat.ai y los PNG de `etiquetas/cvat/`. Unos 10 a 15 minutos por recorte. El plan gratuito permite 1 proyecto, 3 tareas y 100 usos al mes de Segment Anything.  
**Produce:** `etiquetas/mascaras/SegmentationClass/` (la exportación actual está en `datos/mascaras/SegmentationClass/`).

- [ ] Proyecto en CVAT con una sola etiqueta, `dosel`
- [ ] Tarea con los PNG de `etiquetas/cvat/`, con *Image quality* en 100
- [x] Máscaras de los 25 recortes de prueba presentes; sus IDs coinciden con `recortes.csv`
- [x] 25 máscaras PNG de 512 × 512 exportadas en `datos/mascaras/SegmentationClass/`

El criterio es el mismo del etiquetado por puntos (ver al final). Lo que no se pinta cuenta como no dosel.

Las máscaras permiten evaluar por píxel todo el recorte, incluidos los bordes de las copas, que en los puntos quedaron como inciertos y fuera de la evaluación. De ellas sale el IoU real de la segmentación y la comparación del área de dosel detectada frente a la real.

### 6. Línea base: NDVI + Otsu
**Requiere:** `etiquetas/` completa. No necesita GPU.  
**Produce:** `codigo/linea_base.py`, `resultados/linea_base.csv`, `resultados/umbral_ndvi.txt`.

- [x] NDVI por píxel calculado con las bandas 4 y 1
- [x] Umbral Otsu calculado sobre los 32.505.827 píxeles válidos de los recortes de entrenamiento
- [x] Clasificación y evaluación en puntos seguros de validación y prueba
- [x] Métricas: exactitud, precisión, sensibilidad, F1, IoU y kappa de Cohen
- [x] Evaluación adicional con umbral fijo 0,29 y separación de recortes con pasto
- [x] Umbral guardado en `resultados/umbral_ndvi.txt` (0,2539) y resultados en `resultados/linea_base.csv`

### 7. Entrenamiento de la U-Net
**Requiere:** entorno Python local con las dependencias de `codigo/requirements.txt`, los datos de entrenamiento y validación completos; se recomienda GPU, pero también puede ejecutarse en CPU. El entrenamiento activa CUDA automáticamente si PyTorch está instalado con soporte CUDA; usa precisión mixta y acumulación de gradientes para reducir el uso de memoria.
**Produce:** `modelos/unet_dosel.pt`, `resultados/entrenamiento.csv` y la curva de entrenamiento.

Datos de entrada:
- [x] Recortes de entrenamiento (124) y validación (35). Los de prueba no se usan en esta etapa
- [x] Imagen de entrada: las 4 bandas divididas por 255 y normalizadas con la media y la desviación estándar de cada banda, calculadas solo en entrenamiento. Se guardan junto con el modelo
- [x] Etiqueta dispersa: matriz de 512 × 512 llena con 255 (se ignora). En cada punto se marca un bloque de 3 × 3 píxeles alrededor de (`py`, `px`) con 1 si es dosel y 0 si es no dosel. Los inciertos no se marcan
- [x] Aumentos solo en entrenamiento: rotaciones de 90°, volteo horizontal y variación de brillo en las bandas RGB (factor entre 0,75 y 1,25), para simular cambios de luz. Las rotaciones y volteos se aplican igual a la imagen y a la etiqueta

Modelo y entrenamiento:
- [x] `smp.Unet(encoder_name="resnet18", encoder_weights="imagenet", in_channels=4, classes=2)`. La librería adapta la primera capa a 4 bandas
- [x] Pérdida: `CrossEntropyLoss(ignore_index=255, weight=[1, w])`, con w = no dosel / dosel en entrenamiento (≈ 3,1). Así la pérdida solo se calcula en los puntos
- [x] Optimizador AdamW, lr = 3e-4, weight decay = 1e-4, con *cosine annealing*
- [x] Lote efectivo de 8 (lote 4 con acumulación de 2 pasos en la GTX de 4 GB) y 70 épocas
- [x] Al final de cada época: F1 e IoU en los puntos de validación, con dosel si la probabilidad es > 0,5
- [x] Guardar el modelo de **mejor F1 en validación** en `modelos/unet_dosel.pt`, junto con media, desviación y encoder
- [x] Guardar `resultados/entrenamiento.csv` (época, pérdida, F1 val, IoU val) y la curva en `resultados/figuras/curva_entrenamiento.png`
- [ ] Opcional: curva de aprendizaje, ejecutando `python codigo/entrenar_unet.py --curva-aprendizaje`; compara el F1 de validación con 25 %, 50 % y 100 % de los recortes de entrenamiento

### 8. Evaluación
**Requiere:** salidas de las etapas 6 y 7 para la evaluación con puntos, y las máscaras de la etapa 5 para la evaluación por píxel.  
**Produce:** `codigo/evaluar.py`, `resultados/metricas.csv`, `resultados/figuras/comparacion_*.png`.

- [x] Implementación del evaluador y prueba de agregación/figuras con los 25 recortes, 601 puntos y 25 máscaras
- [x] Predicción real de NDVI + Otsu, NDVI con umbral 0,29 y U-Net en los 25 recortes de prueba
- [x] Métricas en los 601 puntos de prueba seguros (109 dosel, 492 no dosel): exactitud, precisión, sensibilidad, F1, IoU, kappa y matriz de confusión
- [x] Métricas por píxel en las 25 máscaras: IoU, F1, precisión, sensibilidad y diferencia entre el área de dosel detectada y la real
- [x] Se verificó el subgrupo `motivo = pasto`; no existe en la partición de prueba, por lo que no se reporta una métrica separada
- [x] Figuras de 8 recortes de prueba con cuatro paneles: ortofoto RGB, NDVI + Otsu, U-Net y máscara manual
- [x] Tabla resumen en `resultados/metricas.csv`: método, partición, referencia (puntos o máscaras) y métricas

### 9. Mapa de la ciudad
**Requiere:** `datos/orto32/`, `modelos/unet_dosel.pt` y `resultados/umbral_ndvi.txt`. Se ejecutará localmente; el tiempo dependerá del hardware disponible.
**Produce:** `codigo/mapa_ciudad.py`, `resultados/dosel/`, `resultados/dosel_por_comuna.csv`, `resultados/figuras/mapa_dosel.png`.

- [x] Implementación y prueba sintética de extremo a extremo de inferencia, GeoTIFF, métricas por comuna e inventario y figuras
- [x] Predicción de la U-Net por ventanas de 512 × 512 en cada mosaico de 2000 × 2000 (inicios en 0, 512, 1024 y 1488 en cada eje), con la misma normalización del entrenamiento
- [x] NDVI + Otsu en los mismos mosaicos
- [x] Un GeoTIFF por mosaico en `resultados/dosel/`, uint8 con 2 bandas (U-Net y NDVI): 1 dosel, 0 no dosel, 255 sin datos (las cuatro bandas en 0). Se copia el `transform` y el `crs` del mosaico original
- [x] Porcentaje de dosel por comuna: rasterizar `comunas.geojson` sobre cada mosaico (`rasterio.features.rasterize`, solo códigos de comuna menores que 50) y dividir los píxeles de dosel por los píxeles válidos. Cada píxel mide 0,1024 m²
- [x] Validación con el inventario: porcentaje de árboles de `arboles_medellin_urbano.csv` cuyo píxel, en una ventana de 3 × 3 (≈ 1 m), cae en dosel, para la ciudad y por comuna. Se compara U-Net contra NDVI
- [x] `resultados/dosel_por_comuna.csv` con comuna, nombre, área en km², % de dosel con U-Net, % de vegetación con NDVI, número de árboles del inventario y % de árboles sobre dosel
- [x] Mapa general: mosaicos reducidos 1:10 y ubicados según `indice_mosaicos.csv`, con U-Net y NDVI lado a lado

### 10. Informe y presentación
**Requiere:** salidas de las etapas 6 a 9 y los documentos de `docs/`.  
**Produce:** informe final y presentación final.

- [ ] Metodología actualizada con lo implementado: datos, etiquetado, partición, línea base, U-Net y evaluación
- [ ] Resultados: tabla NDVI vs U-Net, curva de entrenamiento, figuras de comparación, mapa y tabla por comuna
- [ ] Discusión: casos en que la U-Net supera al NDVI (pasto, canchas, separadores) y casos en que falla (sombras, bordes, copas pequeñas), validación con el inventario y límites (etiquetado de una sola persona, resolución de 32 cm, inventario concentrado en espacio público)
- [ ] Conclusiones: respuesta a la pregunta de investigación
- [ ] Presentación final con las diapositivas de resultados
- [ ] Revisión final y entrega

---

## Criterio de etiquetado

| Clase | Qué incluye |
|---|---|
| dosel | copa de árbol o palma, aunque debajo haya vía o andén; sombras dentro de un grupo de copas |
| no dosel | techo, vía, andén, pasto, cancha, suelo, agua, seto, arbusto bajo, sombra sobre piso o techo |
| incierto | bordes entre clases, rastrojo sin copas definidas, vegetación pequeña y aislada |

Cada punto se clasificó según el píxel central, alternando entre color natural y falso color (NIR, R, G). En falso color la vegetación aparece roja: lo que sale verde, gris, blanco o amarillo no es vegetación. El pasto se distinguió del dosel por su textura lisa y pareja, y por la ausencia de sombra propia. Las copas tienen textura grumosa y sombras entre ellas.

## Fuentes

- Distrito de Medellín, GeoMedellín. *Ortofoto Medellín 2024* (10 cm, R-G-B-NIR). CC BY-SA 4.0.
- Distrito de Medellín, GeoMedellín. *Árbol Urbano* (dic. 2025). CC BY-SA 4.0.
- Distrito de Medellín. *Base Catastral: límites de comunas y corregimientos*.
