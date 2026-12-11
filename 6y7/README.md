# Etapas 6 y 7: Línea base NDVI + Otsu y Entrenamiento U-Net

Carpeta independiente con la solución completa para las etapas 6 y 7 del proyecto **Detección del dosel arbóreo urbano en Medellín**.

## Estructura

```
6y7/
├── README.md                    # Este archivo
├── requirements.txt             # Dependencias Python
├── codigo/
│   ├── verificar_datos.py       # Verificación rápida de datos
│   ├── linea_base.py            # Etapa 6: NDVI + Otsu (script)
│   ├── entrenar_unet.py         # Etapa 7: U-Net (script para Colab/local)
│   └── entrenar_unet.ipynb      # Etapa 7: U-Net (notebook para Colab)
├── resultados/                  # Se crea al ejecutar
│   ├── figuras/
│   │   ├── hist_ndvi_entrenamiento.png
│   │   └── curva_entrenamiento.png
│   ├── umbral_ndvi.txt          # Umbral Otsu (etapa 6)
│   ├── linea_base.csv           # Métricas línea base (etapa 6)
│   ├── entrenamiento.csv        # Curva de entrenamiento (etapa 7)
│   └── curva_aprendizaje.csv    # Opcional: 25%/50%/100% datos
└── modelos/                     # Se crea al ejecutar etapa 7
    └── unet_dosel.pt            # Mejor modelo (pesos + stats)
```

## Requisitos

```bash
pip install -r requirements.txt
```

Para etapa 7 (U-Net) en GPU:
```bash
pip install segmentation-models-pytorch
# Requiere CUDA/PyTorch con GPU (T4 en Colab recomendado)
```

## Datos de entrada

Los scripts esperan la estructura del proyecto original. Tienes dos opciones:

### Opción 1: Variable de entorno (recomendado)
Define `PROYECTO_DATOS` apuntando a la carpeta `Proyecto_Dosel_VC` (la que contiene `etiquetas/`, `datos/`, `codigo/`):

```bash
# Linux/Mac
export PROYECTO_DATOS=/ruta/a/Proyecto_Dosel_VC

# Windows PowerShell
$env:PROYECTO_DATOS="C:\ruta\a\Proyecto_Dosel_VC"

# Windows CMD
set PROYECTO_DATOS=C:\ruta\a\Proyecto_Dosel_VC
```

### Opción 2: Ubicación por defecto
Los scripts buscan automáticamente en:
```
../Proyecto_Dosel_VC-20261211T214056Z-1-002/Proyecto_Dosel_VC/
├── etiquetas/
│   ├── recortes.csv
│   ├── puntos.csv
│   ├── etiquetas_Esteban.csv
│   └── recortes/*.tif (184 archivos)
```

Estructura esperada dentro de `PROYECTO_DATOS`:
```
Proyecto_Dosel_VC/
├── etiquetas/
│   ├── recortes.csv
│   ├── puntos.csv
│   ├── etiquetas_Esteban.csv
│   └── recortes/          # 184 archivos .tif
└── ... (otras carpetas)
```

## Ejecución

### 1. Verificar datos (opcional pero recomendado)
```bash
cd 6y7
python codigo/verificar_datos.py
```

### 2. Etapa 6: Línea base NDVI + Otsu
```bash
python codigo/linea_base.py
```

**Salidas esperadas:**
- `resultados/umbral_ndvi.txt` — Umbral de Otsu (ej: `0.2847`)
- `resultados/linea_base.csv` — Métricas por umbral (Otsu, 0.29) y partición (validación, prueba, prueba-pasto)
- `resultados/figuras/hist_ndvi_entrenamiento.png` — Histograma con umbrales marcados

### 3. Etapa 7: Entrenamiento U-Net

#### Opción A: Script Python (local o Colab)
```bash
python codigo/entrenar_unet.py
```

#### Opción B: Notebook Jupyter/Colab (recomendado para Colab)
```bash
jupyter notebook codigo/entrenar_unet.ipynb
```
En Colab: sube el notebook, monta Drive, ajusta `PROJECT_PATH` y ejecuta todas las celdas.

**Salidas esperadas:**
- `modelos/unet_dosel.pt` — Checkpoint con `state_dict`, `mean`, `std`, `encoder`, `best_epoch`, `best_f1`
- `resultados/entrenamiento.csv` — Una fila por época: loss, val_f1, val_iou
- `resultados/figuras/curva_entrenamiento.png` — Gráficas loss + métricas
- `resultados/curva_aprendizaje.csv` — (Opcional) F1 val con 25%, 50%, 100% datos

## Hiperparámetros clave (etapa 7)

| Parámetro | Valor |
|-----------|-------|
| Arquitectura | U-Net + ResNet18 (ImageNet) |
| Canales entrada | 4 (R, G, B, NIR) |
| Clases salida | 2 (dosel, no_dosel) |
| Pérdida | CrossEntropy(ignore_index=255, weight=[1, 3.1]) |
| Optimizador | AdamW lr=3e-4, wd=1e-4 |
| Scheduler | Cosine Annealing |
| Batch size | 8 |
| Épocas | 70 |
| Aumentaciones | Rot90, Flip H, Brightness/Contrast RGB (0.75-1.25) |
| Etiquetas | Dispersas: bloques 3x3 en puntos (255=ignore) |

## Para el informe

### Etapa 6
- Valor del umbral Otsu vs 0.29 fijo
- Tabla de métricas en prueba (F1, IoU, Precision, Recall, Kappa)
- Análisis de recortes `motivo=pasto`: caída de precisión evidencia confusión pasto/dosel

### Etapa 7
- Configuración: encoder, loss, pesos, aumentaciones, épocas
- Curva de entrenamiento (loss, F1, IoU) y época elegida
- F1 de validación del mejor modelo
- Curva de aprendizaje (si se ejecutó)

## Uso en etapas 8 y 9

Los archivos generados se usan directamente:
- `resultados/umbral_ndvi.txt` → Etapa 8 y 9 (NDVI)
- `modelos/unet_dosel.pt` → Etapa 8 y 9 (U-Net prediction)
- `resultados/entrenamiento.csv` + figuras → Informe final

## Troubleshooting

| Problema | Solución |
|----------|----------|
| `FileNotFoundError: recortes.csv` | Verifica `BASE` en el script; datos deben estar en la ruta relativa |
| `CUDA out of memory` | Reduce `BATCH_SIZE` a 4 o 2 |
| `segmentation_models_pytorch not found` | `pip install segmentation-models-pytorch` |
| NDVI NaN | El script maneja división por cero con `1e-6` |
| Métricas NaN | Verifica que haya puntos `dosel` y `no_dosel` en la partición |

## Contacto / Contexto

Proyecto: **Visión por Computador · Universidad Nacional de Colombia, Sede Medellín · 2026-2**
Pregunta de investigación: *¿Puede un modelo de visión por computador identificar el dosel arbóreo en la ortofoto 2024 de Medellín y distinguirlo del pasto, las sombras y las superficies construidas?*