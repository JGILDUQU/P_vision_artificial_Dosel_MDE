# Detección del dosel arbóreo urbano de Medellín

Proyecto de Visión por Computador · Universidad Nacional de Colombia, Sede Medellín · 2026-2

Este proyecto estima la cobertura de copas de árboles y palmas en la zona urbana de Medellín usando la ortofoto de 2024. Compara una línea base espectral basada en NDVI y el umbral de Otsu con una U-Net de cuatro bandas, y produce mapas de cobertura para las 16 comunas urbanas.

## Pregunta de investigación

¿Puede un modelo de visión por computador identificar el dosel arbóreo en la ortofoto de Medellín de 2024 y distinguirlo del pasto, las sombras y las superficies construidas?

## Resumen de resultados

| Resultado | Valor |
|---|---:|
| Área urbana analizada | 100,28 km² |
| Mosaicos procesados | 304 |
| Recortes de 512 × 512 píxeles | 184 |
| Puntos manuales | 4.600: 1.085 dosel, 3.370 no dosel y 145 inciertos |
| Máscaras completas de prueba | 25 |
| Umbral NDVI de Otsu | 0,2539 |
| Mejor F1 de validación U-Net | 0,8926 en la época 12 |
| Cobertura estimada por U-Net en la ciudad | 28,21 % de píxeles válidos |
| Vegetación estimada por NDVI en la ciudad | 33,81 % de píxeles válidos |

En la evaluación directa sobre los 601 puntos seguros de prueba, la U-Net obtuvo F1 = 0,8305 frente a 0,7910 con NDVI + Otsu. En las 25 máscaras de prueba, el F1 por píxel fue 0,7712 para U-Net y 0,7072 para NDVI + Otsu. Estos resultados describen el conjunto evaluado y no equivalen a una medición de campo de toda la ciudad.

El análisis complementario compara también las predicciones de las teselas del mapa urbano. En esa comparación, el F1 fue 0,825 para U-Net y 0,791 para NDVI. La diferencia no fue significativa al 5 % (McNemar, p = 0,059; intervalo bootstrap por recorte del 95 % para la diferencia de F1: −0,014 a 0,073). La U-Net tuvo mayor IoU que NDVI en 17 de las 25 máscaras.

## Datos y metodología

### Fuentes y cobertura

- Ortofoto Medellín 2024 de GeoMedellín, con bandas R, G, B y NIR. Los datos se procesan a 32 cm por píxel en EPSG:9377.
- Límites de comunas de la Base Catastral de Medellín.
- Inventario Árbol Urbano de GeoMedellín, actualizado en diciembre de 2025.

La zona urbana está cubierta por 304 mosaicos de 2.000 × 2.000 píxeles. Los mosaicos GeoTIFF son voluminosos y se comparten por fuera del repositorio; deben ubicarse en `datos\orto32\` o en una carpeta de datos externa configurada con `PROYECTO_DATOS`. link dataset: https://drive.google.com/drive/folders/1LinH6iU34UEmXnC-BsH2Rpszjrn1e5Yg

### Conjunto de datos y etiquetas

Se seleccionaron 184 recortes de 512 × 512 píxeles (aproximadamente 164 m por lado), repartidos por comuna e incluyendo recortes con vegetación lisa y pasto. Los recortes se separaron en entrenamiento (124), validación (35) y prueba (25) por bloques espaciales, de modo que bloques vecinos no se repartan entre particiones.

Cada recorte tiene 25 puntos de referencia. De los 4.600 puntos, 1.085 se etiquetaron como dosel, 3.370 como no dosel y 145 como inciertos. Los inciertos no se usan para entrenar ni para calcular las métricas de clasificación. Además, 25 recortes de prueba tienen máscaras completas dibujadas y revisadas en CVAT; estas máscaras se reservan para la evaluación por píxel.

### Modelos

**NDVI + Otsu.** El NDVI se calcula con las bandas NIR y roja: `(NIR - R) / (NIR + R)`. Otsu determina un único umbral a partir de todos los píxeles válidos de los recortes de entrenamiento (32.505.827 píxeles en los datos actuales). También se evalúa un umbral fijo de 0,29. NDVI identifica vegetación, no exclusivamente copas de árboles.

**U-Net.** La red recibe las cuatro bandas R, G, B y NIR, normalizadas con estadísticas calculadas solo en entrenamiento. Usa un encoder ResNet-18 inicializado con ImageNet y dos clases de salida. La supervisión es dispersa: alrededor de cada punto seguro se marca un bloque de 3 × 3 píxeles y el resto de la máscara se ignora en la pérdida. Se entrenó con AdamW durante 70 épocas; se conserva el checkpoint con mejor F1 de validación, alcanzado en la época 12. La ejecución de referencia se hizo en una GTX 1650 SUPER.

La configuración de referencia usa entropía cruzada ponderada (`ignore_index=255`), AdamW con `lr=3e-4` y `weight_decay=1e-4`, y un planificador cosine annealing. En GPU se usa lote 4 con acumulación de 2 pasos (lote efectivo 8); en CPU, lote 8. Los aumentos de entrenamiento incluyen rotaciones de 90°, volteo horizontal y variación de brillo RGB entre 0,75 y 1,25.

### Evaluación y mapa urbano

Los métodos se comparan en los puntos seguros de prueba y, por separado, en todos los píxeles válidos de las 25 máscaras. Para el mapa, cada mosaico se procesa en ventanas de 512 × 512 píxeles; las predicciones U-Net en las zonas solapadas se promedian. Se guardan dos bandas por mosaico: dosel U-Net y vegetación NDVI.

El inventario se usa como referencia externa parcial, no como verdad de terreno: sus ubicaciones representan árboles registrados, principalmente en espacio público, y no delimitan las copas. El código considera un árbol sobre dosel si una ventana de 3 × 3 píxeles alrededor de su ubicación intersecta una predicción positiva.

## Métricas de prueba

| Método | F1 en puntos (601) | IoU en puntos | F1 por píxel (25 máscaras) | IoU por píxel |
|---|---:|---:|---:|---:|
| NDVI + Otsu | 0,7910 | 0,6543 | 0,7072 | 0,5470 |
| NDVI, umbral 0,29 | 0,8000 | 0,6667 | 0,7137 | 0,5549 |
| U-Net | 0,8305 | 0,7101 | 0,7712 | 0,6277 |

En los recortes de validación seleccionados por tener mucho pasto, la precisión fue 0,413 con NDVI y 0,888 con U-Net (218 puntos). Es un análisis exploratorio: el subconjunto pertenece a validación y se usó durante la selección del modelo, por lo que su resultado puede ser optimista. La partición de prueba no contiene recortes marcados como `pasto`.

El análisis por firmas espectrales también muestra el reto de la línea base: la mediana de NDVI fue 0,581 para dosel y 0,442 para pasto; el 96,0 % de los puntos de dosel y el 71,8 % de los puntos de pasto superaron el umbral de Otsu. La textura local del NIR ayuda a caracterizar estos grupos, pero no sustituye la evaluación con etiquetas.

## Interpretación y límites

- La U-Net combina las cuatro bandas y el contexto espacial; esto es consistente con su mejor desempeño en el subconjunto con pasto. Sin embargo, la comparación estadística global de las predicciones del mapa no permite afirmar una mejora concluyente al nivel de significancia del 5 %.
- El 33,81 % calculado con NDVI es vegetación espectral, no cobertura de dosel. La estimación U-Net de 28,21 % es más específica para copas, pero las máscaras de prueba indican que el modelo todavía puede sobreestimar: en esos recortes predijo dosel en cerca del 23,2 % de los píxeles válidos frente a aproximadamente 17,0 % en la referencia manual.
- El etiquetado de puntos y las máscaras fueron realizados por una sola persona; no hay una medición de acuerdo entre anotadores. La resolución de 32 cm dificulta detectar copas pequeñas, y las sombras y los bordes siguen siendo fuentes de error.
- La correlación de Spearman entre árboles registrados por km² y vegetación NDVI fue 0,503 (p = 0,047; 16 comunas). Es una asociación moderada con vegetación, no una validación independiente de la cobertura de dosel.

## Estructura del proyecto

```text
guia_maestra.ipynb            Notebook ejecutable, organizado por etapas
codigo\
  preparar_inventario.py       Extrae el inventario a CSV
  preparar_etiquetado.py       Genera recortes, puntos y particiones
  etiquetar.py                 Interfaz local para etiquetar puntos
  revisar_etiquetas.py         Revisa el CSV de etiquetas
  verificar_datos.py           Comprueba insumos de entrenamiento
  linea_base.py                NDVI + Otsu
  entrenar_unet.py             Entrena la U-Net
  evaluar.py                   Evalúa en puntos y máscaras
  mapa_ciudad.py               Predice mosaicos y resume por comuna
  analisis_complementario.py   Genera estadísticas y firmas adicionales
  ejecutar_todo.py             Lanzador opcional de verificación, etapas 6 y 7
datos\
  orto32\                      Mosaicos GeoTIFF compartidos por separado
  comunas.geojson              Límites de comunas
  indice_mosaicos.csv           Índice espacial de los mosaicos
  arbol_urbano.gpkg             Inventario original
  arboles_medellin_urbano.csv   Inventario procesado
  mascaras\SegmentationClass\   Máscaras manuales de prueba
etiquetas\
  recortes\                     GeoTIFF de los 184 recortes
  recortes.csv                  Metadatos y particiones
  puntos.csv                    Coordenadas de los puntos
  etiquetas_Esteban.csv         Etiquetas manuales
  cvat\                         Imágenes para máscaras completas
modelos\
  unet_dosel.pt                 Checkpoint seleccionado
resultados\
  metricas.csv                  Métricas de etapas 6 y 8
  dosel_por_comuna.csv          Resumen urbano
  dosel\                        GeoTIFF de predicción por mosaico
docs\
  informe_metodologico.html     Explicación visual del flujo y los resultados
```

## Ejecución local

Los comandos se ejecutan desde la raíz del repositorio. No se requiere Google Colab. Para preparar un entorno nuevo en Windows PowerShell:

```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r codigo\requirements.txt
```

Si ya existe un entorno `venv`, actívalo y evita recrearlo. Para usar los datos desde otra carpeta, define `PROYECTO_DATOS` antes de iniciar Python; esa carpeta debe contener `datos\` y `etiquetas\`. Los modelos y resultados se guardan en el repositorio:

```powershell
$env:PROYECTO_DATOS = "D:\DatosDosel"
```

Secuencia de procesamiento:

```powershell
python codigo\preparar_inventario.py
python codigo\preparar_etiquetado.py
python codigo\etiquetar.py "Esteban"
python codigo\revisar_etiquetas.py "Esteban"
python codigo\verificar_datos.py
python codigo\linea_base.py
python codigo\entrenar_unet.py
python codigo\evaluar.py --con-mascaras
python codigo\mapa_ciudad.py
python codigo\analisis_complementario.py --repeticiones 5000
```

La preparación del etiquetado vuelve a crear `recortes.csv`, `puntos.csv` y los recortes; antes de repetirla, conserva una copia de las etiquetas y máscaras manuales. La etapa de máscaras requiere revisión manual en CVAT y exportación a `datos\mascaras\SegmentationClass\`. El entrenamiento puede tardar y sobrescribe el checkpoint y el historial; ejecútalo solo si deseas volver a entrenar. El notebook `guia_maestra.ipynb` permite ejecutar las etapas computacionales en orden y valida las anotaciones manuales. Por defecto conserva los recortes y reutiliza el checkpoint existente; `Run All` vuelve a calcular la línea base, evaluación, mapas urbanos y análisis complementario. `ejecutar_todo.py` facilita la verificación y las etapas 6–7, pero no ejecuta la evaluación, el mapa urbano ni el análisis complementario.

## Resultados y guías

- [Informe metodológico paso a paso](docs/informe_metodologico.html)
- [Guía maestra local](guia_maestra.ipynb)
- [Presentación final](resultados/Presentación%20Final%20Proyecto%20Doseles%20VC.html)
- [Métricas de evaluación](resultados/metricas.csv)
- [Resumen por comuna](resultados/dosel_por_comuna.csv)
- [Análisis complementario](resultados/analisis_complementario.json)

## Fuentes de datos

- Distrito de Medellín, GeoMedellín. *Ortofoto Medellín 2024* (bandas R-G-B-NIR), licencia CC BY-SA 4.0.
- Distrito de Medellín, GeoMedellín. *Árbol Urbano*, diciembre de 2025, licencia CC BY-SA 4.0.
- Distrito de Medellín. *Base Catastral: límites de comunas y corregimientos*.
