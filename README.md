# Reconocimiento de emociones con OpenCV

Aplicación gráfica que detecta un rostro y clasifica la expresión en una de cuatro categorías: **Enojo**, **Felicidad**, **Sorpresa** o **Tristeza**. El proyecto usa el detector Haar de OpenCV y un clasificador LBPH entrenado con imágenes capturadas desde la webcam.

## Demostración

<div align="center">
  <img src="emociones.gif" alt="Demostración de clasificación de expresiones faciales" width="900">
  <p><em>Detección del rostro y resultado de la clasificación en vivo.</em></p>
</div>

## Funciones

- Clasifica expresiones en tiempo real desde la webcam o en una fotografía.
- Captura muestras guiadas para cada una de las cuatro categorías.
- Muestra el progreso de captura y la cantidad de muestras disponibles por categoría.
- Entrena y actualiza el modelo LBPH desde la interfaz.
- Permite elegir la cámara y la resolución, ajustar el brillo y activar la vista espejo.
- Muestra una categoría como no identificada cuando la coincidencia no supera el umbral.
- Guarda las imágenes de entrenamiento en carpetas locales dentro de `Data/`.

## Requisitos e instalación

Se necesita Python y OpenCV con el módulo `cv2.face`. Instala las dependencias desde esta carpeta:

```bash
python -m pip install opencv-contrib-python numpy
```

Si `cv2.face` no está disponible y tienes `opencv-python` instalado, quítalo antes de instalar la versión contrib:

```bash
python -m pip uninstall opencv-python
python -m pip install --upgrade opencv-contrib-python numpy
```

## Iniciar

```bash
python reconocimiento_emociones_menu.py
```

## Flujo de trabajo

1. Abre **Capturar datos** y selecciona una categoría.
2. Elige la cámara y la resolución, inicia la captura y presenta el rostro con distintas expresiones.
3. Repite el proceso para las cuatro categorías. Se necesitan al menos **10 muestras válidas por categoría** para entrenar; cada sesión captura hasta 50.
4. Abre **Entrenamiento** y pulsa **Entrenar modelo**. El entrenamiento usa hasta 60 muestras por categoría y conserva hasta 180 imágenes guardadas de cada una.
5. En **Reconocer**, inicia la cámara o selecciona una fotografía para ver la clasificación.

El control de brillo se aplica a la imagen dentro del programa. El control de umbral ayuda a regular cuándo una predicción aparece como no identificada.

## Archivos principales

| Archivo o carpeta | Descripción |
| --- | --- |
| `reconocimiento_emociones_menu.py` | Interfaz de captura, entrenamiento y reconocimiento. |
| `modelo_emociones_lbph.yml` | Modelo LBPH disponible en el proyecto. |
| `etiquetas_emociones.json` | Relaciona las etiquetas del modelo con las categorías. |
| `Emojis/` | Imágenes que acompañan la clasificación en pantalla. |
| `Data/` | Muestras de entrenamiento organizadas por categoría; Git la ignora. |
| `emociones.gif` | Demostración visual del proyecto. |

Las imágenes de `Data/` no se incluyen en GitHub. Si clonas el proyecto y quieres entrenar con tus propias muestras, créalas desde **Capturar datos**.

## Autor y contacto

- Sitio web: [arturoletonaporras.com](https://arturoletonaporras.com/)
- Correo: [soyarturlp@gmail.com](mailto:soyarturlp@gmail.com)
