# Práctica LLM – Fine-tuning con QLoRA para lenguaje legal claro

## Descripción general

En esta práctica se desarrolla un pipeline completo para el fine-tuning de un modelo de lenguaje (LLM) orientado a la **simplificación de texto legal** y su conversión a **lenguaje claro**, utilizando técnicas de fine-tuning eficiente mediante **QLoRA**.

El objetivo principal es adaptar un modelo base generalista al dominio jurídico, mejorando la claridad, estructura y adecuación de las respuestas frente al modelo original, manteniendo un uso eficiente de recursos computacionales.

El trabajo se ha realizado principalmente en **Google Colab con GPU**, debido a los requisitos de memoria y cómputo del entrenamiento.

---

## Objetivos de la práctica

- Preparar un dataset de tipo *instruction-following* para el dominio legal.
- Realizar fine-tuning eficiente de un LLM usando **QLoRA (PEFT + LoRA)**.
- Comparar el comportamiento del modelo base frente al modelo fine-tuned.
- Evaluar cualitativamente mejoras en:
  - Claridad del lenguaje
  - Fidelidad al texto legal original
  - Neutralidad (sin asesoramiento legal)
- Documentar todo el proceso de forma reproducible.

---

### Descripción de los notebooks

#### `01_dataset_legal_plain_language.ipynb`
- Generación y preparación del dataset legal.
- Construcción de ejemplos `instruction / input / output`.
- Formato JSONL.
- División en conjuntos `train`, `validation` y `test`.
- Control de neutralidad y ausencia de asesoramiento legal.

#### `02_finetune_qlora_colab.ipynb`
- Ejecución en Google Colab con GPU.
- Carga del modelo base.
- Configuración de cuantización 4-bit.
- Aplicación de LoRA (QLoRA).
- Entrenamiento del modelo.
- Gestión de problemas de memoria (RAM/VRAM).
- Evaluación comparativa base vs fine-tuned.
- Inferencia final con prompts no vistos.

---

## Modelo utilizado

- **Modelo base:** TinyLlama / modelo equivalente de tamaño reducido
- **Motivo de elección:**
  - Compatible con GPU T4
  - Permite fine-tuning eficiente con QLoRA
  - Buen rendimiento en tareas de lenguaje claro

---

## Metodología

1. **Preparación del dataset**
   - Textos legales sintéticos y controlados.
   - Formato instruction-following.
   - Outputs estructurados (listas 1) 2) 3)).
   - Sin datos personales ni asesoramiento legal.

2. **Fine-tuning**
   - Técnica: QLoRA (quantización 4-bit + LoRA).
   - Entrenamiento en Google Colab con GPU.
   - Uso de `transformers`, `peft` y `trl`.
   - Ajustes para evitar errores de memoria y tipos de dato (BF16 / FP16).

3. **Evaluación**
   - Comparación cualitativa modelo base vs modelo fine-tuned.
   - Uso de prompts nuevos no vistos durante el entrenamiento.
   - Análisis manual de claridad, fidelidad y neutralidad.
   - Resultados almacenados en CSV.

---

## Evaluación y resultados

Se evaluaron:
- 20 ejemplos del conjunto de validación.
- 5 prompts completamente nuevos.

Los resultados muestran que el modelo fine-tuned:
- Sigue mejor las instrucciones.
- Produce respuestas más claras y estructuradas.
- Reduce ambigüedad y generalizaciones.
- Se ajusta mejor al dominio legal sin dar asesoramiento.

El archivo `reports/comparativa_base_vs_finetuned.csv` contiene la comparativa detallada.

---

## Consideraciones técnicas

- Los pesos del modelo entrenado **no se incluyen** en el repositorio debido a su tamaño.
- Los modelos y checkpoints se almacenan en Google Drive durante la ejecución en Colab.
- El repositorio contiene únicamente el código necesario para reproducir el proceso.

---

## Ejecución

El proyecto está diseñado para ejecutarse en **Google Colab**.

Pasos generales:
1. Abrir el notebook `02_finetune_qlora_colab.ipynb` en Colab.
2. Activar GPU.
3. Ejecutar las celdas en orden.

El notebook incluye comentarios explicativos en cada fase.

---

## Limitaciones y trabajo futuro

- Dataset reducido y sintético.
- Evaluación principalmente cualitativa.
- Posible mejora con:
  - Más datos reales.
  - Métricas automáticas.
  - Modelos de mayor tamaño.

---

