# qwen35-muon

Código del entrenamiento JARC-LLM. La configuración exacta se conserva en config-entrenamiento.json. El paquete src procede de la instantánea usada para lanzar la ejecución. Requiere Python 3.12 y CUDA para entrenamiento.

Para instalar, ejecuta uv sync --locked. El corpus y la evaluación son los de CervantesLabs/parametro-golfo en la revisión indicada en la configuración.

Para reproducir el entrenamiento, ejecuta uv run python entrenar.py en una máquina CUDA con recursos suficientes. El programa descarga el corpus de la revisión fijada y ejecuta el entrenamiento y las evaluaciones.

La arquitectura Qwen se basa en la implementación de referencia de Hugging Face Transformers bajo Apache-2.0. Véase la referencia indicada en src/architecture/qwen3_5.py.

Antes de entrenar, instala los recursos oficiales fijados en la revisión a11dab8fbca94d229b0bed94d18f9bf6fbacded5. Clona https://github.com/cervanteslabs/parametro-golfo en recursos/parametro-golfo y comprueba esa revisión. El examen se usa únicamente para evaluar.

El directorio tramo-inicial contiene el código y la configuración del primer envío a Modal. La raíz contiene la instantánea usada para reanudar el entrenamiento.
