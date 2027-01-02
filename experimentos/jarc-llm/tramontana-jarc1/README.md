# Tramontana-JARC-1 STE

Instantánea de `src` del envío a Modal `f98fee534887`. El decoder Tramontana
usa CanonConv, rasgos léxicos de bigramas, atención con valor residual y una
mezcla de generación, copia y sufijos. Las proyecciones QKV, salida de atención,
FFN y cabeza se ternarizan por fila en cada pase. El optimizador mantiene pesos
maestros y aplica el gradiente STE. La EMA se usa para evaluar.

`job.json` conserva la configuración de entrenamiento, semilla y presupuesto.
Se emplearon NorMuon V4 y AdamW, 500 millones de tokens y contexto de 1.000.
Para reproducir el entrenamiento se necesitan el corpus y el tokenizador del
proyecto JARC-LLM y sus dependencias de ejecución. El exportador convierte la
EMA a pesos efectivos de inferencia. Los checkpoints públicos contienen esa
conversión en safetensors.
