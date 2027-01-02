"""Exporta los cinco cortes STE como pesos efectivos para inferencia HF."""

import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, 'src')
from architecture.tramontana_jarc1 import ArquitecturaTramontanaJARC1
from architecture.tramontana_original.model_frontier import GolfoFrontierLM
from schemas.architecture import TramontanaJARC1Config

base = Path('resultados/envios-minigolfo')
pesos = base / 'pesos/tramontana-jarc1'
destino = base / 'exportados/tramontana-jarc1'
tokenizador = Path('recursos/parametro-golfo/tokenizer/spanislm-16k-baseline/tokenizer.json')
torch.set_num_threads(2)
modelo = ArquitecturaTramontanaJARC1(TramontanaJARC1Config(backend_ste='torch', kernels_triton=False)).eval()
config = modelo.modelo.config.to_dict()
config.update({'architectures': ['GolfoFrontierLM'], 'auto_map': {
    'AutoConfig': 'model_frontier.GolfoFrontierConfig',
    'AutoModelForCausalLM': 'model_frontier.GolfoFrontierLM',
}, 'tie_word_embeddings': False})

for porcentaje, paso in zip((10, 25, 50, 75, 100), (1563, 3907, 7813, 11719, 15625)):
    estado = torch.load(pesos / f'step-{paso:012d}/weights.pt', map_location='cpu', weights_only=True)
    modelo.load_state_dict(estado, strict=True)
    efectivo = {}
    for nombre, tensor in estado.items():
        clave = nombre.removeprefix('modelo.')
        ternario = (clave == 'head.weight' or
                    clave.startswith('layers.') and clave.endswith(('.qkv.weight', '.proj.weight',
                                                                    '.ffn.up.weight', '.ffn.down.weight')))
        if ternario:
            escala = tensor.float().abs().mean(dim=-1, keepdim=True)
            tensor = torch.where(tensor > escala * .5, escala, torch.where(tensor < -escala * .5, -escala, 0.))
        efectivo[clave] = tensor.contiguous().clone()
    if porcentaje == 100:
        referencia = GolfoFrontierLM(modelo.modelo.config).eval()
        referencia.load_state_dict(efectivo, strict=True)
        ids = torch.tensor([[1, 12, 35, 91, 824, 553, 17, 44]])
        with torch.inference_mode():
            diferencia = (modelo.modelo(ids).logits - referencia(ids).logits).abs().max().item()
        print('Diferencia máxima de logits FP32', diferencia, flush=True)
        if diferencia > 0.0001:
            raise ValueError('La exportación no reproduce los pesos STE')
        del referencia
    carpeta = destino / f'ck_{porcentaje:03d}'
    carpeta.mkdir(parents=True, exist_ok=True)
    (carpeta / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    (carpeta / 'tokenizer_config.json').write_text(json.dumps({'tokenizer_class': 'PreTrainedTokenizerFast', 'model_max_length': 1000}) + '\n')
    shutil.copy2(tokenizador, carpeta / 'tokenizer.json')
    shutil.copy2('src/architecture/tramontana_original/model_frontier.py', carpeta / 'model_frontier.py')
    shutil.copy2('src/architecture/tramontana_original/LICENSE', carpeta / 'LICENSE')
    save_file(efectivo, str(carpeta / 'model.safetensors'), metadata={'format': 'pt'})
    print('Exportado', porcentaje, flush=True)
    del estado, efectivo
