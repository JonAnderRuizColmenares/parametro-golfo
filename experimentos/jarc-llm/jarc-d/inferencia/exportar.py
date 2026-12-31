from pathlib import Path
import json, shutil, zipfile, time
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
root=Path("resultados/envios-minigolfo")
src=root/"exportador"
runs=[("qwen35",[5909,14772,29544,44316,59088],Path("resultados/modal/4ffe284a4c3c/job.json")),("jarc-d",[6093,15232,30464,45696,60927],Path("resultados/modal/c8ce3859f1c1/job.json"))]
token=Path("recursos/parametro-golfo/tokenizer/spanislm-16k-baseline/tokenizer.json")
tok=Tokenizer.from_file(str(token))
for n,pasos,job in runs:
 cfg=json.loads(job.read_text())["pipeline"]["architecture"]["config"]
 cfg["linear_attention"]["implementation"]="torch"
 for pct,step in zip([10,25,50,75,100],pasos):
  p=root/"pesos"/n/f"step-{step:012d}"/"weights.pt"
  while True:
   try:
    with zipfile.ZipFile(p) as z:
     if z.testzip() is None: break
   except (OSError,zipfile.BadZipFile): pass
   time.sleep(20)
  d=torch.load(p,map_location="cpu",weights_only=True)
  mapped={}
  for k,v in d.items():
   if k.endswith(".attention.in_proj.weight"):
    prefix=k.removesuffix("in_proj.weight")
    layer=int(k.split(".")[1])
    if (layer+1)%cfg["full_attention_every"]==0:
     a=cfg["full_attention"]; sizes=[2*a["heads"]*a["head_size"],a["key_value_heads"]*a["head_size"],a["key_value_heads"]*a["head_size"]]; keys=["query_gate","key","value"]
    else:
     a=cfg["linear_attention"]; kw=a["heads"]*a["key_head_size"]; vw=a["heads"]*a["value_head_size"]; sizes=[2*kw+vw,vw,2*a["heads"]]; keys=["qkv","gate","controls"]
    for key,part in zip(keys,v.split(sizes,dim=0)): mapped["model."+prefix+key+".weight"]=part.contiguous().clone()
   else: mapped["model."+k]=v.contiguous().clone()
  out=root/"exportados"/n/f"ck_{pct:03d}";out.mkdir(parents=True,exist_ok=True)
  config={"model_type":"jarc-hybrid","architectures":["JarcForCausalLM"],"auto_map":{"AutoConfig":"configuration_jarc.JarcConfig","AutoModelForCausalLM":"modeling_jarc.JarcForCausalLM"},"architecture_config":cfg,"vocab_size":cfg["vocab_size"],"max_position_embeddings":cfg["context_length"],"tie_word_embeddings":False,"bos_token_id":1,"eos_token_id":1}
  (out/"config.json").write_text(json.dumps(config,indent=2)+"\n")
  for f in ["configuration_jarc.py","modeling_jarc.py"]: shutil.copy2(src/f,out/f)
  shutil.copy2(token,out/"tokenizer.json")
  (out/"tokenizer_config.json").write_text(json.dumps({"tokenizer_class":"PreTrainedTokenizerFast","model_max_length":1000},indent=2)+"\n")
  save_file(mapped,str(out/"model.safetensors"),metadata={"format":"pt"})
  print("Exportado",n,pct,flush=True)
  del d,mapped
