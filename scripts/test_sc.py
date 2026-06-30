"""Self-consistency upper bound: does majority-vote over N seeds beat single?

If diffusion's stochasticity means wrong answers scatter while right answers
recur, then majority@N should be much higher than single (pass@1). That gap is
the target a 'majority-anchor' could chase. Quick check on gsm8k subset.
"""
import json, re, collections, torch
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion
import sys; sys.path.insert(0,'scripts')
from trace_denoise import build_device_map, DEFAULT_MODEL
ANS=re.compile(r"-?\d[\d,]*")
def pred(t):
    n=ANS.findall(t.replace(",","")); return n[-1] if n else None
def gold_of(a):
    n=ANS.findall(str(a).replace(",","")); return n[-1] if n else str(a)
data=[json.loads(l) for l in open("data/eval/gsm8k.jsonl")][:100]
proc=AutoProcessor.from_pretrained(DEFAULT_MODEL); tok=getattr(proc,'tokenizer',proc)
cfg=DiffusionGemmaForBlockDiffusion.config_class.from_pretrained(DEFAULT_MODEL)
dm=build_device_map(cfg.text_config.num_hidden_layers, torch.cuda.device_count())
m=DiffusionGemmaForBlockDiffusion.from_pretrained(DEFAULT_MODEL,dtype=torch.bfloat16,device_map=dm,local_files_only=True).eval()
N=5
single_ok=maj_ok=0
for i,ex in enumerate(data):
    gold=gold_of(ex["answer"])
    msgs=[{"role":"system","content":"<|think|>"},{"role":"user","content":ex["question"]}]
    enc=proc.apply_chat_template(msgs,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors="pt").to(m.device)
    preds=[]
    for s in range(N):
        torch.manual_seed(100+s); torch.cuda.manual_seed_all(100+s)
        with torch.no_grad():
            o=m.generate(**enc,max_new_tokens=512,max_denoising_steps=48,t_max=0.8,t_min=0.4)
        seq=o.sequences if hasattr(o,'sequences') else o
        txt=tok.decode(seq[0].tolist(),skip_special_tokens=True)
        if isinstance(txt,list): txt=' '.join(map(str,txt))
        preds.append(pred(str(txt)))
    if preds[0]==gold: single_ok+=1
    maj=collections.Counter([p for p in preds if p]).most_common(1)
    if maj and maj[0][0]==gold: maj_ok+=1
    if (i+1)%10==0:
        print(f"{i+1}/100 single={single_ok/(i+1):.3f} maj@{N}={maj_ok/(i+1):.3f}",flush=True)
print(f"\nFINAL single(pass@1)={single_ok/len(data):.4f}  majority@{N}={maj_ok/len(data):.4f}  gap={(maj_ok-single_ok)/len(data)*100:+.2f}pp")
