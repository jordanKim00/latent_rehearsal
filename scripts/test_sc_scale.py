"""Does majority accuracy keep rising with more seeds? maj@{1,3,5,10}.
Also report on HARD subset (items where seed-0 was wrong) — SC should help most there.
"""
import json, re, collections, torch
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion
import sys; sys.path.insert(0,'scripts')
from trace_denoise import build_device_map, DEFAULT_MODEL
ANS=re.compile(r"-?\d[\d,]*")
def pred(t):
    n=ANS.findall(str(t).replace(",","")); return n[-1] if n else None
def gold_of(a):
    n=ANS.findall(str(a).replace(",","")); return n[-1] if n else str(a)
data=[json.loads(l) for l in open("data/eval/gsm8k.jsonl")][:100]
proc=AutoProcessor.from_pretrained(DEFAULT_MODEL); tok=getattr(proc,'tokenizer',proc)
cfg=DiffusionGemmaForBlockDiffusion.config_class.from_pretrained(DEFAULT_MODEL)
dm=build_device_map(cfg.text_config.num_hidden_layers, torch.cuda.device_count())
m=DiffusionGemmaForBlockDiffusion.from_pretrained(DEFAULT_MODEL,dtype=torch.bfloat16,device_map=dm,local_files_only=True).eval()
NMAX=10
def maj(preds_subset):
    c=collections.Counter([p for p in preds_subset if p]); 
    return c.most_common(1)[0][0] if c else None
allpreds=[]; golds=[]
for i,ex in enumerate(data):
    gold=gold_of(ex["answer"]); golds.append(gold)
    msgs=[{"role":"system","content":"<|think|>"},{"role":"user","content":ex["question"]}]
    enc=proc.apply_chat_template(msgs,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors="pt").to(m.device)
    ps=[]
    for s in range(NMAX):
        torch.manual_seed(200+s); torch.cuda.manual_seed_all(200+s)
        with torch.no_grad():
            o=m.generate(**enc,max_new_tokens=512,max_denoising_steps=48,t_max=0.8,t_min=0.4)
        seq=o.sequences if hasattr(o,'sequences') else o
        ps.append(pred(tok.decode(seq[0].tolist(),skip_special_tokens=True)))
    allpreds.append(ps)
    if (i+1)%10==0:
        # running maj@k
        line=f"{i+1}/100 "
        for k in (1,3,5,10):
            acc=sum(1 for pp,g in zip(allpreds,golds) if maj(pp[:k])==g)/len(allpreds)
            line+=f"maj@{k}={acc:.3f} "
        print(line,flush=True)
print("\n=== FINAL maj@k ===")
for k in (1,3,5,10):
    acc=sum(1 for pp,g in zip(allpreds,golds) if maj(pp[:k])==g)/len(data)
    print(f"  maj@{k} = {acc:.4f}")
# hard subset: seed-0 wrong
hard=[(pp,g) for pp,g in zip(allpreds,golds) if pp[0]!=g]
print(f"\nHARD subset (seed0 wrong, n={len(hard)}):")
for k in (1,3,5,10):
    acc=sum(1 for pp,g in hard if maj(pp[:k])==g)/max(1,len(hard))
    print(f"  maj@{k} = {acc:.4f}")
