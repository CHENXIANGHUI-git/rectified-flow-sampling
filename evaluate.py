"""Compute paired metrics, with prompt-level bootstrap intervals conditional on three seeds."""
import csv,sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from transformers import CLIPModel,CLIPProcessor
from run import grid,plan

def write(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

@torch.inference_mode()
def evaluate(out):
    name='openai/clip-vit-base-patch32'
    model=CLIPModel.from_pretrained(name).eval().cuda()
    processor=CLIPProcessor.from_pretrained(name)
    prompts=Path('prompts.txt').read_text(encoding='utf8').splitlines()
    assert len(prompts)==30
    txt=model.get_text_features(**processor(text=prompts,padding=True,return_tensors='pt').to('cuda'))
    txt=torch.nn.functional.normalize(txt)
    pairs=[(i,s) for i in range(30) for s in [42,123,2026]]
    samples=[]
    for m,b in grid():
        paths=[out/f'{i:02}_{s}_{m}_{b}.png' for i,s in pairs]
        feats=[]
        for j in range(0,len(paths),15):
            imgs=[Image.open(path).convert('RGB') for path in paths[j:j+15]]
            inputs=processor(images=imgs,return_tensors='pt').to('cuda')
            feats.append(model.get_image_features(**inputs))
        samples.append(torch.nn.functional.normalize(torch.cat(feats)))
    feat=torch.stack(samples)
    scores=torch.stack([(feat*txt.repeat_interleave(3,0)).sum(-1),(feat*feat[-1]).sum(-1)],-1).cpu().numpy().astype(float)
    assert np.isfinite(scores).all()
    raw=[]
    summary=[]
    rng=np.random.default_rng(42)
    ix=rng.integers(0,30,(10000,30))
    for k,(m,b) in enumerate(grid()):
        row=dict(method=m,nfe=b,steps=len(plan(m,b)),pairs=90)
        for (i,s),(t,r) in zip(pairs,scores[k]):
            raw.append(dict(method=m,nfe=b,prompt_id=i,seed=s,text=t,ref=r))
        for col,key in enumerate(['text','ref']):
            x=scores[k,:,col]
            delta=x-scores[grid().index(('Euler',b)),:,col]
            lo,hi=np.quantile(delta.reshape(30,3).mean(1)[ix].mean(1),[.025,.975])
            for label,val in zip(['mean','sd','delta','lo','hi','wins'],[x.mean(),x.std(ddof=1),delta.mean(),lo,hi,int((delta>0).sum())]):
                row[key+'_'+label]=round(float(val),7)
        summary.append(row)
    write(out/'paired.csv',raw)
    write(out/'summary.csv',summary)
    print('Evaluated',len(raw),'images')
if __name__=='__main__':
    evaluate(Path(sys.argv[1] if len(sys.argv)>1 else 'results'))
