import argparse,random,time,csv
from pathlib import Path
import model as M
import torch
from torchvision.utils import save_image

def plan(name,b):
    if b<4 or b%4: raise ValueError('budget must be a positive multiple of four')
    e,m='E'*(b//2),'M'*(b//4)
    plans={'Euler':e+e,'Midpoint':m+m,'Heun':'H'*(b//2),
           'Early':m+e,'Middle':e[:b//4]+m+e[b//4:],'Late':e+m}
    return plans[name]

def solve(v,z,name,b):
    steps=plan(name,b)
    h=1/len(steps)
    calls=0
    for i,k in enumerate(steps):
        t=i*h
        a=v(z,t)
        calls+=1
        if k=='M':
            a=v(z+h*a/2,(i+.5)*h)
            calls+=1
        elif k=='H':
            a=(a+v(z+h*a,(i+1)*h))/2
            calls+=1
        z=z+h*a
    assert calls==b
    return z

def grid():
    return [(m,b) for b in [4,8,12,16,24,32] for m in ['Euler','Midpoint','Heun','Middle']]+[('Early',16),('Late',16),('Euler',64)]

@torch.inference_mode()
def run():
    p=argparse.ArgumentParser()
    p.add_argument('--out',default='results')
    p.add_argument('--weights',default=M.CKPT_PATH)
    p.add_argument('--batch',type=int,default=5)
    p.add_argument('--bench',action='store_true')
    args=p.parse_args()
    M.CKPT_PATH=args.weights
    out=Path(args.out)
    out.mkdir(exist_ok=True,parents=True)
    model,tok,enc,vae,_,length=M.load_model_and_encoders('cuda')
    prompts=Path('prompts.txt').read_text(encoding='utf8').splitlines()
    def embed(x):return M.encode_prompt(tok,enc,x,length,'cuda',True)
    u,um=embed('')
    cache=[embed(q) for q in prompts]

    items=[(i,s) for s in [42,123,2026] for i in range(len(prompts))]
    rng=random.Random(2026)
    if args.bench:
        items=items[:1]
        args.batch=1
    for j in range(0,len(items),args.batch):
        group=items[j:j+args.batch]
        n=len(group)
        c,cm=[torch.cat(x) for x in zip(*(cache[i] for i,s in group))]
        z=torch.cat([torch.randn(1,4,32,32,device='cuda',generator=torch.Generator(device='cuda').manual_seed(s)) for i,s in group])
        def v(x,t):
            return M.velocity_fn(model,x,torch.full((n,),t,device='cuda'),c,cm,3.,u.expand(n,-1,-1),um.expand(n,-1),True,True)
        def generate(m,b):
            latent=solve(v,z,m,b)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                return (vae.decode(latent/M.VAE_SCALE).sample.clamp(-1,1)+1)/2
        if args.bench:
            for _ in range(3):generate('Middle',16)
            with (out/'timing.csv').open('w',newline='') as f:
                w=csv.writer(f)
                w.writerow(['method','nfe','repeat','seconds'])
                for r in range(5):
                    jobs=grid()[:24]
                    rng.shuffle(jobs)
                    for m,b in jobs:
                        torch.cuda.synchronize()
                        start=time.perf_counter()
                        generate(m,b)
                        torch.cuda.synchronize()
                        w.writerow([m,b,r,time.perf_counter()-start])
            return
        for m,b in grid():
            paths=[out/f'{i:02}_{s}_{m}_{b}.png' for i,s in group]
            if all(x.exists() for x in paths):continue
            images=generate(m,b).cpu()
            for x,path in zip(images,paths):
                tmp=path.with_suffix('.tmp.png')
                save_image(x,tmp)
                tmp.replace(path)
        print('completed',j+n,'/',len(items),flush=True)
if __name__=='__main__':run()
