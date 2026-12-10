import argparse, json, pathlib
import numpy as np
import torch
from stable_baselines3 import SAC
from warehouse_nav.env import Warehouse

def main():
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=['collect','bc','sac','eval']); p.add_argument('--episodes',type=int,default=20); p.add_argument('--steps',type=int,default=30000); p.add_argument('--seed',type=int,default=42); p.add_argument('--model',default='runs/bc'); p.add_argument('--output',default='runs/sac'); p.add_argument('--scratch',action='store_true'); a=p.parse_args(); pathlib.Path('runs').mkdir(exist_ok=True); torch.manual_seed(a.seed); rng=np.random.default_rng(a.seed); env=Warehouse()
    if a.mode=='collect':
        rows=[]
        for i in range(a.episodes):
            o,_=env.reset(seed=a.seed+i); done=False
            while not done:
                u=env.expert(); rows.append((o['depth'],o['state'],u,i)); o,_,t,tr,_=env.step(u); done=t or tr
        np.savez_compressed('runs/demo.npz',depth=np.stack([r[0] for r in rows]),state=np.stack([r[1] for r in rows]),action=np.stack([r[2] for r in rows]),episode=np.array([r[3] for r in rows])); print(len(rows),'transitions')
    elif a.mode=='bc':
        d=np.load('runs/demo.npz'); model=SAC('MultiInputPolicy',env,seed=a.seed,buffer_size=10000); actor=model.actor; opt=actor.optimizer; ids=np.unique(d['episode']); assert len(ids)>1; train=np.flatnonzero(d['episode']!=ids[-1]); val=np.flatnonzero(d['episode']==ids[-1]); device=model.device
        def loss(ix):
            obs={k:torch.as_tensor(d[k][ix],device=device) for k in ['depth','state']}; target=torch.as_tensor(d['action'][ix],device=device); return (actor(obs,deterministic=True)-target).square().mean()
        for epoch in range(15):
            for ix in np.array_split(rng.permutation(train),max(1,len(train)//64)):
                opt.zero_grad(); l=loss(ix); l.backward(); opt.step()
            with torch.no_grad(): print(epoch,float(loss(val)))
        model.save('runs/bc')
    elif a.mode=='sac':
        model=SAC('MultiInputPolicy',env,seed=a.seed,buffer_size=10000,learning_starts=1000) if a.scratch else SAC.load(a.model,env=env,learning_starts=1000); model.learn(a.steps); model.save(a.output)
    else:
        model=None if a.model=='expert' else SAC.load(a.model); results=[]
        for i in range(a.episodes):
            o,_=env.reset(seed=a.seed+i); done=False; total=0; length=0
            while not done:
                u=env.expert() if model is None else model.predict(o,deterministic=True)[0]; old=env.p.copy(); o,r,t,tr,info=env.step(u); total+=r; length+=np.linalg.norm(env.p[:2]-old[:2]); done=t or tr
            results.append(dict(info,steps=env.t,return_=total,path_length=length))
        print(json.dumps({k:float(np.mean([r[k] for r in results])) for k in results[0]},indent=2)); pathlib.Path('runs/eval_'+pathlib.Path(a.model).name+'.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__': main()
