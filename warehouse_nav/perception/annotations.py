"""Strict semantic-ID decoding and reproducible perception collection fixtures."""
import json
import numpy as np

COLORS={"red":(.9,.18,.08),"blue":(.06,.23,.8),"green":(.08,.65,.18),
        "yellow":(.9,.75,.04),"purple":(.55,.09,.65),"gray":(.43,.47,.51),
        "white":(.85,.85,.8),"teal":(.03,.65,.65)}

def semantic_mask(ids,info,label="traffic_actor"):
    ids=np.asarray(ids)
    if ids.ndim==3 and ids.shape[-1]==1:ids=ids[...,0]
    if ids.ndim!=2 or not np.issubdtype(ids.dtype,np.integer):
        raise ValueError("Expected non-colorized integer semantic segmentation (H,W)")
    if isinstance(info,str):info=json.loads(info)
    if not isinstance(info,dict) or "idToLabels" not in info:
        raise ValueError(f"Missing semantic idToLabels mapping: {str(info)[:200]}")
    mapping=info["idToLabels"]
    if isinstance(mapping,str):mapping=json.loads(mapping)
    def match(x):
        if isinstance(x,dict):
            v=x.get("class")
            if isinstance(v,str):return label in [i.strip() for i in v.split(",")]
            if isinstance(v,(list,tuple)):return label in v
        if isinstance(x,str):return x.strip() in (label,"class:"+label)
        return False
    targets=[int(k) for k,v in mapping.items() if match(v)]
    return np.isin(ids,targets).astype(np.uint8),targets

def target_view(seed,scene):
    """Sample a safe robot reset and actor position; independent still-image fixture."""
    from warehouse_nav.simulation.dynamic_traffic import make_scenario,Track,TRAFFIC_TYPES
    from warehouse_nav.planning.astar import Grid
    from warehouse_nav.data.scenario_sampler import clear_line
    rng=np.random.default_rng(seed)
    grid=Grid(scene.actual(),inflation=.5)
    sight=Grid(scene.actual(),inflation=.06)
    for _ in range(200):
        s=make_scenario(int(rng.integers(1,2**30)),str(rng.choice(TRAFFIC_TYPES)))
        delta=np.subtract(s.track.end,s.track.start)
        actor=np.asarray(s.track.start)+rng.uniform(.05,.8)*delta
        angle=rng.uniform(-np.pi,np.pi);dist=rng.uniform(1.65,7.)
        start=actor-dist*np.array([np.cos(angle),np.sin(angle)])
        if not grid.free(grid.cell(start)) or not clear_line(sight,start,actor):continue
        # Exact ground position clearance as required by reset, not just grid center.
        if any(abs(start[0]-cx)<=l/2+.55 and abs(start[1]-cy)<=w/2+.55 for cx,cy,l,w in scene.actual()):continue
        # Mostly target-visible, plus off-axis negatives. Occlusion labels still
        # come from the renderer, not the intended orientation.
        offset=rng.uniform(-.5,.5) if seed%4 else rng.choice([-1,1])*rng.uniform(1.3,3.1)
        return start,float(angle+offset),Track(tuple(actor),s.track.end,s.track.speed,0.)
    raise RuntimeError("Could not sample target view")
