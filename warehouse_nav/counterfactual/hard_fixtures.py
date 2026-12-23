"""Matched mirror-interventions for development-only action-conditioning checks.

The two carton centers are equally distant from the camera; either carton can
invalidate a different candidate. Labels remain analytic, not contact outcomes.
"""
import numpy as np
from .geometry import (BOX_SIZE, candidate_library, integrate, labels, pose_state,
                       signed_clearance, box_clear_of_obstacles)

def varied_candidates(rng):
    a = candidate_library().astype(float)
    # Preserve braking coverage, vary speeds and turns smoothly over the horizon.
    t = np.linspace(-1., 1., a.shape[1])
    a[:, :, 0] += rng.uniform(-.10, .10, (len(a), 1)) + rng.uniform(-.12, .12, (len(a), 1))*t
    a[:, :, 1] += rng.uniform(-.18, .18, (len(a), 1)) + rng.uniform(-.18, .18, (len(a), 1))*t
    a[:, :, 0] = np.clip(a[:, :, 0], 0., 1.)
    a[:, :, 1] = np.clip(a[:, :, 1], -1., 1.)
    a[1] = 0.
    return a[rng.permutation(len(a))].astype(np.float32)

def make_hard_pair(seed, obstacles, max_attempts=2400):
    rng = np.random.default_rng(seed)
    obs = list(obstacles)
    for _ in range(max_attempts):
        xy = rng.uniform([-13.5,-8.6],[13.5,8.6])
        yaw = rng.uniform(-np.pi,np.pi)
        pose = np.r_[xy,yaw]
        f = np.array([np.cos(yaw),np.sin(yaw)])
        l = np.array([-f[1],f[0]])
        velocity = np.array([rng.uniform(.45,.95),rng.uniform(-.35,.35)])
        goal = xy + f*rng.uniform(.9,1.5) + l*rng.choice([-1,1])*rng.uniform(.55,1.0)
        if np.min(signed_clearance(np.stack([xy,goal]),obs)) < .15:
            continue
        actions = varied_candidates(rng)
        paths = np.array([integrate(pose,velocity,a) for a in actions])
        nominal = labels(pose,velocity,goal,actions,obs,paths)
        j = nominal['best']
        if j < 0 or nominal['progress'][j] < .25 or nominal['clearance'][j] < .10:
            continue
        for _ in range(18):
            longitudinal = rng.uniform(.83,1.20)
            lateral = rng.uniform(.34,.66)
            boxes = [(*tuple(xy+f*longitudinal+sign*l*lateral),BOX_SIZE,BOX_SIZE)
                     for sign in (-1,1)]
            if any(not box_clear_of_obstacles(b,obs) or signed_clearance(xy,[b])<.15 for b in boxes):
                continue
            labs = [labels(pose,velocity,goal,actions,obs+[b],paths) for b in boxes]
            if any(x['best']<0 or not x['certain'][j] for x in labs):
                continue
            if labs[0]['risk'][j] == labs[1]['risk'][j]:
                continue
            if not labs[0]['risk'][j]:
                labs.reverse(); boxes.reverse()
            a,b = labs
            both = a['certain'].astype(bool)&b['certain'].astype(bool)&nominal['certain'].astype(bool)&(nominal['risk']==0)
            # Opposite safe-to-hazard flips between mirrored interventions.
            if not np.any(both&(a['risk']==1)&(b['risk']==0)):
                continue
            if not np.any(both&(a['risk']==0)&(b['risk']==1)):
                continue
            rows = [nominal,*labs]
            return dict(seed=int(seed),pose=pose.tolist(),velocity=velocity.tolist(),goal=goal.tolist(),
                        state=pose_state(pose,velocity,goal).tolist(),actions=actions.tolist(),
                        boxes=[None,*[list(x) for x in boxes]],
                        clearance=np.stack([x['clearance'] for x in rows]).tolist(),
                        progress=np.stack([x['progress'] for x in rows]).tolist(),
                        risk=np.stack([x['risk'] for x in rows]).tolist(),
                        certain=np.stack([x['certain'] for x in rows]).tolist(),
                        best=[x['best'] for x in rows])
    raise RuntimeError(f"No matched bidirectional fixture for seed {seed}; no silent replacement")
