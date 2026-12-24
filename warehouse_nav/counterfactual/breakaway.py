"""Shared measured-motion recovery for pivot/arc stalls. No hidden scene truth."""
import numpy as np
from .execution_guard import admissible,grid_path_free
from .committed_recovery import rollout_bank

PARAMETERS=dict(stall_ticks=3,turn_threshold=.30,displacement_threshold_m=.004,
                yaw_threshold_rad=.02,prime_steps=5,prime_action=[.3,0.],
                cooldown_ticks=5)

class Breakaway:
    def __init__(self):
        self.stalled=0;self.remaining=0;self.cooldown=0
        self.triggers=0;self.completed=0;self.blocked=0
    @property
    def pending(self):return self.remaining>0
    def observe(self,cmd,before,after,route_valid=True):
        """Observe *executed* commands and body displacement, no policy features."""
        if self.pending:raise RuntimeError('Observe nominal command during prime')
        if self.cooldown:
            self.cooldown-=1;self.stalled=0;return False
        a=np.asarray(cmd,float);b=np.asarray(before,float);c=np.asarray(after,float)
        dy=float(np.arctan2(np.sin(c[2]-b[2]),np.cos(c[2]-b[2])))
        stall=(route_valid and abs(a[1])>=PARAMETERS['turn_threshold'] and
               np.linalg.norm(c[:2]-b[:2])<PARAMETERS['displacement_threshold_m'] and abs(dy)<PARAMETERS['yaw_threshold_rad'])
        self.stalled=self.stalled+1 if stall else 0
        if self.stalled>=PARAMETERS['stall_ticks']:
            self.remaining=PARAMETERS['prime_steps'];self.stalled=0;self.triggers+=1;return True
        return False
    def command(self,grid,pose,velocity,route_valid):
        """Recheck the entire remaining forward stroke plus modeled braking each tick."""
        if not self.pending:raise RuntimeError('No prime pending')
        a=np.asarray(PARAMETERS['prime_action'],np.float32)
        paths=rollout_bank(pose,velocity,a[None],steps=self.remaining)
        safe=(route_valid and grid.free(grid.cell(pose[:2])) and
              all(grid_path_free(grid,paths[k,0]) for k in range(2)) and
              admissible(grid,pose,velocity,a))
        if not safe:
            self.remaining=0;self.cooldown=PARAMETERS['cooldown_ticks'];self.blocked+=1
            stop=np.zeros(2,np.float32)
            return stop,'breakaway_blocked',admissible(grid,pose,velocity,stop)
        self.remaining-=1
        if not self.remaining:
            self.completed+=1;self.cooldown=PARAMETERS['cooldown_ticks']
        return a,'breakaway_forward',True
