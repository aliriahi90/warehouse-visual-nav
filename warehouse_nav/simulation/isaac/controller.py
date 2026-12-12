"""SI units, +X forward, +Z yaw, wheel axes +Y."""
import numpy as np

def wheel_targets(v, w, radius=.10, track=.44):
    v, w = np.clip(v,-1.2,1.2), np.clip(w,-1.5,1.5)
    return np.array([(v-w*track/2)/radius,(v+w*track/2)/radius],dtype=np.float32)
