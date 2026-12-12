"""Procedural static warehouse; coordinates in meters, Z up."""
from dataclasses import dataclass
import isaaclab.sim as sim_utils

@dataclass(frozen=True)
class WarehouseConfig:
    length: float = 30.0
    width: float = 20.0
    rack_height: float = 3.0
    aisle_width: float = 2.5
    rack_depth: float = 1.2
    rack_length: float = 8.0


def build_warehouse(cfg=WarehouseConfig()):
    """Spawn ground, lights, walls and rack collision envelopes."""
    ground = sim_utils.GroundPlaneCfg()
    ground.func('/World/Ground', ground)
    light = sim_utils.DomeLightCfg(intensity=3000.0)
    light.func('/World/Light', light)
    def box(name, size, pos, color):
        spec = sim_utils.CuboidCfg(size=size,
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color))
        spec.func('/World/'+name, spec, translation=pos)
    L,W = cfg.length,cfg.width
    for name,size,pos in [('North',(L,.2,3),(0,W/2,1.5)),('South',(L,.2,3),(0,-W/2,1.5)),('East',(.2,W,3),(L/2,0,1.5)),('West',(.2,W,3),(-L/2,0,1.5))]:
        box(name,size,pos,(.65,.65,.65))
    footprints=[]
    y=-W/2+cfg.aisle_width+cfg.rack_depth/2
    i=0
    while y+cfg.rack_depth/2 < W/2-cfg.aisle_width:
        for x in (-5.5,5.5):
            box(f'Rack_{i}',(cfg.rack_length,cfg.rack_depth,cfg.rack_height),(x,y,cfg.rack_height/2),(.18,.32,.48))
            footprints.append((x,y,cfg.rack_length,cfg.rack_depth))
            i+=1
        y+=cfg.rack_depth+cfg.aisle_width
    return footprints
