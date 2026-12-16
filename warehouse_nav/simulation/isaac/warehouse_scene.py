"""Procedural static warehouse; coordinates in meters, Z up."""
from dataclasses import dataclass
import isaaclab.sim as sim_utils
from warehouse_nav.simulation.scene_spec import SceneSpec,LIGHTING

@dataclass(frozen=True)
class WarehouseConfig:
    length: float = 30.0
    width: float = 20.0
    rack_height: float = 3.0
    aisle_width: float = 2.5
    rack_depth: float = 1.2
    rack_length: float = 8.0


def build_warehouse(cfg=WarehouseConfig(), rack_usd=None, scene_spec=None):
    """Spawn ground, lights, walls and rack collision envelopes."""
    ground = sim_utils.GroundPlaneCfg()
    ground.func('/World/Ground', ground)
    light = sim_utils.DomeLightCfg(intensity=LIGHTING[scene_spec.lighting] if scene_spec else 3000.0)
    light.func('/World/Light', light)
    def box(name, size, pos, color, visible=True, collision=True):
        spec = sim_utils.CuboidCfg(size=size,
            visible=visible, collision_props=sim_utils.CollisionPropertiesCfg() if collision else None,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color))
        spec.func('/World/'+name, spec, translation=pos)
    L,W = cfg.length,cfg.width
    for name,size,pos in [('North',(L,.2,3),(0,W/2,1.5)),('South',(L,.2,3),(0,-W/2,1.5)),('East',(.2,W,3),(L/2,0,1.5)),('West',(.2,W,3),(-L/2,0,1.5))]:
        box(name,size,pos,(.65,.65,.65))
    footprints=[]
    if scene_spec is None:
        y=-W/2+cfg.aisle_width+cfg.rack_depth/2
        while y+cfg.rack_depth/2 < W/2-cfg.aisle_width:
            for x in (-5.5,5.5):footprints.append((x,y,cfg.rack_length,cfg.rack_depth))
            y+=cfg.rack_depth+cfg.aisle_width
    else:
        if cfg!=WarehouseConfig():raise ValueError("Named scenes require default warehouse dimensions")
        footprints=scene_spec.racks()
    for i,(x,y,length,depth) in enumerate(footprints):
        box(f'Rack_{i}',(length,depth,cfg.rack_height),(x,y,cfg.rack_height/2),(.18,.32,.48),visible=False)
        if rack_usd:
            asset=sim_utils.UsdFileCfg(usd_path=rack_usd)
            asset.func(f'/World/RackVisual_{i}',asset,translation=(x,y,0))
        else:
            for j in range(5):
                for k,dy in enumerate((-.55,.55)):
                    box(f'Post_{i}_{j}_{k}',(.08,.08,3),(x-3.95+j*1.975,y+dy,1.5),(.12,.24,.42),collision=False)
            for level,z in enumerate((.25,1.15,2.05,2.95)):
                box(f'Deck_{i}_{level}',(8,1.2,.10),(x,y,z),(.85,.35,.08),collision=False)
                if level<3:
                    for j in range(8):
                        if (i+j+level)%5!=0:
                            h=.35+.12*((i+j+level)%3)
                            box(f'Carton_{i}_{level}_{j}',(.78,.85,h),(x-3.5+j,y,z+.05+h/2),(.55,.36,.18),collision=False)
    for i,(x,y,l,w) in enumerate(scene_spec.extras() if scene_spec else []):
        box(f'Clutter_{i}',(l,w,.78),(x,y,.39),(.62,.42,.22))
    return footprints
