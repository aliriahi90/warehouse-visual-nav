"""Local URDF asset; no remote robot dependency."""
from pathlib import Path
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg

def spawn_robot():
    cfg=ArticulationCfg(prim_path='/World/Robot',spawn=sim_utils.UrdfFileCfg(
        asset_path=str(Path(__file__).parent/'assets'/'amr.urdf'),fix_base=False,
        merge_fixed_joints=False, joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            target_type='velocity',gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.,damping=10.)),
        activate_contact_sensors=True),
        init_state=ArticulationCfg.InitialStateCfg(pos=(-12.,0.,.10)),
        actuators={'wheels':ImplicitActuatorCfg(joint_names_expr=['.*_wheel_joint'],stiffness=0.,damping=10.,effort_limit_sim=30.,velocity_limit_sim=18.)})
    return Articulation(cfg)
