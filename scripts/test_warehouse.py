"""Run from repository root: python -m scripts.test_warehouse --headless"""
import argparse
from isaaclab.app import AppLauncher
parser=argparse.ArgumentParser()
parser.add_argument('--steps',type=int,default=120)
AppLauncher.add_app_launcher_args(parser)
args=parser.parse_args()
app=AppLauncher(args).app
try:
    import isaaclab.sim as sim_utils
    from warehouse_nav.simulation.isaac.warehouse_scene import build_warehouse
    sim=sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1/60,device=args.device))
    racks=build_warehouse()
    sim.set_camera_view(eye=(24,24,25),target=(0,0,0))
    sim.reset()
    for _ in range(args.steps):
        if not app.is_running(): break
        sim.step(render=not args.headless)
    print(f'[PASS] Warehouse scene stepped; {len(racks)} rack envelopes')
    if not args.headless:
        while app.is_running(): sim.step(render=True)
finally:
    app.close()
