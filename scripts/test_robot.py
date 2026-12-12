"""Run with --enable_cameras; optional --keyboard in GUI."""
import argparse
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(); p.add_argument('--keyboard',action='store_true'); p.add_argument('--rack-usd'); AppLauncher.add_app_launcher_args(p); args=p.parse_args(); args.enable_cameras=True
app=AppLauncher(args).app
try:
    import numpy as np
    from warehouse_nav.simulation.isaac.navigation_env import WarehouseNavEnv
    env=WarehouseNavEnv(args.device,not args.headless,args.rack_usd)
    obs,_=env.reset(); assert env.observation_space.contains(obs)
    for action in ([.4,0],[0,.5],[-.4,0],[0,0]):
        env.reset(); start=env.pose()
        for _ in range(15): obs,r,term,trunc,info=env.step(action)
        delta=env.pose()-start; print('command',action,'pose delta',delta,'force',info['contact_force'])
        if action[0]: assert delta[0]*action[0]>.03, 'Forward/reverse sign or traction failure'
        if action[1]: assert np.sin(delta[2])*action[1]>.03, 'Yaw sign failure'
    assert info['lidar'].shape==(360,) and np.isfinite(info['lidar']).all()
    print('[PASS] Basic movement, RGB-D observation and static scan shape')
    if args.keyboard:
        if args.headless: raise ValueError('Keyboard requires GUI')
        from isaaclab.devices import Se2Keyboard, Se2KeyboardCfg
        keyboard=Se2Keyboard(Se2KeyboardCfg(v_x_sensitivity=1.,v_y_sensitivity=0.,omega_z_sensitivity=1.))
        env.reset(); print(keyboard)
        while app.is_running():
            cmd=keyboard.advance(); cmd=cmd.cpu().numpy() if hasattr(cmd,'cpu') else np.asarray(cmd)
            _,_,done,timeout,_=env.step([cmd[0]/1.2,cmd[2]/1.5])
            if done or timeout: env.reset()
    elif not args.headless:
        while app.is_running(): env._tick(0,0)
finally: app.close()
