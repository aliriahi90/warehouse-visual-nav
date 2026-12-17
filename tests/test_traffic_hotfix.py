"""Check preflight and device routing without launching Isaac Sim."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from scripts.run_traffic_benchmark import main

class TrafficDeviceTests(unittest.TestCase):
    def _run(self,physics="cuda:0",preflight_pass=True,complete=True):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            checkpoint=root/"model.pt";checkpoint.touch()
            calibration=root/"calibration.json";calibration.touch()
            argv=["run_traffic_benchmark","--episodes","1","--modes","raw","expert",
                  "--checkpoint",str(checkpoint),"--calibration",str(calibration),
                  "--output-dir",str(root/"runs"),"--policy-device","cuda:0","--physics-device",physics]
            commands=[]
            def fake_run(cmd,check):
                commands.append(cmd)
                path=Path(cmd[cmd.index("--output")+1])
                if "scripts.test_traffic" in cmd:
                    path.write_text(json.dumps(dict(passed=preflight_pass,actor_model="dynamic-bounded-velocity-v2",physics_device=physics)))
                elif "scripts.evaluate_traffic" in cmd:
                    path.write_text(json.dumps(dict(requested_episodes=1,
                        episodes=[{"outcome":"success"}] if complete else [],
                        mode=cmd[cmd.index("--mode")+1],
                        manifest=dict(version="dynamic-traffic-v2-velocity",physics_device=physics))))
            with patch("sys.argv",argv),patch("scripts.run_traffic_benchmark.subprocess.run",side_effect=fake_run):
                if preflight_pass and complete:main()
                else:
                    with self.assertRaises(RuntimeError):main()
            return commands

    def test_gpu_preflight_and_policy(self):
        commands=self._run()
        self.assertEqual(len(commands),4)
        self.assertIn("scripts.test_traffic",commands[0])
        for cmd in commands[:3]:self.assertEqual(cmd[cmd.index("--device")+1],"cuda:0")
        self.assertEqual(commands[1][commands[1].index("--policy-device")+1],"cuda:0")
        self.assertNotIn("--policy-device",commands[2])
        self.assertIn("scripts.compare_traffic",commands[3])

    def test_explicit_cpu(self):
        commands=self._run(physics="cpu")
        for cmd in commands[:3]:self.assertEqual(cmd[cmd.index("--device")+1],"cpu")

    def test_failed_preflight_blocks_rollouts(self):
        self.assertEqual(len(self._run(preflight_pass=False)),1)

    def test_partial_report_blocks_remaining_modes(self):
        self.assertEqual(len(self._run(complete=False)),2)

if __name__=="__main__":unittest.main()
