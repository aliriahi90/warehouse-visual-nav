"""Read the existing YAML. Fail explicitly on unsupported switches."""
import hashlib,json
from pathlib import Path
import yaml

def read_config(path):
    cfg=yaml.safe_load(Path(path).read_text())
    if cfg["control_hz"]!=10:raise ValueError("Current environment requires control_hz=10")
    for name in ("episodes","max_steps"):
        if not isinstance(cfg[name],int) or cfg[name]<1:raise ValueError(name+" must be a positive integer")
    if cfg["initialization"]["obstacle_clearance"]<.5:raise ValueError("obstacle_clearance must be >=0.5 m")
    for key in ("preserve_failed_episodes","record_expert_actions","record_executed_actions","record_recovery_events"):
        if not cfg["dataset"][key]:raise ValueError(f"{key}=false is not supported in V3; required for auditing")
    p=cfg["perturbations"]
    if not 0<=p["probability_per_episode"]<=1 or p["duration_steps"]<1 or min(p["linear_action_noise_std"],p["angular_action_noise_std"])<0:raise ValueError("Invalid perturbation configuration")
    s=cfg["sampling"]
    if not 0<=s["prioritized_fraction"]<=1 or s["exponent"]<0 or s["action_horizon"]<1:raise ValueError("Invalid sampling configuration")
    return cfg

def fingerprint(cfg,rack_usd):
    # Include all collection settings except output destination, which is not a data parameter.
    col={k:v for k,v in cfg.items() if k!="sampling"}
    col["dataset"]={k:v for k,v in cfg["dataset"].items() if k!="output"}
    payload=json.dumps({"version":"diverse-v3.1","config":col,"rack_usd":rack_usd},sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest(),payload
