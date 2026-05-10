#!/usr/bin/env python3
"""Inspect G1 env initial frame (frame 0) and print per-body/site heights.

Usage:
  python3 tools/inspect_g1_env.py
  python3 tools/inspect_g1_env.py --filter foot
  python3 tools/inspect_g1_env.py --xml models/scene.xml
"""
import argparse
import numpy as np
import mujoco

from environments.g1stand_env_v99 import UnitreeG1StandingEnvV17


def decode_name(raw):
    if isinstance(raw, (bytes, bytearray)):
        try:
            return raw.decode("utf-8")
        except Exception:
            return str(raw)
    return str(raw)


def get_body_heights(env):
    out = []
    for i in range(env.model.nbody):
        raw = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_BODY, i)
        name = decode_name(raw)
        z = float(env.data.xpos[i][2])
        out.append((i, name, z))
    return out


def get_site_heights(env):
    out = []
    for i in range(env.model.nsite):
        raw = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_SITE, i)
        name = decode_name(raw)
        z = float(env.data.site_xpos[i][2])
        out.append((i, name, z))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--xml", help="Path to XML file (optional)", default=None)
    parser.add_argument("--filter", help="Show only bodies/sites containing this substring", default=None)
    args = parser.parse_args()

    env_kwargs = {}
    if args.xml:
        env_kwargs["xml_file"] = args.xml

    env = UnitreeG1StandingEnvV17(render_mode=None, **env_kwargs)

    # Reset the environment -> this is "frame 0". Do not call step().
    obs, info = env.reset()

    print("Reset complete. Observation shape:", obs.shape)
    print("Observation (first 40 vals):", np.array2string(obs[:40], precision=6, separator=", "))
    print("Info:", info)

    print("\nBodies (id, name, z):")
    for idx, name, z in get_body_heights(env):
        if args.filter and args.filter not in name:
            continue
        print(f"{idx:3d}  {name:30s}  {z: .6f}")

    print("\nSites (id, name, z):")
    for idx, name, z in get_site_heights(env):
        if args.filter and args.filter not in name:
            continue
        print(f"{idx:3d}  {name:30s}  {z: .6f}")

    # Friendly lookup for pelvis if present
    try:
        pid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        if pid != -1:
            print("\nPelvis height:", float(env.data.xpos[pid][2]))
    except Exception:
        pass

    env.close()


if __name__ == "__main__":
    main()
