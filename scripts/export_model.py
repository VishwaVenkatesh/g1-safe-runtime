"""Builds the exact G1 scene the policies were trained in and saves it as one .mjb file.

    pip download --no-deps playground==0.2.0 && unzip -q playground-0.2.0-*.whl -d playground
    python3 scripts/export_model.py playground/mujoco_playground mujoco_menagerie g1_walk.mjb
"""
import sys
from pathlib import Path
import mujoco

playground, menagerie, out = map(Path, sys.argv[1:4])
xmls = playground / "_src/locomotion/g1/xmls"
g1 = menagerie / "unitree_g1"
assets = {}
for folder in (xmls, xmls / "assets", g1, g1 / "assets"):
    for f in folder.iterdir():
        if f.is_file() and f.name not in assets:
            assets[f.name] = f.read_bytes()
model = mujoco.MjModel.from_xml_string((xmls / "scene_mjx_feetonly_flat_terrain.xml").read_text(), assets=assets)
model.opt.timestep = 0.002
mujoco.mj_saveModel(model, str(out))
print(f"saved {out}: nq={model.nq} nv={model.nv} nu={model.nu}")
