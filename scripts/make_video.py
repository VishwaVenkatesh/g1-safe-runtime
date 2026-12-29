"""Side-by-side video of the same faults without and with the guard.

    ./build/g1_experiments g1_walk.mjb policies/wave.bin record > /tmp/poses.csv
    MUJOCO_GL=egl python3 scripts/make_video.py g1_walk.mjb /tmp/poses.csv docs/guard.gif
"""
import sys
import mujoco, numpy as np
from PIL import Image, ImageDraw

model = mujoco.MjModel.from_binary_path(sys.argv[1])
data = mujoco.MjData(model)
rows = np.loadtxt(sys.argv[2], delimiter=",")
W, H = 320, 320
model.vis.global_.offwidth, model.vis.global_.offheight = W, H
model.vis.quality.shadowsize = 1024
r = mujoco.Renderer(model, H, W)
cam = mujoco.MjvCamera()
cam.distance, cam.azimuth, cam.elevation = 3.0, 130, -12
sides = []
for flag in (0, 1):
    out = []
    for q in rows[rows[:, 0] == flag][::2, 1:]:
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        cam.lookat[:] = [q[0], q[1], 0.6]
        r.update_scene(data, cam)
        out.append(r.render().copy())
    sides.append(out)
frames = []
for a, b in zip(*sides):
    im = Image.fromarray(np.hstack([a, b]))
    ImageDraw.Draw(im).text((10, 8), "no guard", fill=(200, 0, 0))
    ImageDraw.Draw(im).text((W + 10, 8), "with guard", fill=(0, 110, 0))
    frames.append(im.quantize(64))
frames[0].save(sys.argv[3], save_all=True, append_images=frames[1:], duration=100, loop=0, optimize=True)
print(len(frames), "frames")
