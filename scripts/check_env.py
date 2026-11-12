"""M1 environment check: library versions, MPS availability, one offscreen MuJoCo frame to PNG.

    python scripts/check_env.py [out.png]
"""
import sys

import cv2
import gymnasium
import mujoco
import numpy as np
import torch
import ultralytics

XML = """<mujoco><worldbody><light pos="0 0 3"/>
<geom type="plane" size="1 1 .1" rgba=".7 .7 .7 1"/>
<body pos="0 0 .05"><freejoint/><geom type="box" size=".05 .05 .05" rgba="1 .2 .2 1"/></body>
<camera name="cam" pos="0 -.8 .6" xyaxes="1 0 0 0 .6 .8"/></worldbody></mujoco>"""


def main(out: str = "mujoco_frame.png") -> None:
    print(f"torch {torch.__version__}, mps available: {torch.backends.mps.is_available()}")
    print(f"mujoco {mujoco.__version__}, gymnasium {gymnasium.__version__}, ultralytics {ultralytics.__version__}")
    m = mujoco.MjModel.from_xml_string(XML)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, 480, 640)
    r.update_scene(d, camera="cam")
    rgb = r.render()
    assert rgb.shape == (480, 640, 3) and rgb.std() > 1.0, "render looks empty"
    assert cv2.imwrite(out, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)), f"could not write {out}"
    print(f"rendered {rgb.shape} frame -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
