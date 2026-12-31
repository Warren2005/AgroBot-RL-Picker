"""M6 plumbing: the Without_YOLO detector gives the whole image as the state and action space."""
import numpy as np

from envs.mujoco_grasp import MujocoGraspEnv, action_to_pixel
from perception.full_image import FullImageDetector
from perception.oracle import OracleDetector
from train.config import Config
from train.train import make_detector


def test_full_image_box_covers_the_image_whatever_the_target():
    det = FullImageDetector()
    for cls in ["block", "banana", None]:
        d = det.detect(None, cls)
        assert (d.u_c - d.x / 2, d.v_c - d.y / 2, d.u_c + d.x / 2, d.v_c + d.y / 2) == (0, 0, 640, 480)
    corners = [action_to_pixel(np.array(a), det.detect(None, "block")) for a in [(-1, -1), (1, 1)]]
    assert np.allclose(corners, [(0.01, 0.01), (640.01, 480.01)])  # Eqs. 8-10: the whole image


def test_without_yolo_state_is_the_whole_image_and_the_target_can_still_be_grasped():
    env = MujocoGraspEnv(stage="A", detector=FullImageDetector())
    obs, _ = env.reset(seed=0)
    assert obs.shape == (64, 64, 1) and obs.dtype == np.uint8
    assert env._crop.w == 640 and env._crop.h == 480
    box = OracleDetector().detect(None, "block", target_mask=env._bodies == env._body["block"])
    a = np.array([(box.u_c - 320 - 0.01) / 320, (box.v_c - 240 - 0.01) / 240], dtype=np.float32)
    _, reward, terminated, _, info = env.step(a)  # the block's box centre, reached through the whole-image map
    assert info["success"] and terminated and reward == 1.5


def test_make_detector_selects_full_image():
    assert isinstance(make_detector(Config(detector="full_image")), FullImageDetector)
