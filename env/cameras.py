"""RGB observations and pinhole calibration. No depth or object-ID buffers."""
import mujoco as mj
import numpy as np

from control.vision import Frame


class Cameras:
    def __init__(self, env):
        self.env = env
        self.renderer = mj.Renderer(env.model, height=720, width=960)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.renderer.close()

    def rgb(self, name):
        self.renderer.update_scene(self.env.data, camera=name)
        return self.renderer.render()

    def capture(self, name):
        # MuJoCo looks along -Z with +Y up. Convert to OpenCV optical axes.
        cam = self.env.data.cam(name)
        rotation = cam.xmat.reshape(3, 3) @ np.diag([1., -1., -1.])
        return Frame(self.rgb(name), cam.xpos.copy(), rotation,
                     float(self.env.model.cam(name).fovy[0]))
