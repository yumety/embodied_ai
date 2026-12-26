"""MuJoCo tabletop with robosuite's Panda, table surface at world z=0 (metres)."""
from importlib.metadata import distribution
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

COLORS = {"red": ".9 .065 .055 1", "green": ".025 .64 .31 1", "blue": ".04 .30 .94 1"}
DEFAULT_XY = np.array([[.525, -.125], [.35, -.19], [.565, .012]])
HALF = .022
HOME = [0, -.35, 0, -2.20, 0, 1.85, np.pi / 4]


def build_model():
    xml = ET.parse(Path(__file__).resolve().parents[1] / "assets/table.xml").getroot()
    world = xml.find("worldbody")
    assets = distribution("robosuite").locate_file("robosuite/models/assets")

    def add_component(filename, parent):
        path = assets / filename
        part = ET.parse(path)
        for mesh in part.findall("asset/mesh"):
            mesh.set("file", str(path.parent / mesh.get("file")))
        xml.find("asset").extend(part.find("asset"))
        xml.find("actuator").extend(part.find("actuator"))
        parent.extend(part.find("worldbody"))

    add_component("robots/panda/robot.xml", world)
    hand = world.find(".//body[@name='right_hand']")
    hand.set("quat", "0.92387953 0 0 -0.38268343")
    add_component("grippers/panda_gripper.xml", hand)
    # The hand frame points down along local +Z. Aim across the fingertips.
    hand.find("camera").attrib.update(name="wrist", pos=".060 0 .050", fovy="87",
                                      xyaxes="0 1 0 .718 0 .696")
    del hand.find("camera").attrib["quat"]
    for site in world.iter("site"):
        site.set("rgba", "0 0 0 0")
    # Keep the original collision geometry active but render only the visual meshes.
    for geom in world.iter("geom"):
        if geom.get("group") == "0":
            geom.set("rgba", "0 0 0 0")
    for name, rgba in COLORS.items():
        body = ET.SubElement(world, "body", name=name)
        ET.SubElement(body, "freejoint", name=f"{name}_free")
        ET.SubElement(body, "geom", name=name, type="box", size=f"{HALF} {HALF} {HALF}",
                      mass=".065", rgba=rgba, friction="1.1 .005 .0001", condim="4",
                      solref=".006 1")
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


def layout(seed):
    if seed is None:
        return DEFAULT_XY.copy()
    rng = np.random.default_rng(seed)
    chosen = []
    for _ in range(500):
        p = rng.uniform([.34, -.246], [.57, .052])
        if all(np.linalg.norm(p - q) > .12 for q in chosen):
            chosen.append(p)
            if len(chosen) == len(COLORS):
                return np.array(chosen)
    raise RuntimeError(f"No collision-free layout for seed {seed}")


class Tabletop:
    def __init__(self):
        self.model = build_model()
        self.data = mj.MjData(self.model)
        self.reset()

    def reset(self, seed=None):
        m, d = self.model, self.data
        mj.mj_resetData(m, d)
        d.qpos[:7] = HOME
        d.qpos[7:9] = d.ctrl[7:9] = [.04, -.04]
        for name, xy in zip(COLORS, layout(seed)):
            d.joint(f"{name}_free").qpos[:3] = [*xy, HALF + .0001]
        mj.mj_forward(m, d)

    @property
    def tcp(self):
        return self.data.site("grip_site").xpos.copy()

    def contacts(self, target):
        """Other geoms actually in contact with the specified cube."""
        idx = self.model.geom(target).id
        others = set()
        for c in self.data.contact:
            a, b = c.geom
            if (a == idx or b == idx) and c.efc_address >= 0:
                others.add(self.model.geom(b if a == idx else a).name)
        return others

    def fingers(self, target):
        touching = self.contacts(target)
        return [any(name.startswith(f"finger{i}_") for name in touching) for i in (1, 2)]

    def released_on_floor(self, target):
        # Evaluation only. No object position is required, even for scoring.
        return bool("tray_floor" in self.contacts(target)
                    and not any(self.fingers(target))
                    and np.linalg.norm(self.data.joint(f"{target}_free").qvel) < .01)
