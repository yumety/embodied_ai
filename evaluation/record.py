"""Offscreen two-camera recording. The overlay is never fed to the controller."""

from functools import lru_cache

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont


STAGES = {
    "ready": "Ready",
    "approach": "Approach",
    "descend": "Descend",
    "grasp": "Grasp",
    "lift": "Lift",
    "transfer": "Transfer",
    "lower": "Lower",
    "release": "Release",
    "retreat": "Retract",
    "finish": "Check",
}
RECOVERY = {
    "reopen": "Reopen",
    "backoff": "Raise hand",
    "home": "Reposition",
    "return_clear": "Clear tray",
    "return_above": "Move back",
    "return_lower": "Set down",
    "return_release": "Let go",
    "return_raise": "Check return",
}
FPS = 25
WHITE, GRAY, MINT = "#f3f7ff", "#a5b5cc", "#58e1c4"


@lru_cache
def font(size, bold=False):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


class Recorder:
    def __init__(self, cameras, target, output):
        self.cameras = cameras
        self.saved = set()
        self.action_count = 0
        self.loop = None
        self.target = target
        self.output = output
        self.stride = round(1 / (cameras.env.model.opt.timestep * FPS))

    def __enter__(self):
        (self.output / "frames").mkdir()
        self.video = imageio_ffmpeg.write_frames(
            str(self.output / "pick_place.mp4"),
            (1280, 720),
            fps=FPS,
            codec="libx264",
            quality=8,
            output_params=["-threads", "2", "-movflags", "+faststart"],
        )
        self.video.send(None)
        return self

    def __exit__(self, *args):
        self.video.close()

    def image(self, camera):
        return Image.fromarray(self.cameras.rgb(camera))

    def snapshot(self, stage):
        idx = self.action_count
        self.action_count += 1
        for camera in ("global", "wrist"):
            path = self.output / "frames" / f"{idx:02d}_{stage}_{camera}.png"
            self.image(camera).save(path)

    def save_detections(self, plan):
        # Insert a short still of the *actual* inference frame before each move.
        for phase, view in plan.views.items():
            if phase in self.saved:
                continue
            self.saved.add(phase)
            rgb = Image.fromarray(plan.frames[phase])
            rgb.save(self.output / f"{phase}_raw.png")
            annotated = annotate(rgb, view, self.target, phase)
            annotated.save(self.output / f"{phase}.png")
            panel = Image.new("RGB", (1280, 720), "#0c1423")
            panel.paste(annotated)
            other = "wrist" if view["camera"] == "global" else "global"
            panel.paste(self.image(other).resize((320, 240), Image.Resampling.LANCZOS), (960, 56))
            d = ImageDraw.Draw(panel)
            d.text((982, 19), other.upper() + " CAMERA", WHITE, font(15, True))
            d.text((984, 326), "OPENCV   /   RGB", MINT, font(16, True))
            titles = {
                "overview": "Locate",
                "alignment": "Fine alignment",
                "placement": "Verify",
                "restored": "Return check",
            }
            d.text((982, 357), titles[phase.split("_")[0]], WHITE, font(29, True))
            d.text((984, 421), "Silhouette overlap  (IoU)", GRAY, font(16))
            for i, (name, obj) in enumerate(view["objects"].items()):
                y = 472 + i * 50
                d.text((984, y), name.capitalize(), PALETTE[name], font(17, True), anchor="lm")
                d.text((1257, y), f'{obj["iou"]:.1%}', WHITE, font(16), anchor="rm")
            data = panel.tobytes()
            for _ in range(2 * FPS if phase == "overview" else FPS):
                self.video.send(data)

    def _pause(self, image, seconds):
        data = image.tobytes()
        for _ in range(round(FPS * seconds)):
            self.video.send(data)

    def show_plan(self, loop):
        self.loop = loop
        panel = Image.new("RGB", (1280, 720), "#0c1423")
        panel.paste(self.image("global"))
        draw = ImageDraw.Draw(panel)
        draw.text((30, 28), "PANDA   /   VISUAL CONTROL", WHITE, font(18, True))
        draw.text((30, 58), loop.trace.model.info["model"], MINT, font(16))
        draw.text((984, 46), "VLM   /   TASK PLAN", MINT, font(16, True))
        draw.text((984, 98), self.target.capitalize() + " cube", WHITE, font(30, True))
        draw.text((984, 148), "to the orange tray", GRAY, font(19))
        for i, skill in enumerate(loop.skills):
            y = 230 + i * 74
            draw.text((984, y), f"{i+1:02}", MINT, font(17))
            draw.text((1030, y - 4), skill.capitalize(), WHITE, font(22, True))
        if loop.offset:
            draw.text((984, 620), "TEST   /   First attempt", "#ffbc55", font(16, True))
            draw.text((984, 654), f"X offset   +{loop.offset*1000:.0f} mm", WHITE, font(19))
        elif loop.wrong_once:
            draw.text((984, 620), "TEST   /   First attempt", "#ffbc55", font(16, True))
            draw.text((984, 654), "Distractor selected", WHITE, font(19))
        self._pause(panel, 2)

    def show_check(self, loop, stage):
        event = loop.trace.events[-1]
        result = loop.verdict
        color = "#ffbc55" if result in ("RETRY", "STOP", "WRONG") else MINT
        panel = Image.new("RGB", (1280, 720), "#0c1423")
        for i, name in enumerate(event["images"]):
            with Image.open(loop.trace.directory / name) as image:
                if i == 0:
                    panel.paste(image)
                elif i == 1:
                    panel.paste(image.resize((320, 240), Image.Resampling.LANCZOS), (960, 56))
                elif event["stage"] == "hover_review":
                    panel.paste(image.resize((132, 132), Image.Resampling.LANCZOS), (1054, 524))
                else:
                    panel.paste(image.resize((276, 125), Image.Resampling.LANCZOS), (982, 530))
        draw = ImageDraw.Draw(panel)
        draw.text((30, 28), f"VLM CHECK   /   STEP {loop.count:02}", WHITE, font(18, True))
        draw.text((30, 58), f"Attempt {loop.retries+1}    ·    {stage.capitalize()}", GRAY, font(17))
        draw.text((982, 19), "WRIST CAMERA", WHITE, font(15, True))
        draw.text((982, 329), "CONTROL DECISION", GRAY, font(16, True))
        draw.text((982, 366), result, color, font(34, True))
        if loop.held_color:
            draw.text(
                (982, 419),
                f"Held: {loop.held_color.upper()}    Goal: {self.target.upper()}",
                PALETTE[loop.held_color],
                font(16, True),
            )
        if event["stage"] == "hover_review":
            draw.rectangle((1109, 94, 1131, 116), outline=color, width=2)
            draw.text((982, 480), "Hover review", GRAY, font(17))
        elif len(event["images"]) == 3:
            draw.rectangle((1078, 163, 1162, 202), outline=color, width=2)
            draw.text((982, 480), "Finger gap", GRAY, font(17))
        if result == "WRONG":
            draw.rounded_rectangle((24, 631, 782, 696), 10, fill="#101c2d")
            draw.text(
                (43, 650),
                f"Wrong cube. Return {loop.held_color} to its original position.",
                color,
                font(21, True),
            )
        if result == "RETRY":
            draw.rounded_rectangle((24, 631, 595, 696), 10, fill="#101c2d")
            note = (
                "Miss detected. Reopen and realign."
                if loop.retries < loop.retry_limit
                else "Retry limit reached."
            )
            draw.text((43, 650), note, color, font(21, True))
        self._pause(panel, 2 if result in ("RETRY", "DONE", "WRONG", "RETURNED") else 0.64)

    def frame(self, env, stage, n):
        if n % self.stride:
            return
        canvas = Image.new("RGB", (1280, 720), "#0c1423")
        canvas.paste(self.image("global"))
        wrist = self.image("wrist").resize((320, 240), Image.Resampling.LANCZOS)
        canvas.paste(wrist, (960, 56))
        draw = ImageDraw.Draw(canvas)

        def label(x, y, text, size=17, color=WHITE, bold=False, anchor="lm"):
            draw.text((x, y), text, fill=color, anchor=anchor, font=font(size, bold))

        label(30, 36, "PANDA   /   PICK & PLACE", 17, WHITE, True)
        label(30, 65, "OpenCV RGB    ·    Global view", 16, GRAY)
        label(982, 29, "WRIST CAMERA", 15, WHITE, True)
        label(1256, 29, f"{env.data.time:05.2f} s", 16, MINT, anchor="rm")
        i = self.action_count
        phase = (
            f"STEP {i+1:02}    /    ATTEMPT {self.loop.retries+1}"
            if self.loop
            else f"PHASE   {i+1:02d} / {len(STAGES)}"
        )
        label(984, 333, phase, 15, MINT, True)
        title = STAGES.get(stage) or RECOVERY[stage]
        label(982, 377, title, 33, WHITE, True)
        if self.loop:
            i = list(STAGES).index(stage) if stage in STAGES else 0
        for j in range(len(STAGES)):
            x = 984 + 28 * j
            draw.rectangle((x, 417, x + 22, 421), MINT if j <= i else "#314258")
        contacts = max(sum(env.fingers(c)) for c in ("red", "green", "blue"))
        height = env.tcp[2]
        gap = env.data.qpos[7] - env.data.qpos[8]
        values = [
            ("Target", self.target.capitalize() + " cube"),
            ("Finger contact", f"{contacts} / 2"),
            ("Gripper gap", f"{gap * 1000:.0f} mm"),
            ("Gripper height", f"{height * 1000:.0f} mm"),
        ]
        for j, (key, value) in enumerate(values):
            y = 469 + 51 * j
            label(984, y, key, 16, GRAY)
            label(1257, y, value, 17, MINT if j == 1 and contacts == 2 else WHITE, True, anchor="rm")
            draw.line((984, y + 25, 1256, y + 25), "#26354b")
        label(984, 682, "Height relative to tabletop", 14, GRAY)
        self.video.send(canvas.tobytes())


PALETTE = {"red": "#ff7272", "green": "#52edab", "blue": "#77adff", "tray": "#ffbc55"}


def annotate(rgb, view, target, phase):
    image = rgb.copy()
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((20, 20, 323, 89), 10, fill="#101c2d")
    title = view["camera"].upper() + "   /   " + phase.upper()
    draw.text((36, 32), title, MINT, font(16, True))
    draw.text((36, 57), "OpenCV    ·    XY in millimetres", WHITE, font(15))
    for i, (name, obj) in enumerate(view["objects"].items()):
        color = PALETTE[name]
        left, top, width, height = obj["bbox_px"]
        x, y = obj["center_px"]
        box = (left - 4, top - 4, left + width + 3, top + height + 3)
        draw.rectangle(box, outline="#101c2d", width=4)
        draw.rectangle(box, outline=color, width=3 if name == target else 2)
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill="#ffffff", outline="#101c2d", width=2)
        # Keep the measurements off the work surface and away from the gripper.
        col = 22 + 233 * i
        draw.rounded_rectangle((col, 631, col + 213, 700), 9, fill="#101c2d")
        text = name.capitalize() + ("  /  target" if name == target else "")
        draw.text((col + 16, 640), text, color, font(16, True))
        a, b = obj["xy_m"]
        draw.text((col + 16, 665), f"({a*1000:.1f},  {b*1000:.1f})", WHITE, font(18))
    return image
