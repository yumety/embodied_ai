"""Local VLM client using a persistent offline worker in a separate Python env."""

import json
import os
from pathlib import Path
import select
import subprocess


class ModelError(RuntimeError):
    pass


class LocalVLM:
    def __init__(self):
        root = Path(__file__).resolve().parents[1]
        self.model = os.getenv("VLM_MODEL") or str(root / "models/Qwen3-VL-4B-Instruct")
        self.python = os.getenv("VLM_PYTHON") or str(root / ".venv-vlm/bin/python")

    def __enter__(self):
        env = os.environ.copy()
        if env.get("VLM_GPU"):
            env["CUDA_VISIBLE_DEVICES"] = env["VLM_GPU"]
        elif not env.get("CUDA_VISIBLE_DEVICES"):
            devices = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                text=True,
            )
            free, index = max((int(m), i) for i, m in (row.split(",") for row in devices.splitlines()))
            if free < 12000:
                raise ModelError("No GPU with at least 12000 MiB free for Qwen3-VL-4B")
            env["CUDA_VISIBLE_DEVICES"] = index
        env.update(OMP_NUM_THREADS="2", HF_HUB_OFFLINE="1")
        worker = Path(__file__).with_name("vlm_worker.py")
        self.process = subprocess.Popen(
            [self.python, "-u", str(worker), self.model],
            env=env,
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        try:
            self.info = self._read(240)
            self.info["devices"] = env["CUDA_VISIBLE_DEVICES"]
            if not self.info.get("ready"):
                raise ModelError("No VLM startup confirmation")
        except BaseException:
            self.close()
            raise
        return self

    def _read(self, timeout):
        if not select.select([self.process.stdout], [], [], timeout)[0]:
            self.close()
            raise ModelError("Local VLM timed out")
        line = self.process.stdout.readline()
        if not line:
            raise ModelError("Local VLM process stopped. Check GPU and model path.")
        answer = json.loads(line)
        if "error" in answer:
            raise ModelError(answer["error"])
        return answer

    def ask(self, prompt, images, limit=100):
        request = dict(prompt=prompt, images=list(map(str, images)), limit=limit)
        print(json.dumps(request), file=self.process.stdin, flush=True)
        return self._read(90)["response"].strip()

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()

    def __exit__(self, *args):
        self.close()


class Trace:
    """Persist the exact images, question and raw output of each model call."""

    def __init__(self, model, capture, directory):
        self.model = model
        self.capture = capture
        self.directory = directory
        directory.mkdir()
        self.events = []

    def query(self, stage, prompt, step, detail=None, limit=12):
        from time import monotonic
        from PIL import Image

        index = len(self.events)
        prefix = f"{index:02}_{stage}"
        paths = []
        for camera in ("global", "wrist"):
            rgb = self.capture(camera).rgb
            path = self.directory / f"{prefix}_{camera}.png"
            Image.fromarray(rgb).save(path)
            paths.append(path)
        if detail:
            # Fixed optical crop. It never depends on target location or contact.
            path = self.directory / f"{prefix}_{detail}.png"
            crops = {"gap": rgb[325:437, 356:604], "hover": rgb[116:180, 448:512]}
            self.crop = crops[detail].copy()
            Image.fromarray(self.crop).save(path)
            paths.append(path)
        t0 = monotonic()
        response = self.model.ask(prompt, paths, limit)
        event = dict(
            step=step,
            stage=stage,
            images=[p.name for p in paths],
            prompt=prompt,
            response=response,
            latency_s=round(monotonic() - t0, 3),
        )
        self.events.append(event)
        with (self.directory / "trace.jsonl").open("a", encoding="utf-8") as log:
            print(json.dumps(event, ensure_ascii=False), file=log)
        print(f"  VLM {step:02} {stage:<9}  {' '.join(response.split())}", flush=True)
        return response
