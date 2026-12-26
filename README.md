# MuJoCo 桌面抓放与视觉闭环纠错

给 Franka Panda 一句指令，例如“把红色方块放进橙色收纳盒”。Qwen3-VL 将任务拆成五个技能并逐步检查画面，OpenCV 用全局和腕部相机定位，逆运动学控制器执行抓放。抓空时，机械臂会松爪、撤回、重新定位。抓错时，它会先把干扰物放回原位，再抓取目标。

[抓空后重抓 · 36 秒](evidence/vlm/demo/pick_place.mp4) · [抓错后原位放回 · 42 秒](evidence/vlm/putback_demo/pick_place.mp4) · [控制流程](docs/control.md) · [实验和失败案例](docs/experiments.md)

![目标是红块，机械臂抬起蓝块后识别出抓错并准备放回](evidence/vlm/putback_demo/wrong.png)

图中模型根据指间特写回答 `BLUE`。控制器将它与任务目标 `red` 比较，得到 `WRONG`。可对照[原始问答](evidence/vlm/putback_demo/episode_001/trace.jsonl)、[动作与接触记录](evidence/vlm/putback_demo/episodes.jsonl)、[放回位置](evidence/vlm/putback_demo/restored_1.png)和[最终入盒位置](evidence/vlm/putback_demo/placement.png)。

## 快速运行

在项目根目录执行。仿真环境使用 Python 3.10，需可用的 OpenGL 后端。无显示器的 Linux 服务器默认使用 EGL。机器人和夹爪模型由 robosuite 提供。

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
./run.sh --target red --video
./run.sh --target cycle --episodes 15 --seed 0
```

以上使用 OpenCV 固定流程。每次运行在 `runs/` 新建目录，写入逐局日志和汇总。`--video` 只录第一局。设置 `PYTHON` 可指定已有仿真解释器。

### 启用本地视觉语言模型

推理进程单独使用 Python 3.11。以下为 NVIDIA GPU 和 CUDA 12.8 环境的配置。请先准备本地 Qwen3-VL-4B-Instruct 权重，默认路径为 `models/Qwen3-VL-4B-Instruct/`，可用 `VLM_MODEL` 指定其他目录。模型加载为离线模式。

```bash
python3.11 -m venv .venv-vlm
.venv-vlm/bin/python -m pip install torch==2.10.0+cu128 torchvision==0.25.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.venv-vlm/bin/python -m pip install -r requirements-vlm.txt
./run.sh --instruction "把红色方块放进橙色收纳盒。" --video
```

已有推理环境可用 `VLM_PYTHON` 指定解释器。默认沿用 `CUDA_VISIBLE_DEVICES`，未设置时选择空闲显存最多的卡，要求至少 12000 MiB。可用 `VLM_GPU` 指定单卡。一批测试只加载一次模型。

### 复现两类异常

```bash
# 首次下降时沿 X 正方向偏移 60 mm
./run.sh --miss-once --target cycle --seed 0 --episodes 15 --video

# 首次选择错误颜色，随后检测、放回并重抓
./run.sh --wrong-once --target cycle --seed 0 --episodes 15 --video
```

两种故障注入互斥，都会启用 VLM。正常运行 `--vlm` 时同样具备恢复能力。每局最多重试 2 次、执行 24 个动作。批量运行中任一局失败会在全部局结束后返回退出码 1。

## 已有结果

| 条件 | 最终成功 | 平均分（满分 100） | 平均动作数 | 逐局记录 |
| --- | ---: | ---: | ---: | --- |
| VLM 正常抓放 | 3/3 | 100 | 8 | [正常](evidence/vlm/normal/episodes.jsonl) |
| 首次抓空，增加盒内颜色复核后 | 15/15 | 100 | 14 | [抓空](evidence/vlm/verified/episodes.jsonl) |
| 首次抓错，改进腕部复核后 | 15/15 | 100 | 16 | [抓错](evidence/vlm/putback/episodes.jsonl) |

两批 15 局测试都使用调试时的布局种子 0～14，目标颜色按红、绿、蓝轮换。以上是开发过程中不同阶段的复测结果，只能说明这些布局上的恢复情况。测试未覆盖陌生物体、任意朝向或动态障碍物。

## 验证

只需 Python 标准库就能核对仓库中保存的日志。两段演示保留了各次模型调用的完整图像。批量实验保留逐局动作、接触、逐步问答、汇总和部分关键帧，需显式指定 `--logs-only` 跳过图像文件检查。

```bash
python3 -m unittest -v evaluation.test_evidence
python3 -m evaluation.verify_vlm evidence/vlm/demo evidence/vlm/putback_demo
python3 -m evaluation.verify_vlm --logs-only evidence/vlm/verified evidence/vlm/putback
```

在仿真环境运行全套测试，控制逻辑测试使用模拟模型回答。完整的新实验输出可直接用 `python -m evaluation.verify_vlm runs/<运行目录>` 检查。

```bash
.venv/bin/python -m unittest discover -v
.venv/bin/python -m evaluation.localization_report evidence/vision/checks
```

## 项目结构

| 目录 | 内容 |
| --- | --- |
| [assets](assets/) 和 [env](env/) | 桌面场景、Panda 模型装配、随机布局和双相机 |
| [control](control/) | RGB 定位、逆运动学、VLM 规划与检查、异常恢复 |
| [evaluation](evaluation/) | 独立计分、录屏、日志核对和自动测试 |
| [evidence](evidence/) | 归档演示、历史实验与失败案例 |
| [docs](docs/) | 控制细节、运行参数和实验分析 |

控制器不读取方块或盒子的真值坐标。MuJoCo 接触信息用于独立计分与展示。抓起目标记 50 分，完成搬运、释放并通过最终入盒检查记 100 分，未抓起记 0 分。
