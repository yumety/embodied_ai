# 实验记录与失败案例

## 抓错恢复

同一组种子 0 至 14 按红、绿、蓝轮换。测试参数只用来制造首次选错，抬升时模型独立回答颜色。每局成功需要依次通过识别、原位放回、重新定位、正确重抓及最终入盒的检查。

| 版本 | 识别到实际错抓 | 确认放回 | 最终入盒 | 日志 |
| --- | --- | --- | --- | --- |
| 初测 | 14/14 | 13 | 12/15 | [错抓初测](../evidence/vlm/wrong_verified/episodes.jsonl) |
| 增加腕部局部复核 | 14/14 | 13 | 12/15 | [第一次复测](../evidence/vlm/wrong_trials/episodes.jsonl) |
| 局部复核改问特写主色 | 15/15 | 15 | 15/15 | [最终复测](../evidence/vlm/putback/episodes.jsonl) |

初测时一局在首次悬停时停止，另两局分别在放回后的辨色、第二次悬停时停止。第一次复测中模型将三张红色局部图都判为空，见[其中一张复核输入](../evidence/vlm/wrong_trials/episode_009/08_hover_review_hover.png)。最终的局部复核只问第三张图的主色，保留原有的双相机定位、像素颜色和夹爪开度检查。复用调试布局的结果仅用于确认这些问题是否修复。

[最终复测汇总](../evidence/vlm/putback/summary.json)和[逐局日志](../evidence/vlm/putback/episodes.jsonl)显示，15 局共执行 240 个动作、240 次逐步检查和 6 次额外复核。每局都实际夹起了干扰物，模型正确识别，放回后重新定位并在第二次抓取中成功入盒。放回偏差平均 0.697 mm，最大 0.894 mm，表示抓取前全局估计与放回后腕部估计之差，包含视觉定位误差。

另测三种反向配色，均通过逐步验收。分别为[红目标误抓蓝](../evidence/vlm/putback_demo/episodes.jsonl)、[绿目标误抓红，种子 18](../evidence/vlm/putback_green/episodes.jsonl)、[蓝目标误抓绿，种子 19](../evidence/vlm/putback_blue/episodes.jsonl)。三局的视觉放回偏差分别为 0.618、0.644、0.904 mm。

仿真和控制逻辑测试覆盖仿真抓取、相机遮挡、原位受阻、松爪高度异常、颜色冲突、复核失败以及无注入标志时的错误恢复。另用真实模型检查了[正常抓取](../evidence/vlm/normal_recheck/episodes.jsonl)、[抓空重试](../evidence/vlm/miss_recheck/episodes.jsonl)和[禁止重试](../evidence/vlm/limit_recheck/episodes.jsonl)。禁止重试时已放回绿块并在第 8 步停止，任务按预期判为失败。

## 早期抓空恢复测试

| 运行条件 | 最终成功 | 平均动作数 | 日志 |
| --- | --- | --- | --- |
| 无偏移，三个颜色各一局 | 3/3 | 8 | [正常抓放](../evidence/vlm/normal/episodes.jsonl) |
| 第一轮，每局首次抓取偏移 60 mm | 14/15 | 14 | [初测](../evidence/vlm/recovery/episodes.jsonl) |
| 增加盒内颜色复核后，相同 15 个布局和偏移 | 15/15 | 14 | [完整复测](../evidence/vlm/verified/episodes.jsonl) |

每组 15 局使用种子 0 至 14，按红、绿、蓝轮换。初测第 7 局目标已接触盒底，模型仍判定停止，见[现场图](../evidence/vlm/recovery/episode_007/14_retreat_global.png)。复测中该局触发了不提供目标颜色的独立提问，模型识别出红块，[原始记录](../evidence/vlm/verified/episode_007/trace.jsonl)保留了两次判断。最终 15 局中每局首次抓空均触发重试，第二次抓稳并放入盒中，共完成 210 次逐步检查及 1 次额外复核。

这些数据反映当时的仿真配色、物体布局范围和固定方向偏移下的表现。复测沿用了排查问题时的布局，不能据此估计陌生场景的成功率。

## 两次错误判断是怎样纠正的

| 条件 | 现场记录 | 复测结果 |
| --- | --- | --- |
| 抓空重试，第 7 局，种子 6 | 红块已接触盒底，[撤回时的腕部图](../evidence/vlm/recovery/episode_007/14_retreat_wrist.png)对应的[回答](../evidence/vlm/recovery/episode_007/trace.jsonl)为 `STOP`，本局得 50 分 | 保持机械臂静止，独立询问盒内颜色。[模型回答](../evidence/vlm/verified/episode_007/trace.jsonl)为 `red`，最终得 100 分 |
| 错抓放回，第 13 局，种子 12 | 已放回绿块，第二次靠近红块时模型要求停止。[复核特写](../evidence/vlm/wrong_trials/episode_013/10_hover_review_hover.png)为红色，[旧提示词](../evidence/vlm/wrong_trials/episode_013/trace.jsonl)得到 `EMPTY` | 本局三张复核输入图逐像素相同。[新提示词](../evidence/vlm/putback/episode_013/trace.jsonl)只问第三张图的主色，模型返回 `RED`，后续抓放成功 |

## OpenCV 定位基线

在 OpenCV 基线测试中，种子 0 至 14 的同一批 15 个随机布局分别以[红块](../evidence/vision/checks/red/episodes.jsonl)、[绿块](../evidence/vision/checks/green/episodes.jsonl)、[蓝块](../evidence/vision/checks/blue/episodes.jsonl)为目标各跑一次，每组均为 15/15。离线将这 45 次目标定位与按种子复现的初始布置值比较，全局平均平面误差为 0.198 mm，最大 0.397 mm。腕部校正后平均为 0.069 mm，最大 0.221 mm。该结果仅描述当前理想仿真条件。

以下命令可在服务器上复算误差。离线脚本只读取已完成的日志并重新生成测试布置值，运行控制器时不会加载它。

```bash
python -m evaluation.localization_report evidence/vision/checks
```
