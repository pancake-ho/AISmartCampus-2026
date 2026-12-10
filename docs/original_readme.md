# PPO 直播测试平台（ppo_live_testbed）

用 dash.js 真实播放直播视频，测试 `propoesd2nd.py` 训练出的 PPO 模型（码率 + 播放速度 + 跳过）。整体结构照朋友的 `ICC_Livestreaming/testbed` 改写：服务器负责直播源、网络模拟、策略决策和记录，浏览器只负责播放和上报。

## 1. 它是怎么工作的

一个 Python 进程（`server.py`）包办所有事情：

1. 在**控制页**选算法、信道 SNR、模型、同时观看人数和次数，点 Start。服务器创建一个会话，直播起点 T0 = 现在 + 1 秒。
2. **播放页**（dash.js 4.7.4）加载服务器生成的动态 MPD，所以 dash.js 处于真正的直播模式，能测出直播延迟。
3. 每段写入缓冲后，播放页调用 `/api/decide`。服务器用模型决定下一段的码率、速度和是否跳过，播放页用 `setQualityFor` 设码率。
4. 播放页请求分片时，服务器先等到这一段"生成"的时刻（第 m 段在 T0 后 2m 秒），再**按信道速率一点一点发送**。这就是网络模拟，在服务器上完成，浏览器不用装任何东西。
5. 一段发完，服务器用**真实的完成时刻**更新"模型时间线"。模型的输入 [τ, B] 全部由这条时间线算出，公式和 `propoesd2nd.py` 的训练环境完全相同。
6. **跳过**：服务器跳过第 m 段后，下一个请求直接发第 m+1 段的内容，缓冲区里留下 2 秒空洞，播放页一到空洞就立即跳过去。
7. **速度**：播放页在第 m 段开始播放时设置播放速度。
8. 播放页每 0.5 秒记录一次直播延迟、缓冲、速度等。会话结束时保存汇总；批量实验会自动换下一个信道种子，最后给出均值和标准差。

## 2. 和朋友的版本有什么不同

| 部分 | 朋友的版本 | 本版本 |
|---|---|---|
| 策略 | 他的 33 维状态 PPO、SLVS、ALVS | `propoesd2nd.py` 的 PPO（状态 [τ, B]）、B1 缓冲规则、dash.js 自带 ABR |
| 模型时间线 | `model_timeline.py`（他的公式） | `our_timeline.py`（`propoesd2nd.py` 的公式，逐块对照完全一致） |
| 信道 | 距离 25 m，衰落每 1 s 换 | 训练用的参数：距离 20 m，阴影和衰落都每 2 s 换（同一个 `channel.py` 类） |
| 网络条件 | SNR | SNR，再加"同时观看人数 N"（每人分到容量的 1/N）和"模型与信道 SNR 不同"的组合 |
| 推理 | PyTorch | numpy（服务器不用装 PyTorch） |
| 跳过时的空洞 | 交给 dash.js 跳 | 播放页立即跳（见第 7 节第 1 条） |
| 视频内容 | `content_synthetic.tar` | 用 `make_content.py` 自己生成，格式相同 |

## 3. 需要的环境

- Python 3.8 以上，numpy（服务器和测试都只需要它）
- ffmpeg（带 libx264），只在生成视频内容时用。没有系统 ffmpeg 时，`pip install imageio-ffmpeg` 也可以，`make_content.py` 会自动找到它
- Chrome 浏览器

## 4. 第一次使用

```bash
cd ppo_live_testbed

# ① 生成视频内容：20 档 × 300 段 × 2 秒，约 2 GB。多核机器上几分钟，单核会慢很多
python3 make_content.py
python3 tests/check_content.py content          # 应显示 OK

# ② （可选）确认模型时间线和训练环境一致
python3 tests/verify_timeline.py                # 应显示 PASS
```

`models/` 里已经放好了 5 个模型（25/30/35/40/45 dB），由上传的 actor 权重转换而来。重新训练后，用下面的命令转换新模型，不需要 PyTorch：

```bash
python3 tools/convert_pth.py 35Combined_ppo_episode_final_actor.pth models/actor_snr35.npz
```

## 5. 每次运行

```bash
python3 server.py --content content --port 8080
```

终端会显示 `testbed server: http://<服务器IP>:8080/`。在 Chrome 里打开这个地址，进入控制页：

- **Algorithm**：Proposed（我们的模型）、B1 buffer-based、dash.js ABR
- **Channel SNR**：25 / 30 / 35 / 40 / 45 dB，或 All（依次跑完 5 个 SNR）
- **Model**：matched 表示用和信道 SNR 相同的模型；也可以固定用某一个，比如 45 dB 模型放到 25 dB 信道里，就是"网络比训练时差"
- **Action selection**：sample（和训练代码一样按概率抽样，用 Policy seed 固定随机数）或 argmax
- **Concurrent viewers**：N 个人平均分享容量，用来模拟很多人同时看直播
- **Runs**、**Channel seed**：同一组种子下，不同算法遇到的信道完全一样，可以直接对比

点 Start 后会自动打开播放页。**播放时 Chrome 窗口要一直显示在前台**，切到后台或最小化，视频会停。批量实验时，每个会话结束后播放页会自己刷新、开始下一个。

快速试跑时可以只跑 30 段：`python3 server.py --content content --port 8080 --chunks 30`。

## 6. 结果在哪里

每个会话一个文件夹 `runs/<会话名>/`（批量实验在 `runs/<批量名>/<会话名>/`，外加 `batch.json`）：

- `summary.json`：模型时间线的汇总和逐块记录（决策时刻、完成时刻、播放开始、卡顿、延迟、奖励、模型输入和动作概率），以及播放器实测的汇总
- `server_events.jsonl`：服务器事件（每次播放、跳过、结算）
- `client_events.jsonl`：播放器事件（dash.js 延迟采样、卡顿、跳转、速度设置等）

整理成表：

```bash
python3 summarize_run.py runs/<会话名或批量名>
```

指标说明：level 和 Mbps 是平均码率档位和码率；mean τ 和 final τ 是每块开始播放时的直播延迟的平均值和最后一块的值（与训练环境 `tau_i` 同一个定义）；stall 是卡顿总时间和发生卡顿的块所占比例；skip 是跳过的块所占比例；speed 是平均播放速度。播放器一行是 dash.js 实测的卡顿和直播延迟。

## 7. 需要知道的几点

1. **dash.js 4.7.4 在直播模式下跳空洞会故意等待。** 它遇到缓冲空洞时，先等"空洞那么长的时间"再跳。朋友的版本靠空洞实现跳过，所以实际上跳过并不能降低延迟：在 25 dB 信道上用 45 dB 模型测试时，模型时间线算的延迟是 6.1 秒，播放器实测却涨到 30.5 秒。本版本关掉了 dash.js 自己的跳空洞，改成播放头一到空洞就立即跳过，修好后播放器实测 6.2 秒，与模型一致。朋友的测试平台也有这个问题。
2. **旧模型看到的 τ 只增不减。** `propoesd2nd.py` 里状态 τ 的算法，结果等于"开播的 4 秒 + 累计卡顿"，加速、减速、跳过都改变不了它。所以卡顿一多，τ 就一直很大，模型会持续选择跳过。例如 45 dB 模型放在 25 dB 信道上，30 段里跳过了 23 段。新的训练脚本 `propoesd2nd_tau.py` 改成了真实延迟，见第 9 节。测试平台会按每个模型训练时的定义来算 τ。
3. **B1 的阈值是我们自己定的。** 论文没有给出 B1 的阈值。这里用的是：缓冲 ≤ 1 秒选最低档，≥ 8 秒选最高档，中间按码率线性取值。可以用 `--b1_reservoir`、`--b1_cushion` 修改。注意在直播里缓冲通常只有 2 秒左右，纯按缓冲选码率的规则天然不太稳定：网络差时一卡顿，延迟变大、可用的缓冲也变大，规则反而会选更高的码率。
4. **网络模拟只会让网络变慢。** 浏览器到服务器的真实网络必须比模拟的信道快，这在同一个局域网或校园网里通常没问题。
5. **测试平台和仿真器的小差别。** 决策时刻取"模型的决策时刻"和"请求真正到达的时刻"中较晚的一个；发送每 10 毫秒按速率补一次额度。同一信道、同一模型（argmax）下，30 段的动作和仿真器完全相同，完成时刻平均相差约 20 毫秒。

## 8. 文件一览

| 文件 | 作用 |
|---|---|
| `server.py` | 服务器（直播源、网络模拟、决策、记录、批量实验） |
| `our_timeline.py` | 模型时间线（`propoesd2nd.py` 的公式） |
| `our_policy.py` | 我们的 PPO（numpy 推理）、B1 规则、dash.js 直通 |
| `channel.py` | 无线信道（朋友代码里的同一个类） |
| `make_content.py` | 生成合成视频内容 |
| `summarize_run.py` | 把结果整理成表 |
| `static/control.html`、`static/player.html`、`static/dash.all.min.js` | 控制页、播放页、dash.js 4.7.4 |
| `models/actor_snr*.npz` | 5 个模型 |
| `tools/convert_pth.py` | 把新训练的 actor 权重转成 npz |
| `tests/verify_timeline.py` | 模型时间线与训练环境逐块对照 |
| `tests/headless_session.py` | 不开浏览器跑一个会话，并和离线仿真比较 |
| `tests/check_content.py` | 检查视频内容文件（朋友的工具） |
| `reference/propoesd2nd.py` | 原训练代码（对照测试用） |
| `reference/propoesd2nd_tau.py` | 新训练代码：状态用真实延迟、奖励在乎延迟（见第 9 节） |
| `VALIDATION.md` | 验证记录 |

## 9. 用新训练脚本（propoesd2nd_tau.py）训练的模型

`propoesd2nd_tau.py` 在原脚本基础上改了两处，开关在文件开头：

- `TAU_STATE = 'true'`：状态里的 τ 改为决策时刻的真实直播延迟（当前时刻 − 播放头所在的视频位置，跳过的内容算作已经过）。慢放会让它变大，加速和跳过会让它变小。设为 `'code'` 就是原来的定义。
- `REWARD_MODE = 'latency_aware'`：质量项改为 W1·k²/20（最大 20），卡顿项用当前块自己的卡顿，延迟项用下一个决策时刻的真实延迟的平方。设为 `'original'` 就是原来的奖励。原奖励里质量项是 k²（最大 400），截断上限却是 +20，所以只要选的档位不低，奖励几乎总是 +20，延迟再大也看不出区别（例如档位 15 时，延迟不超过约 20 秒都不扣分）。

训练和使用：

```bash
python3 propoesd2nd_tau.py                       # 先在文件末尾的 SNR_LIST 里写要训练的 SNR
# 结果在 results/Proposed2nd_tautrue_latency_aware/SNR_<S>/，里面有 model_meta.json
python3 tools/convert_pth.py results/Proposed2nd_tautrue_latency_aware/SNR_35/Combined_ppo_episode_final_actor.pth \
        models_tautrue/actor_snr35.npz --meta results/Proposed2nd_tautrue_latency_aware/SNR_35/model_meta.json
python3 server.py --content content --port 8080 --models models_tautrue
```

npz 文件里记着模型训练时的 τ 定义和奖励，服务器会自动按它计算模型的输入；播放页 algorithm 一行会显示 `τ true` 或 `τ code`。旧模型（`models/`）照常可用。
