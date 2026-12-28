# FlashCUA-RUA 实时双工加速实验开展计划

> **文档版本**：v3.0（2026-12-28 16:35 CST，代码基线 `robodive-v4` `main` @ `18336a4`）  
> **底座模型**：`Qwen3.8-27B`（冻结原生词表，零新 Token，保留原生 `qwen3_5_mtp` 无损投机解码）  
> **评测基准**：`LIBERO-Pro2`（单臂，96 局分层集 / 339 局全量集）与 `RoboDojo`（双臂，`official80-34`）

---

## 摘要

**FlashCUA-RUA** 面向具身智能机器人操作代理（Robot-Use Agent, RUA），在**完全保留底座模型原有文本词表、不引入外部异步判别模型（如 CAG / Decision2 / Best-of-K）**的前提下，检验两条协同加速路线能否在 `LIBERO-Pro2` 与 `RoboDojo` 上实现 **≥4× 端到端墙钟加速且成功率不掉点（并力争显著提点）**：

1. **极简动作协议 + 洁净仿真验证 SFT（压缩 S2 输出长度 `90%`）**：借鉴 FlashCUA 的无包裹动作语法，用词表内已有符号 `«...»`、`!`（调用）、`>`（串行链）、`|`（双臂并行）替代冗长的 JSON/XML `python(code)` 工具调用与 `<think>` 长思考，配合因果状态头 `<state>t=N; phase=...; hold=0|1 (or L,R); ok=0|1; budget=...</state>` 与原生 `bf16_mtp`（`k=3`）投机解码。
2. **三阶段真双工执行运行时（消除 S2–S1 串行气泡）**：保留文本词表，依次吸收 **FlashCUA**（机械臂运动尾段异步抓取帧 + ViT/KV Prefill 重叠）、**FastVLA**（宏块异步环形执行队列，零块间气泡）与 **Ora-Omni**（运动中观测 Tick 与 `«cont!»` / `«abort! > ...»` / `«sync!»` 抢占/稳态屏障原语）。

截至 **2026-12-28 16:35 CST**，已完成纯 Harness 消融（Wave 1–5）、`v2` 全参/LoRA 探路验证（银河 `4×H200` `LIBERO-Pro2 n=24` 已实测 **`SR 29.2%`、`+12.5 pp`**、**成功局 `45.3 s`（`5.29×` 加速）**、单轮输出 **`68.2 tok`（`-90.8%`）**），完成针对审计 3 大数据缺陷的 **`v3` 全量清洗 + 真实 MuJoCo 仿真回放验收（10/10 局、101/101 轮、0 报错）**，并已双集群拉起洁净 `v3` 全参（银河 `2×4` H200）与 `v3` LoRA+MTP（KML `5kpro` 8 卡）训练。

---

## 一、总体排期与算力预算

### （一）资源边界与硬性约束
- **可用集群**：仅使用 **银河 H200**（workspace `696563`，严格硬上限 **≤16 张并发卡**，经 `yinhe_dlc_submit.py` 强门控）与 **KML `5kpro`**（单机 `8× RTX PRO 5000 72GB`）。**严禁使用任何 A800 算力**。
- **平台守护与存储红线**：KML `5kpro` 须实时满足 GPU 峰值 ≥90%（空载 100% 占卡）、显存 ≥20%、CPU >10%、内存与 `/dev/shm` 各 ≥2% 且 <85%（95% 强杀），严禁改动 `5kpro-{res,guard,cpu}-500065364`；`/dev/shm` 上限保守按 `8 GB` 计且禁放数据/模型/缓存（运行时通过 RO `/dev/shm` + `libflashcua_sem_var.so` 零写入隔离）；大产物仅落 `/ytech_m2v8_hdd/tcz/` 或 `/mnt/project/humanoid-vla/tcz/`（严禁写满 `/ytech_m2v5_hdd`）。

### （二）分阶段排期与卡时账本

**表 1　FlashCUA-RUA 分阶段实验排期（窗口按 2026-12-28 起算；卡时 = 分配卡数 × 墙钟）。**

| 阶段 | 状态 | 集群与算力 | 预计墙钟 / 卡时 | 本阶段核心产出与进入下一阶段放行规则 |
|---|---|---|---|---|
| **P0：Harness 校准与 `v2` 探路** | **已完成** | H200 4–8 卡 + 5kpro 8 卡 | 已完成 | 完成 `v2` 全参 (`eval_loss=0.2111`) 与 LoRA (`0.2687`)；`4×H200` `LP2 n=24` 实测 `45.3s` 成功局 (`5.29×`)；暴露并修复 3 类数据缺陷、`_fc_tmp_1` 崩溃、pre-setup `dispatch` 挂钩顺序、`soft_guards` 与双臂相机序列。 |
| **P1：`v3` 洁净数据与真仿真校验** | **已完成** | `dsw-8gpu` CPU + `5kpro` 1 卡 SAM3/MuJoCo | 已完成（~1 h） | 交付 `flashcua_sft_data_v3`（`14,161` train / `142` val，4 基准覆盖）；静态审计 4 项清零（`hold!=0` 达 `23.03%`）；真实 `LiberoPro2Session` 回放 **10/10 局 / 101/101 轮 0 报错**且验证物理 `(holding)`。 |
| **P2：`v3` 一阶段 SFT 训练（双路并行）** | **进行中** | 银河 `2×4` H200（8 卡，全参+25% VQA）<br>KML `5kpro`（8 卡，BF16 LoRA `r=16`） | H200：`~7.7 h`（62 卡时，预计 23:15 CST）<br>5kpro：`~4.5 h`（36 卡时，预计 20:15 CST） | H200 交付 `checkpoint-148 (0.5 ep)` 与 `checkpoint-296 (1.0 ep)` + MTP 软链嫁接；5kpro 交付 `checkpoint-80/160` + `merged_hf_mtp`。放行门槛：`val eval_loss <= 0.22`（全参）/ `<= 0.25`（LoRA），零 OOM/NaN。 |
| **P3：`v3` + 修复版真双工主表与消融评测** | 待启动（P2 落盘即切） | 银河 H200 `4–8` 卡 + KML `5kpro` `8` 卡 | `~4–6 h`（48–64 卡时） | 在冻结 `LIBERO-Pro2 96ep`（及 `339ep`）与 `RoboDojo official80-34` 上跑齐配对主表（`Base` vs `v2` vs `v3` vs `v3 + Stage-1 Duplex`），拆分 MTP、极简协议、`soft_guards` 与 `TailPrefillOverlap` 各自收益。 |
| **P4：真双工 Stage-2/3 闭环与二阶段数据/SFT** | 规划中（P3 达标后） | 银河 H200 `8` 卡 + KML `5kpro` `8` 卡 | `~12 h`（128 卡时） | 合成带运动中观测 Tick 的双工训练数据（`«cont!»` / `«abort! > ...»` / `«sync!»` 样本，真仿真回放校验），接入 `DuplexChunkExecutor` 实测异步宏块零气泡执行与中段纠偏抢占，视收益决定是否接入轻量 RL/DPO 收敛长程恢复。 |

---

## 二、核心方法与数据/双工设计

### （一）极简文本动作协议（`flashcua_rua_v3`，零新词表）
- **输出结构**：每轮固定 `1` 行因果状态头 + `1` 段原生 `«...»` 动作块（`tools=[]`，无 JSON/XML/Python 代码块包裹）：
  ```text
  <state>t=2; phase=grasp; hold=0; ok=1; budget=fast</state>
  «goto!0.427,0.068,0.073,pitch=90,yaw=0 > grip!0 > goto!0.427,0.068,0.27 > look!'all',tile=True»
  ```
- **统一规范**：单臂 `hold=0|1`、双臂 `hold=L,R`（严格基于观测 `(holding)` / `closed on something` / `opened` 因果维护）；夹爪参数全链路统一 `0`（闭合）/`1`（张开）或 `0..1` 浮点；System Prompt 彻底清除 `robot.<method>`、`Python` 与 `grip!open` 残留。
- **容错执行对齐（`soft_guards=True`）**：对齐原生 HexaShell 教师轨迹执行语义，避免因未被引用的 `find!` 返回空或接触物体时 `goto!` 差十余毫米返回 `ok=False` 而中断后续 `grip!0` 与 `look!`；双臂 `measure!'label'` 默认相机序列修正为 `head -> left_wrist -> right_wrist`。

### （二）三阶段真双工执行架构（保留原文本词表）
| 双工阶段 | 借鉴来源 | 实现模块与机制 | 消除的瓶颈 | 当前状态 |
|---|---|---|---|---|
| **Stage 1：运动尾段异步抓取 + KV/ViT Prefill 重叠** | FlashCUA | `TailPrefillOverlap` + `AsyncVisionWarmupManager` + pre-setup `wrapped_dispatch` | 将下一轮 KV Prefill / 视觉编码叠在机械臂 `goto!/arc!/both` 运动窗口内 | **已实现、已修复挂钩顺序、已单测通过，P3 实测增益** |
| **Stage 2：宏块异步环形执行队列** | FastVLA | `DuplexChunkExecutor`（解耦 S2 生成与 `«a1 > a2 > a3»` 连续执行） | 消除动作块切换时的串行等待气泡（S2 提前预取下一宏块） | **核心队列与抢占逻辑已单测通过，P4 接入仿真长程主循环** |
| **Stage 3：运动中观测 Tick 与原语级抢占** | Ora-Omni | `«cont!»`（续行不打断）、`«abort! > ...»`（清空余队立即重规划）、`«sync!»`（精细抓取稳态屏障） | 动态扰动 / 滑动偏移场景下无需等整块执行完即可毫秒级纠偏 | **DSL 编译与状态机已就绪，P4 补齐双工 Tick 数据并训测** |

### （三）`v3` 训练数据配方（经静态 + 真实仿真双重验收）
- **主动作数据（75%）**：`flashcua_sft_data_v3`（来源 `Fast-RUA-SFT-Action`，AST 确定性反编译 + 严格因果坐标解析）
  - **Train**：`14,161` 条多轮轨迹 / `77,413` 轮助手回复（`LIBERO 5,698` | `RoboCasa 3,236` | `RoboDojo 3,103` | `RoboTwin 2.0 2,124`），非零 `hold` 占 **`23.03%` (`17,832` 轮)**。
  - **Val**：`142` 条 / `1,159` 轮（`LIBERO 39` | `RoboCasa 62` | `RoboDojo 29` | `RoboTwin 12`），非零 `hold` 占 **`24.25%` (`281` 轮)**。
- **通用能力防遗忘配比（25%，银河全参）**：`track_c_vqa_cotrain`（`20,381` 条），防止纯极简动作 SFT 损害视觉定位与空间推理能力。
- **MTP 无损加速嫁接**：训练仅更新主干权重，导出时通过 `graft_mtp_to_full_ckpt.py` / `merge_flashcua_lora_mtp.py` 完整保留原生 `15` 个 `mtp.*` 权重（`849 MB`），直接支持 vLLM `bf16_mtp`（`qwen3_5_mtp`, `k=3`）。

---

## 三、主实验与消融评测矩阵

所有对比均在**相同冻结评测集**（`LIBERO-Pro2 96ep` 主集 / `s24` 快检子集；`RoboDojo official80-34` `layout=0, max_turns=80`）和**相同硬件拓扑**（H200 `coloc` 或 `5kpro` `TP1`）下配对执行，同步记录 `SR`、全量/中位/成功局墙钟时间（`wall_s`）、单轮 S2 延迟（`TTFT + decode`）、单轮输出 Token 数（`ctok/t`）、Early Aborts 与双工重叠率（`overlap_ratio`）。

**表 2　核心主表与消融实验矩阵。**

| 编号 | 模型权重 | Serving Profile | 运行时配置 | 验证问题 / 主对比目标 | 状态 |
|---|---|---|---|---|---|
| **B0** | `Qwen3.8-27B` Base（未训练） | `bf16_plain` / `bf16_mtp` | `A0_serial`（原生 HexaShell `python()`） | 零样本全串行基线锚点（`239.5 s`, `743 tok/t`, `16.7%` on `s24`） | **已有锚点** |
| **B1** | `Qwen3.8-27B` Base（未训练） | `bf16_mtp` | `A5 + raw_flashcua_no_tools` | 零样本极简协议基线（验证训练前格式漂移与长思考开销） | **已有锚点** |
| **E1** | `v2` Full-Param (`ckpt-296-mtp`) | `bf16_mtp` | `A5 + raw + off`（旧严格 guard，无 pre-setup hook） | 首个全参 SFT+MTP 锚点（`s24`: **`29.2%`**, **`63.1 s / 45.3 s`**, `68.2 tok/t`） | **已完成 (`s24`)** |
| **E2** | `v3` LoRA+MTP (`5kpro`, `ckpt-160`) | `bf16_mtp` | `A5 + raw + off + soft_guards`（无双工） | 检验洁净 `v3` 数据 + `soft_guards` 在轻量 LoRA 上的净增益 | P2 完成后首跑 |
| **E3** | `v3` Full-Param (`H200`, `ckpt-296-mtp`) | `bf16_mtp` | `A5 + raw + off + soft_guards`（无双工） | **核心主对比 1（`E3 vs E1/B0`）**：洁净 `v3` 全参相对 `v2` 与 `B0` 的成功率与速度跃升 | P2 完成后首跑 |
| **E4** | `v3` Full-Param (`ckpt-296-mtp`) | `bf16_mtp` | **`E3 + --duplex-tail-prefill`**（Stage-1 真双工） | **核心主对比 2（`E4 vs E3`）**：验证运动尾段异步 KV/ViT Prefill 重叠带来的实测端到端延迟缩减 | P3 配对必跑 |
| **E5** | `v3` Full-Param (`ckpt-296-mtp`) | `bf16_plain`（关 MTP） | 同 `E4`（关 MTP 消融） | 量化原生 `bf16_mtp` 投机解码在极简短输出下的净加速贡献 | P3 消融 |
| **E6** | `v3` Full-Param (`ckpt-296-mtp`) | `bf16_mtp` | `E4 + adaptive_turn1`（首轮低思考，后续 `off`） | 检验复杂长程任务（`LIBERO-10` / `RoboDojo`）首轮浅推理是否进一步抬升 SR 而不拖慢速度 | P3 消融 |
| **E7** | `v3.5` Duplex-Tick SFT（P4） | `bf16_mtp` | **完整 3 阶段真双工（Stage 1+2+3）** | 检验 `DuplexChunkExecutor` + `«cont!»`/`«abort!»`/`«sync!»` 在动态扰动与长程双臂任务上的极限速度与抗扰成功率 | P4 进阶 |

---

## 四、量化放行门槛与止损/回退规则

**表 3　各阶段硬性验收门槛（不达标立即定位修复，不盲目放大算力）。**

| 阶段 | 硬性验收指标（Gate） | 未达标处置 / 回退动作 |
|---|---|---|
| **P1 数据与真仿真** | 静态审计 `robot.<method>=0`、`Python=0`、`grip!open=0`、`grip='open'=0`、`hold!=0 > 20%`；真实 MuJoCo 回放 `>=10` 局 `DSL/API errors = 0` 且验证物理 `(holding)`。 | **已全部通过（10/10 局、101/101 轮 0 报错）**。 |
| **P2 `v3` SFT 训练** | H200 全参 `eval_loss <= 0.22`；5kpro LoRA `eval_loss <= 0.25`、`token_acc >= 91%`；训练全程 0 OOM / 0 NaN；5kpro 8 卡利用率 `>=90%`、`/dev/shm < 85%`。 | 若 `0.5 ep` 已过拟合（`1.0 ep` `eval_loss` 回升），优先采用 `0.5 ep` 检查点；若 5kpro 发生异常退出，trap 自动恢复 `reserve` 占卡。 |
| **P3 主表与双工评测** | ① **速度达标**：H200 `LIBERO-Pro2 96ep` 相对 `B0` 端到端均值加速 **≥4.0×**（目标均值 `<60 s`、成功局 `<40 s`、单轮 S2 `<1.5 s`）；`RoboDojo official80-34` 加速 **≥3.5–4.0×**；<br>② **精度不掉点**：`E4` 在 `LIBERO-Pro2 96ep` 上 `SR >= B0`（目标超过 `27.1%` 外部参考线），`RoboDojo` 上 `SR >= 20.6%`；<br>③ **双工有效**：`E4` 实测 `tail_prefill_completed > 0`、`sim_dispatch_calls > 0` 且 `TTFT`/端到端耗时低于 `E3`。 | 若 `thinking=off` 在复杂双臂/长程套件出现 SR 回落，启用 `E6`（`adaptive_turn1`）；若 `soft_guards` 放行后出现误抓浪费步数，仅对 `grip!0` 后无意义长举升加轻量回退，保留接触 `goto!` 宽容度。 |
| **P4 3 阶段真双工** | 引入 `«cont!»`/`«abort!»`/`«sync!»` 闭环后，在动态语言/物体扰动子集上 `abort!` 有效纠偏率 >50%，且常规局端到端耗时相对 `E4` 再降 `15%–25%`、SR 不降。 | 若中段 `abort!` 误触发导致震荡，提高抢占置信门槛或仅在 `sync!` 屏障处触发视觉复核，保留 `E4` 作为稳定发布版本。 |

---

## 五、当前实测锚点与在跑作业索引（2026-12-28 16:35 CST）

- **代码与测试基线**：`https://github.com/VisionChengzhuo/robodive-v4` `main` @ **`18336a4`**（`v4` tag 未改动；核心单测 **185/185 通过**）。
- **已落盘关键产物**：
  - `v3` 洁净数据（银河 & KML 双端就绪）：`/mnt/project/humanoid-vla/tcz/flashcua_sft_data_v3/` 与 `/ytech_m2v8_hdd/tcz/flashcua_sft_data_v3/`（`train.jsonl` SHA-256 `83d31c26...`，`val.jsonl` `c62fcd66...`）。
  - 真实仿真回放报告：`/ytech_m2v8_hdd/tcz/flashcua_sft_data_v3/sim_verify_{val,train}.json`（`10/10` 局、`101/101` 轮、`0` 报错）。
  - `v2` 全参基线权重与评测：`/mnt/project/humanoid-vla/tcz/models/q38_fc_v2_full_mtp`（`eval_loss=0.2111`），评测结果 `/mnt/project/humanoid-vla/tcz/flashcua_runs/h200_q38_v2_full_lp2_s24_duplex/`（`7/24 = 29.2%`, `63.1 s / 45.3 s`, `68.2 tok/t`）。
- **当前在跑 `v3` 训练作业**：
  - **银河 `2×4` H200 全参 `v3`**：作业 `dlcnu14wb633xnvm`（step `27/296`, `loss_action=0.2685`, 初始降损 `-20.5%`，预计 `~23:15 CST` 完结）。
  - **KML `5kpro` 8×5000P LoRA `v3`**：`klingai-wlf2-ge124-node56` / `tmux: fc_sft_v3_lora16_ep1`（step `25/160`, `loss=0.286–0.329`, 初始 `eval_loss` 降 `-20.6%`，8/8 卡 `100%`，预计 `~20:15 CST` 完结）。
