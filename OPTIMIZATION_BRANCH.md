# Flora vLLM 高吞吐批处理优化分支说明（`feat/vllm-gb202-opt`）

本分支基于上游 `NVlabs/Flora`（`main`）构建，在不修改 `captioner/batch_utils/vendor/` 下任何受哈希锁保护文件的前提下，新增了一套面向单视角第一视角视频（`human` profile）的 **零落盘、异步多进程解码 + vLLM 连续批处理** 标注实现，并在 **NVIDIA RTX PRO 6000 Blackwell（96 GB GB202）** 上完成了 16 个真实 Human-1M 视频的全量控制变量消融实测。

---

## 1. 本分支新增文件

| 新增文件 | 职责说明 |
|---|---|
| `captioner/batch_utils/prepare_vllm_weights.py` | 一次性离线权重准备脚本：合并 9B 的 496 个 FP32 LoRA（保留 48 个 FP32 GDN 参数，导出 17.53 GiB）；将 27B 109.5 GB FP32 权重转为 BF16（保留 96 个 FP32 GDN 参数、剔除 256 个空 `_extra_state`、修复 `text_config.output_hidden_states=False`，导出 50.96 GiB）。 |
| `captioner/batch_utils/vllm_batch_pipeline.py` | 高吞吐 vLLM 批标注主程序：包含 MP4 包头快读 `demux_pts()`、CUDA 前 `spawn` 4 进程 CPU PyAV 解码池、零 `/tmp/*.png` / 零 JPEG q98 内存直通、常驻 vLLM 0.33 引擎，以及 `--batched-retry`（跨视频合批重试）、`--sleep-mode`（vLLM 无损显存休眠切换）和 `--fp8`（Blackwell 在线 FP8）三大可组合优化开关。 |
| `captioner/batch_utils/requirements-vllm.txt` | 独立的 vLLM 0.33 推理环境依赖说明（与同仓库 `rewarder/batch_utils/requirements.txt` 对齐）。 |

> **最小侵入原则：** 未触碰 `captioner/batch_utils/vendor/**` 中任何文件，`bootstrap.py` + `vendor/MANIFEST.json` 的 27 文件完整性校验保持 100% 原样通过；`vllm_batch_pipeline.py` 直接复用原仓 `vendor/.../fine_subtask.py:255` 原生预留的 `async def apredict()` 异步回调接口。

---

## 2. 本分支具体优化了什么（对应原始代码瓶颈）

1. **消除冷启动校验、每视频反复卸载重载与隐藏状态泄漏**
   - 原仓定位：`models.py:55-162`、`pipeline.py:154-169`、`captioner/config.json:129`、`vendor/tempseg_fp32_loader.py:26-49`。
   - 改造效果：离线合并 LoRA 并转换 BF16（严格保护 48/96 个 GDN `A_log`/`dt_bias` 为 FP32），vLLM 引擎持久化常驻，消除单线程 89.1 秒 SHA-256 校验、298.8 GB PCIe 反复重载与 5.27 GiB 隐藏状态泄漏。
2. **消除 `/tmp/*.png` 落盘、JPEG q98 二次转码与单线程重复解码**
   - 原仓定位：`pipeline.py:85-107`、`vendor/flora_unified/unified_input.py:52-81`、`preprocessing.py:15-22`、`media.py:25-95`。
   - 改造效果：以包头解封装 `demux_pts()`（~22 ms）替代全片像素解码 `probe()`（1.85 s）；以 CUDA 前 `spawn` 预启动的 4 进程 CPU PyAV 池在后台异步解码并直通内存 RGB 数组，热批次等待 GPU 解码时间降至 **0.00 秒**、显存占用 **0.00 GiB**。
3. **跨视频合批自适应重试（`--batched-retry`）**
   - 原仓定位：`pipeline.py:14-53` 同步 `Predictor.predict` 导致自适应重试窗口逐个串行（16 视频白耗 40.74 秒、张量核心跌至 3.9%）。
   - 改造效果：通过 `asyncio.gather` + `AsyncRetryBatcher` 实现 `apredict()`，把同批多视频触发的 Pass 1 / Pass 2 重试窗口汇聚后 4 进程并行解码 + 单次 vLLM 批量推理，将重试耗时压降至 **10.1–19.7 秒（直降 52%–75%）**。
4. **vLLM 无损显存休眠切换（`--sleep-mode`）**
   - 改造效果：利用 vLLM `enable_sleep_mode=True` 全量阶段批处理（先批量跑完 9B 切分+合批重试 → `sleep(level=1)` 释放显存 → `wake_up()` 唤醒 27B 连续跑完动作描述），切换仅需 **0.88–1.48 秒**，BF16 零量化峰值显存从 **93.0 GiB 降至 68.4 GiB**（稳跑 80 GB H100/A100），且因更大批量实测速度反超同卡常驻。
5. **Blackwell 原生 FP8 可选加速（`--fp8`）**
   - 改造效果：开启 `quantization="fp8_per_tensor"` 压缩线性层权重，三合一模式峰值显存降至 **50.5 GiB**、单卡吞吐飙升至 **502 视频/小时（较热态基线提速 12.7×）**。

---

## 3. GB202（96 GB）实测表现汇总（16 个真实 Human-1M 视频）

| 配置 | 16 视频耗时 | 单视频耗时 | 吞吐量 | 显存峰值 | 较原仓热态加速 | vs V1 BF16 精度（边界 IoU / 描述重合） |
|---|---:|---:|---:|---:|---:|---:|
| **原始 `main`（HF Eager 热态）** | ~1,460 s | 91.26 s | 39 视频/时 | 62.9 GiB* | 1.0× | 基线（GR Active 16.5% · Tensor Core 3.5%） |
| **V1：vLLM BF16 同卡（默认无附加开关）** | 214.15 s | 13.38 s | 269 视频/时 | 93.0 GiB | 6.8× | 参考基准（GR Active 89.3% · Tensor Core 59.0%） |
| **仅 `--batched-retry`（BF16 同卡）** | 184.74 s | 11.55 s | 312 视频/时 | 93.1 GiB | 7.9× | **96.5% / 93.8%**（无损） |
| **仅 `--sleep-mode`（BF16 串行重试）** | 203.42 s | 12.71 s | 283 视频/时 | 68.0 GiB | 7.2× | **97.9% / 94.2%**（无损） |
| **仅 `--fp8`（同卡串行重试）** | 123.90 s | 7.74 s | 465 视频/时 | 68.7 GiB | 11.8× | 87.8% / 80.8% |
| **推荐无损：`--batched-retry --sleep-mode`** | **180.12 s** | **11.26 s** | **320 视频/时** | **68.4 GiB** | **8.1×** | **96.6% / 93.6%**（GR 90.6% · TC 65.1% 全场最高） |
| **同卡最快：`--batched-retry --fp8`** | **119.25 s** | **7.45 s** | **483 视频/时** | **69.1 GiB** | **12.2×** | 90.0% / 83.7%（免休眠切换） |
| **速度+显存双冠：`--batched-retry --sleep-mode --fp8`** | **114.84 s** | **7.18 s** | **502 视频/时** | **50.5 GiB** | **12.7×** | 87.5% / 80.5% |

*\*原始基线 62.9 GiB 是靠每条视频销毁重载 298.8 GB 模型权重换来的。*

---

## 4. 快速使用示例

```bash
# 1) 一次性离线导出合并后的 BF16 (+FP32 GDN) 权重（在原标注环境运行，支持 peft）
python captioner/batch_utils/prepare_vllm_weights.py \
  --model-cache /path/to/flora_models \
  --output-dir /path/to/flora_vllm_bf16

# 2) 在 vLLM 0.33 环境中运行（推荐默认无损方案：合批重试 + 显存休眠，68.4 GiB，80G/96G 卡均稳跑）
VLLM_USE_FLASHINFER_SAMPLER=0 python captioner/batch_utils/vllm_batch_pipeline.py \
  --input-jsonl jobs.jsonl \
  --batch-size 4 \
  --batched-retry --sleep-mode \
  --tempseg-model /path/to/flora_vllm_bf16/tempseg_merged_bf16 \
  --captioner-model /path/to/flora_vllm_bf16/captioner_bf16 \
  --out-dir ./outputs_lossless

# 3) 可选极限吞吐方案（需先完成业务精度抽检）：叠加 --fp8
VLLM_USE_FLASHINFER_SAMPLER=0 python captioner/batch_utils/vllm_batch_pipeline.py \
  --input-jsonl jobs.jsonl \
  --batch-size 4 \
  --batched-retry --sleep-mode --fp8 \
  --tempseg-model /path/to/flora_vllm_bf16/tempseg_merged_bf16 \
  --captioner-model /path/to/flora_vllm_bf16/captioner_bf16 \
  --out-dir ./outputs_fp8
```

> **部署提示：** 请将 `VLLM_CACHE_ROOT`、`TRITON_CACHE_DIR` 与 `TORCHINDUCTOR_CACHE_DIR` 指向本地高速盘（如 `/tmp`），避免多卡并发编译在 NFS 上卡死。

---

## 5. 当前遗留问题与后续待办（团队接力清单）

本分支已验证核心性能与显存收益，但在正式合入生产主干前，仍有以下 **7 项明确遗留问题** 需要团队按分工补齐：

1. **尚未合入官方默认入口（`cli.py` / `api.py`）**：
   - 现状：`vllm_batch_pipeline.py` 目前作为独立脚本与原 `captioner/infer.py` 并行共存，未接入 `DataEnginePipeline.annotate_batch()` 及 `--backend {vllm,hf}` 路由，且原 `api.py:5` 的 `_REQUEST_LOCK` 仍串行锁死并发调用。
   - 待办：将 `VllmSession` 与批处理流水线收口到 `models.py` / `api.py` / `cli.py`，保持旧单视频 CLI 100% 向后兼容。
2. **三视角机器人路径（`yam` / `dex` / `tianji`）尚未迁移**：
   - 现状：本分支当前完整支持单视角 `human` profile；三视角路径（`pipeline.py:110-139` `caption_three()` + `vendor/robot_caption_geometry.py` 内存 PNG 往返 + `preprocessing.py:43-56` `three_view_caption_inputs`）尚未接入零落盘 vLLM 批处理，且 `--instruction` 附加指令暂未在 `vllm_batch_pipeline.py` 中透传。
   - 待办：补齐三视角拼图直通内存张量与 `--profile` / `--instruction` 全参数支持。
3. **在线 `fp8_per_tensor` 存在可观测精度漂移**：
   - 现状：在线粗粒度 FP8 将吞吐拉到 483–502 视频/时，但 16 视频边界 IoU 为 87.5%–90.0%、描述词汇重合率为 80.5%–83.7%，实测偶发出现相邻动作段合并或遗漏次要动作细节。
   - 待办：默认生产坚持无损 BF16（`--batched-retry --sleep-mode`）；若要启用 FP8，需使用 NVIDIA ModelOpt 做离线分块校准（Block-FP8，排除 GDN 与视觉敏感层）并通过人工抽检门禁。
4. **`--sleep-mode` 在锁页内存受限节点上的自动降级缺失**：
   - 现状：在内存高度碎片化或内核限制单次 `cuMemHostAlloc < 4 GiB` 的宿主机节点上，vLLM `sleep(level=1)` 一次性申请 51 GiB 锁页备份会抛 `CUDA_ERROR_INVALID_VALUE`；若作业 cgroup 残留大量文件页缓存也会挤压锁页空间。
   - 待办：启动前加入锁页配额自检、`posix_fadvise(POSIX_FADV_DONTNEED)` 页缓存清理，以及受限节点自动降级为非锁页备份或同卡常驻模式。
5. **48 GB 显卡（L40S / RTX 6000 Ada）尚未做实测压测调参**：
   - 现状：三合一默认参数在 96 GB GB202 上实测峰值 **50.5 GiB**（稳跑 80 GB H100/A100 并富余近 30 GiB），略超 48 GB 约 2.5 GiB。
   - 待办：在 48 GB 卡上需要调低 `max_model_len` / `max_num_seqs` 缩小 KV 缓存并按 48 GB 重设 `gpu_memory_utilization`（约 `0.85–0.90`），并实测验证 Ada `sm_89` 的 FP8 核兼容性。
6. **双份 `batch_utils` 目录镜像与缺失自动化测试套件**：
   - 现状：上游仓库 `captioner/batch_utils/` 与 `tempseg/batch_utils/` 为字节级双份拷贝（本分支目前仅新增于 `captioner/batch_utils/`，未同步 `tempseg/batch_utils/` 与 `CODE_MANIFEST.json`），且整个仓库目前没有 `tests/` 单元测试与 CI 精度门禁。
   - 待办：新建 `tests/`（覆盖 `demux_pts`、GDN FP32 守卫、单/三视角回归及 IoU/Jaccard 门禁），并将 `captioner/` 与 `tempseg/` 共享逻辑去重收口。
7. **单机多卡数据并行 CLI 尚未封装**：
   - 现状：多卡按视频分片数据并行可接近线性扩展（4 卡约 1,280–2,000 视频/时），但目前需要用户手动按 `CUDA_VISIBLE_DEVICES` 拆分输入启动多个进程。
   - 待办：在 CLI 层补齐 `--num-gpus N` 多进程队列调度与按视频粒度断点续跑。
