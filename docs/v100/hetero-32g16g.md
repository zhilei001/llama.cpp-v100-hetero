# 32 GB + 16 GB V100 异构双卡（llama.cpp-v100 分支补丁）

**简体中文** | [English](#english)

本分支基于 [1115714829/llama.cpp-v100](https://github.com/1115714829/llama.cpp-v100) 2.0.1.1（`f17d925`），只加了让 **一张 V100-SXM2-32GB + 一张 V100-SXM2-16GB（NVLink）** 跑 Qwen3.8-27B Q8_0 + DFlash2、两路各 262144 上下文的补丁。原项目的全部功能、文档与许可（GPL-3.0）不变，用法见原项目 README。

## 为什么需要

原项目的 `-sm tensor` 按 `-ts` 一个比例切所有张量，两张卡显存不一样大时，KV 缓存和注意力会跟着 FFN 一起按比例分，16 GB 卡先满，两路 262144 放不下。

## 改了什么（3 处）

1. **按块切分比例**（`src/llama-model.cpp`）
   - `LLAMA_TS_ATTN`：全注意力层（Q/K/V/O 与它们的 KV 缓存）的切分比例；
   - `LLAMA_TS_RECR`：循环层（Gated DeltaNet 投影与状态）的切分比例；
   - 其余（FFN、输出头）仍按 `-ts`。
   - 推荐 `-ts 24,24 LLAMA_TS_ATTN=48,0 LLAMA_TS_RECR=33,15`：注意力和 KV 全在 32 GB 卡，FFN 两卡均分。不设这两个变量时行为与原版完全一致。
2. **双卡注意力协助**（`ggml/src/ggml-backend-meta.cpp`、`ggml/src/ggml-cuda/fattn-sm70-d256.cu`）
   - 原项目的“空闲卡计算 KV 尾段”只支持 6 卡（4 张各持 1 个 KV 头 + 2 张空闲）。这里推广到 2 卡：持有全部 KV 头的卡是 owner，没有注意力头的卡通过 NVLink 拉取 KV 尾段 `[s, kv_end)` 自己算，再由 owner 合并。
   - 只在预填充（每批 ≥ 256 token）且上下文 ≥ 32768 时启用，短对话和逐字生成不受影响。
3. **提示词缓存的固态盘层**（`tools/server/server-task.*`）
   - `--cache-ram` 放不下的缓存由后台线程写到 `LLAMA_PROMPT_CACHE_DISK_DIR`（上限 `LLAMA_PROMPT_CACHE_DISK_MIB`，按 `LLAMA_PROMPT_CACHE_DISK_TAG` 区分模型/参数），之后同一对话续写时读回，重启后也有效。

## 实测（2 × V100-SXM2，32 GB + 16 GB，NV6）

Qwen3.8-27B Q8_0 + DFlash2，`-c 524288 -np 2`，q4_0 KV，`-b/-ub 512`，单条 200000 token 中文长文从头预填充（不命中缓存），按服务日志逐段计速；同一台机器、同一模型文件，只换程序。

| 预填充深度 | 只有按块切分（tok/s） | + 双卡注意力协助（tok/s） | 提升 |
|---|---:|---:|---:|
| 0–16K | 1252 | 1220 | 持平 |
| 16K–32K | 1149 | 1148 | 持平 |
| 32K–64K | 920 | 1063 | +16% |
| 64K–96K | 727 | 889 | +22% |
| 96K–128K | 599 | 763 | +27% |
| 128K–160K | 509 | 675 | +33% |
| 160K–200K | 435 | 609 | +40% |
| 200K 全程平均 | 636 | 804 | +26% |

- 8K 短提示词：预填充 1281 → 1284，吐字 132 → 136 tok/s（DFlash2，波动范围内），短对话不受影响。
- 200K 之后吐字约 56.6 tok/s，两者相同。
- 16 GB 卡显存峰值 14.9 → 15.8 GB（协助工作区约 0.85 GB）。
- 正确性（温度 0，同一 200K 长文）：
  - 8 道“第 N 条的编号/敷设方式”检索题，7 道两者回答逐字相同（包括模型本身答错的题和整段思考过程）；1 道开头分叉（原版先思考后答对，协助版直接作答答错）。原版 4/8、协助版 3/8，错题来自模型本身，与协助无关。
  - 4 个问题第一个生成 token 的前 10 个候选：最高候选与其概率相同（如 -0.00359 对 -0.00359），概率低于 0.1% 的候选 logprob 相差不超过 0.33，是注意力分段合并后浮点加法顺序不同带来的误差，不是逐位一致。

## 启动示例

```bash
export LLAMA_TS_ATTN=48,0 LLAMA_TS_RECR=33,15
# 可选：提示词缓存落盘
export LLAMA_PROMPT_CACHE_DISK_DIR=/path/to/ssd/prompt-cache LLAMA_PROMPT_CACHE_DISK_MIB=36864 LLAMA_PROMPT_CACHE_DISK_TAG=q8-27b-asym
./llama-server -m Qwen3.8-27B-Q8_0.gguf --mmproj mmproj-Qwen3.8-27B-Q8_0.gguf \
  -sm tensor -ts 24,24 -c 524288 -np 2 --no-kv-unified -ngl all --fit off \
  -fa on -ctk q4_0 -ctv q4_0 -b 512 -ub 512 --cache-idle-slots --cache-ram 12288 \
  --spec-draft-model Qwen3.8-27B-DFlash2-Q4_K_M.gguf --spec-type draft-dflash \
  --spec-draft-ngl all --spec-draft-type-k q4_0 --spec-draft-type-v q4_0 --spec-draft-n-max 5 \
  --prefill-pace 90 --host 0.0.0.0 --port 8080
```

`-ts 24,24` 管 FFN；32 GB 卡在上述配置下约 29.3 GB、16 GB 卡约 14.9 GB（两路满 262144 时的峰值）。

---

## English

Patches on top of [1115714829/llama.cpp-v100](https://github.com/1115714829/llama.cpp-v100) 2.0.1.1 (`f17d925`) for **one V100-SXM2-32GB + one V100-SXM2-16GB over NVLink**, serving Qwen3.8-27B Q8_0 + DFlash2 with two 262144-token slots. Everything else, including the GPL-3.0 license, is the upstream project.

1. **Per-block split** — `LLAMA_TS_ATTN` (full-attention layers and their KV cache) and `LLAMA_TS_RECR` (Gated DeltaNet layers) override `-ts` per block; FFN and output keep `-ts`. Recommended: `-ts 24,24 LLAMA_TS_ATTN=48,0 LLAMA_TS_RECR=33,15`. Unset = upstream behaviour.
2. **Two-card attention assist** — upstream's idle-device KV-tail assist (6 cards: 4 owners with one KV head each + 2 idle) generalized to 2 cards: the card that holds every KV head is the owner, the card without attention heads pulls the KV tail `[s, kv_end)` over NVLink, attends it, and the owner merges. Prefill only (≥ 256 tokens per batch, ≥ 32768 context).
3. **SSD tier for the prompt cache** — states evicted from `--cache-ram` go to `LLAMA_PROMPT_CACHE_DISK_DIR` (cap `LLAMA_PROMPT_CACHE_DISK_MIB`, tag `LLAMA_PROMPT_CACHE_DISK_TAG`) and are read back when a request extends them, also after a restart.

Measurements: see the table above.
