# CoMEM 核心实现分析与 TokMem 集成方案草案

> 源码：`/gfs/space/private/xb/gui-agent/workspace/references/repos/comem-agent`
> 论文：Auto-Scaling Continuous Memory For GUI Agent (arXiv 2510.09038)
> 目标：把 CoMEM 的「连续记忆（24 episodic token）」集成进现有 TokMem（bank-12 procedural token）框架

---

## 0. 一句话总览

CoMEM = **检索 top-3 历史轨迹 → 用「冻结的 VLM 自身」当编码器跑出 hidden states → Q-Former(Perceiver Resampler) 把每条轨迹压成 8 个连续 embedding → 共 24 个 token 作为 prefix 拼到当前 query 前面 → 喂给另一个冻结的 VLM 生成动作**。训练只动 Q-Former(全量) + 编码器路径上的 LoRA，生成模型完全冻结，loss 是普通的 CE（不是 KL 蒸馏）。

关键架构特点（和论文宣传不完全一致的地方，已从源码核实）：
- **加载了两份 7B 模型**：`self.model`(编码器，带 LoRA) + `self.model_inf`(生成器，冻结)。显存开销大。
- **压缩与当前 query 解耦**：Q-Former 压缩历史轨迹时**完全不看**当前截图/指令，是 query-agnostic 的。
- **注入位置是最前面的 prefix**：`[24 memory token][system+user+当前截图][assistant]`。

---

## 1. 六个核心问题

### a. Compressor（Q-Former）实现
文件：`CoMEM-Agent-train/src_agent/training/qformer.py` + `qwenVL_compressor.py`

- **本质不是 BLIP-2 的 Q-Former，而是 Perceiver Resampler**（来自 open_flamingo / IP-Adapter）。一组可学习 latent query 通过 cross-attention 反复吸收输入特征。
- **输入格式**：不是原始像素，而是 **frozen VLM 对整条历史轨迹输出的 last hidden state** `[1, seq_len, hidden]`，外加 attention mask。轨迹文本按「每步一帧」拼接：`<im_start>user\n<image>{action}<im_end>` × N 步（截图 + 动作文本，多步串联）。
- **怎么生成 8 个 token**：`latents = nn.Parameter(randn(1, 8, dim))`，经 `proj_in` 后做 `depth=8` 轮 `PerceiverAttention + FFN`（残差），最后 `proj_out + norm_out` → 输出 `[1, 8, dim]`。即每条轨迹固定压成 8 个连续向量。
- **配置**（`QFormer.__init__` 默认值，对应 Qwen2.5-VL-7B）：
  `dim=3584, embedding_dim=3584, depth=8, heads=16, dim_head=224, num_queries=8, ff_mult=4, is_share=True`。
  `is_share=True` ⇒ 8 层**共享同一组权重**（循环复用），不是 8 套独立权重。
- **LoRA 加在哪**：**不加在 Q-Former 上**。Q-Former 是 `modules_to_save`（全量训练）。LoRA 加在**编码器路径**（`self.model` 这个 LLM + `self.visual` 视觉塔，`vision_lora=True`），用来微调「轨迹→hidden states」的编码。
- **参数量估算**（is_share，dim=3584）：PerceiverAttn ≈51M + FFN ≈103M + proj_in/out ≈26M ≈ **~180M 参数**（≈2.6% of 7B，比 README 的「1.2%」大，README 的 1.2% 应该只算 LoRA 那部分）。
  - 换到 **Qwen3-VL-4B（hidden=2560）**：缩放 ~`(2560/3584)²` ⇒ Q-Former ≈ **~90M 参数**。

### b. 当前 query 是否拼进 compressor？
**否，完全不拼。** `get_compress_history_and_experience()` 只处理 `experience_input_ids`（检索到的历史轨迹），当前截图+指令是另一路 `inputs_embeds`。两者唯一的交互发生在生成模型 `model_inf` 里：当前 query 的 token 通过 causal attention 回看前面 24 个 memory token。**压缩本身是 query 无关的**——同一条历史轨迹无论当前任务是什么都压成同样的 8 个 token（这正是论文 limitation「单调检索/检索漂移」的根源，也是潜在改进点）。

### c. 检索机制
文件：`CoMEM-Agent-Inference/memory/experience_memory.py` + `help_functions.py`

- **embedding 模型**：CLIP `openai/clip-vit-base-patch32`。默认只用**文本编码器**（`CLIPTextSimilarity`）；可选多模态（文本特征 ⊕ 首帧截图特征，简单 concat）。
- **相似度**：cosine（`faiss.normalize_L2` + `IndexFlatIP` 内积）。
- **检索 key**：轨迹的**任务描述文本** `"{dataset}_{domain}: {task_description}"`（多模态模式再加首帧截图）。**不是逐步检索，是 task 级检索**——一条轨迹在库里只存一个向量。
- **top-k**：`similar_num=3`（实际取 3+5=8 再去重/去自身，留前 3）。
- 库索引用 FAISS 持久化（`memory_index/text_{N}.faiss`），支持按 dataset/domain 过滤。

### d. 注入方式
文件：`qwenVL_compressor.py::get_compress_history_and_experience` + `utils.py::get_qformer_position_id`

- **位置**：序列最前端的 **prefix**。3 条轨迹各 8 token → concat 成 24，硬截断/补齐到**恰好 24**，拼在 `inputs_embeds` 最前面：`[24 mem][raw prompt+screenshot+assistant]`。
- **多条轨迹拼接方式**：直接 concat（`torch.cat(dim=1)`），无分隔符、无分段标记。
- **position id**：24 个 mem token 给 `0..23`（3 个 rope 维度同值），raw 部分整体平移到 24 之后。
- **loss 对齐**：CE 计算前 `logits = logits[:, 24:, :]` 砍掉前 24 个 prefix 位置，只在 assistant 动作 token 上算 loss。

### e. 训练流程
文件：`train.py` + `scripts/finetune_lora_vision_test.sh` + `data.py`

- **loss**：普通 `CrossEntropyLoss`（next-token，只在 gold 动作 token 上）。**不是 KL 蒸馏**。
- **可训练 / 冻结**：
  | 模块 | 状态 |
  |---|---|
  | `knowledge_processor`(Q-Former) | ✅ 全量训练 (`modules_to_save`) |
  | `self.model`(编码器 LLM) | 冻结 + LoRA (r=16, α=32) |
  | `self.visual`(视觉塔) | 冻结 + vision LoRA |
  | `lm_head` / `embed_tokens` | 冻结，无 LoRA |
  | `self.model_inf`(生成器) | ❌ 完全冻结 |
- **超参**：lr=5e-5, cosine, warmup=0.03, epochs=1, global batch=32, bf16, grad ckpt, deepspeed zero3, 4×GPU。
- **样本量**：论文/STUDY_GUIDE 说 ~**1500 条高质量轨迹**，每个 step 配 top-3 检索记忆；数据过滤到 `mind2web_train + expand_memory`，跑 1 epoch。单卡 H100 约 20h。
- **训练数据格式**（`data.py::SupervisedDataset`，逐 step 样本）：
  ```
  { messages: [system, user(当前截图+指令)],
    response: "gold 动作 JSON",
    similar_trajectories: [ {actions:[...], images:[base64...]}, ×3 ] }
  ```
  不足 3 条用最后一条补齐。

### f. 轨迹库
文件：`prepare_training_data_onfly.py` + HF dataset `CoMEM-agent-memory-trajectories`

- **存储结构**：`training_data/{dataset}/{domain}/{model}/{test}/success/*.jsonl`，每个 jsonl = 一条轨迹：
  `{ task_description, total_rounds, rounds:[ {messages(含 base64 png), response(动作)} ] }`。
- **过滤**：`3 ≤ total_rounds < 15`、任务非空、按任务去重、只用 `qwen2.5-vl-32b` 跑出来的成功轨迹。
- **领域**：**纯 Web 轨迹**（Mind2Web / MMInA / expand_memory 的购物/百科等），动作空间是 web 的 `click/type/scroll/stop`（基于 SOM 元素 ID）。共 188,451 条。
- **与现有 AC 数据兼容性**：**格式不直接兼容，需要重建轨迹库**。
  - 你们 AC 数据（`os_genesis_ac_training_data.jsonl`，23,924 条）格式是 `{id, image, conversations:[human, gpt]}`，单条是**单步** sharegpt 格式；动作空间是 Android Control 的 `open_app / click(x,y) / type / scroll / navigate...`（坐标制，非 SOM ID）。
  - Q-Former 本身**数据无关**（只压 VLM 的 hidden states），所以 mobile 完全能用——但需要：① 把 AC 单步数据按 episode_id 重新聚合成「整条轨迹」；② 建 CLIP 文本索引（用高层指令做 key）；③ 给每个训练 step 挂 top-3 检索结果。

---

## 2. 环境兼容性

### 依赖
- CoMEM 关键 pin：`transformers==4.49.0`、`torch==2.7.1`、`flash_attn==2.3.3`、`faiss-cpu`、`clip`、`qwen_vl_utils`、`peft`、`deepspeed`、`streaming(MDSWriter)`。
- 新增（相对你们 TokMem 环境）：**faiss-cpu、clip、Perceiver Q-Former 代码、streaming**。检索那套很轻。

### Qwen2.5-VL-7B → Qwen3-VL-4B 的差异（**最大移植成本**）
| 维度 | Qwen2.5-VL-7B | Qwen3-VL-4B |
|---|---|---|
| `model_type` | `qwen2_5_vl` | `qwen3_vl` |
| hidden_size | 3584 | **2560** |
| transformers | 4.49.0 | 需 4.57+（架构不同） |
| 架构差异 | 标准 mrope | DeepStack 视觉特征、rope/视觉 merge 细节不同 |

- **Q-Former 不依赖特定 VLM**：它只吃 `[seq,hidden]` 的 hidden states，把 `dim/embedding_dim` 从 3584 改成 **2560** 即可，是独立模块。
- **但 `Qwen2_5_VLForConditionalGeneration_new` 强依赖 Qwen2.5 架构**：它子类化了 `Qwen2_5_VLForConditionalGeneration` 并**重写了 `get_rope_index` / `forward` / `prepare_inputs_for_generation`**。移植到 Qwen3-VL 必须改成子类化 `Qwen3VLForConditionalGeneration`，并适配 Qwen3 的 rope 与视觉注入逻辑。**这是集成里最重的工程量**。
- transformers 版本冲突：CoMEM 锁 4.49（不支持 qwen3_vl），你们 TokMem 用的版本支持 Qwen3-VL。**统一到支持 Qwen3-VL 的 transformers**，在其之上重写 compressor。

---

## 3. 集成方案草案

### 目标推理 pipeline
```
当前指令 + 当前截图
   │
   ├─(CLIP 文本/多模态)→ FAISS 检索 top-3 AC 历史轨迹
   │        └→ frozen Qwen3-VL-4B 编码每条轨迹 → hidden states
   │              └→ Q-Former(dim=2560) → 每条 8 token → 共 24 episodic token
   │
   ├─ bank-12 procedural token（你们现有 TokMem，保持不变）
   │
   └→ 拼成 prefix: [24 episodic][12 bank procedural][system+user+截图]
         → frozen Qwen3-VL-4B(model_inf) → 动作
```
> 即 **36 个 memory token**（24 episodic 来自 CoMEM + 12 procedural 来自 bank-12）。两类记忆正交：episodic=「具体相似任务怎么做的」，procedural=「角色/动作的抽象模式」。

### 需要改/写的部分
| 模块 | 动作 | 复用来源 |
|---|---|---|
| `scripts/qformer.py` | 新建，dim/embedding_dim=2560 | 直接抄 CoMEM `qformer.py` |
| `scripts/comem_compressor.py` | 子类化 `Qwen3VLForConditionalGeneration`，重写 forward 注入 24+12 prefix、`get_rope_index`、loss 砍 36 prefix | 改写 CoMEM `qwenVL_compressor.py`（rope 适配是重点） |
| `scripts/retrieval.py` | CLIP 索引 + FAISS top-3，key=AC 高层指令 | 抄 `experience_memory.py` + `help_functions.py` |
| AC 轨迹库构建 | 把 23,924 条单步 AC 数据按 episode 聚合成轨迹 jsonl + 建索引 | 新写（用 `data_utils.py` 的 episode 解析） |
| 训练数据 | 每个 AC step 挂 top-3 检索轨迹（仿 `data.py` 的 messages/response/similar_trajectories） | 改写 `prepare_training_data_onfly.py` |
| `scripts/train.py` | 加 `--mode comem`：Q-Former 全量 + 编码器 LoRA，model_inf 冻结，CE loss | 融合 CoMEM `train.py` 逻辑 |
| bank-12 融合 | 把现有 bank-12 token embedding 接到 prefix 的 24~35 位 | 你们现有 TokMem 代码 |

### 参数量与显存预估（Qwen3-VL-4B）
- **额外可训练参数**：Q-Former ≈ **~90M**（全量）+ 编码器 LoRA(r=16) ≈ ~10–20M + bank-12 token ≈ 33K。总计 **~100–110M 可训练**（≈ 2.5% of 4B）。
- **显存（关键风险）**：CoMEM 把骨干**加载两份**（编码器 + 生成器）。
  - 朴素照搬：2 × 4B(bf16) ≈ **~16GB 权重** + Q-Former + 激活 + 训练态(优化器/梯度/grad-ckpt)。单卡训练建议 **≥ 1× H800/80G**；推理 ~20–24GB。
  - **优化建议**：编码器和生成器其实可**共享同一份骨干权重**（CoMEM 为简化才分两份），共享后权重降到 ~8GB，是首选优化。
- **上下文成本**：每条任务固定 +36 token prefix（vs 文本记忆动辄上千 token），这正是 CoMEM 的核心卖点。

### 落地顺序建议
1. 先在 **Qwen2.5-VL-7B 原版**上把 CoMEM 跑通（验证检索→压缩→注入链路），用它的预训练 ckpt sanity check。
2. 把 Q-Former 改 dim=2560，compressor 改成 Qwen3-VL 子类，**先冻结只测前向**（注入 24 随机/真实 token 不报错、动作能生成）。
3. 用 AC 数据建轨迹库 + 检索，构造训练样本。
4. 训练 `--mode comem`（先不加 bank-12，纯 24 episodic），对齐 AC-HL/AC-LL/Odyssey 指标。
5. 再融合 bank-12，做 24-only vs 12-only vs 24+36 的 ablation。

### 主要风险点
- **Qwen3-VL 的 rope/DeepStack 适配**：CoMEM 的 `get_rope_index` 是 Qwen2.5 专用，移植需吃透 Qwen3-VL modeling 源码。
- **双骨干显存**：务必先做权重共享优化。
- **检索 query-agnostic**：mobile UI 比 web 更同质，CLIP 文本检索可能区分度不够（论文已列为 limitation）→ 后续可换 mobile 截图多模态检索或 step 级检索。
- **动作空间/坐标**：AC 是坐标制，历史轨迹里的坐标对「当前不同分辨率截图」未必有迁移价值，需观察压缩 token 是否真带来增益。
