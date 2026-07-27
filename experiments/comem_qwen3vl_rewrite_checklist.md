# CoMEM (Qwen2.5-VL / tf4.49) → Qwen3-VL-4B (tf5.5.0) 改写清单

> 源：`CoMEM-Agent/CoMEM-Agent-train/src_agent/training/{qwenVL_compressor,qwenVL_inference,qformer,train,data}.py`
> 目标 API：`transformers==5.5.0` `transformers/models/qwen3_vl/modeling_qwen3_vl.py`
> Backbone：`/gfs/space/private/xb/gui-agent/workspace/models/Qwen3-VL-4B-Instruct`（text hidden=2560）

## 0. 结构性差异（最关键）

| 维度 | Qwen2.5-VL（CoMEM 依赖） | Qwen3-VL-4B（tf5.5.0） |
|---|---|---|
| 顶层类 | `Qwen2_5_VLForConditionalGeneration`：`self.model`(decoder)+`self.visual`+`self.lm_head` 同级 | `Qwen3VLForConditionalGeneration`：`self.model`=**`Qwen3VLModel`**（内含 `.visual`+`.language_model`）+`self.lm_head` |
| 取 hidden states | `outputs.hidden_states[-1]`（需 output_hidden_states） | `Qwen3VLModel(...).last_hidden_state` 直接给 |
| rope 接口 | `get_rope_index(input_ids, image_grid_thw, video_grid_thw, second_per_grid_ts, attention_mask)`，靠 `vision_start_token_id` 切分 | `get_rope_index(input_ids, **mm_token_type_ids**, image_grid_thw=, video_grid_thw=, attention_mask=)`，靠 `mm_token_type_ids`(text0/img1/vid2) groupby |
| 视觉注入 | 一次 `masked_scatter` 把 image_embeds 填进 image_token 位 | `masked_scatter` **＋ DeepStack**：`get_image_features` 返回 `pooler_output`(list)+`deepstack_features`，后者在 language_model 前几层经 `visual_pos_masks`+`deepstack_visual_embeds` 注入 |
| position_ids 形状 | (3,B,L) | (3,B,L) mrope 或 (4,B,L)=text+mrope；text_model 两种都吃 |
| 生成 position | 自写 rope_deltas 逻辑 | `compute_3d_position_ids` / `_prepare_position_ids_for_generation`(4 行) |
| processor 输出 | input_ids/attention_mask/pixel_values/image_grid_thw | **额外 `mm_token_type_ids`**（rope 必需） |

## 1. 逐项改写点

1. **import / 子类化**：不再 `from qformer import QFormer` + subclass `Qwen2_5_VL...`。改为持有官方 `Qwen3VLForConditionalGeneration`，按需调用其子模块（`.model`=Qwen3VLModel，`.model.language_model`，`.lm_head`，`.model.get_image_features/get_placeholder_mask/get_rope_index`）。**不重写整个 forward**，只在 language_model 之前插 prefix。

2. **编码器（轨迹→hidden）**：CoMEM 的 `_process_and_compress_inputs`（手动 embed_tokens+visual+get_rope_index+self.model）整段删除，替换为一行
   `hs = qwen3vl_model(input_ids, attention_mask, pixel_values, image_grid_thw, mm_token_type_ids).last_hidden_state`。
   DeepStack 在这条路径里官方 forward 已自动处理，无需关心。

3. **Q-Former**：`qformer.py` 直接复用（Perceiver Resampler 与 VLM 无关）。仅把默认 `dim=3584→2560`、`embedding_dim=3584→2560`。`num_queries=8` 不变。

4. **prefix 注入（生成路径）**：CoMEM 的 `get_compress_history_and_experience`+`get_qformer_position_id` 逻辑保留思路，但要在 **language_model 之前**注入并维护 DeepStack 三件套：
   - `inputs_embeds = cat([mem(1,n,2560), query_embeds], dim=1)`
   - `attention_mask = cat([ones(B,n), q_attn], dim=1)`
   - `visual_pos_masks = cat([zeros(B,n,bool), vpm], dim=1)`（mem 不是视觉 token）
   - `position_ids`：mem 取 `0..n-1`（3 行同值），raw = `get_rope_index(...) + n`，cat 成 (3,B,n+L)
   - `deepstack_visual_embeds` 不变（按 mask 索引，前缀 n 个 False 不影响计数）
   - n=24（3×8，超截断、不足复制补齐，同 CoMEM）

5. **loss**：CE，砍掉前 n 个 prefix 位再 shift：`logits=logits[:,n:,:]`→shift→`CrossEntropyLoss`。（不用官方 `self.loss_function`，需手控 prefix 偏移。）

6. **维度 3584→2560**：Q-Former dim/embedding_dim；lm_head in_features=`config.text_config.hidden_size`（官方已是 2560，复用 `self.lm_head` 即可，不自建）。

7. **attn 实现**：`attn_implementation="flash_attention_2"` → `"sdpa"`（env 无 flash_attn）。

8. **双 backbone → 单 backbone 共享**：CoMEM `self.model`(编码,LoRA)+`self.model_inf`(生成,冻结) 两份 7B。改为**一份** Qwen3-VL-4B + 一个 LoRA adapter：
   - 编码：adapter **ON**（默认）→ 等价 CoMEM 带 LoRA 的编码器。
   - 生成：`with peft_model.disable_adapter():` → adapter **OFF**，等价 CoMEM 冻结的 model_inf。
   - 显存：16GB→~8GB。语义与 CoMEM 一致（生成走 base，梯度仍可穿过冻结层回传到 Q-Former / 编码 LoRA）。

9. **LoRA 配置**：CoMEM `vision_lora=True`+全模块扫描+namespan exclude。按用户要求简化为 `target_modules=['q_proj','v_proj']`（仅文本注意力），r=16/α=32/dropout=0.05，`task_type=CAUSAL_LM`。Q-Former 作为独立 `nn.Module` 全量可训（不进 peft）。

10. **cache / generation**：Qwen3 的增量 mrope（`_prepare_position_ids_for_generation` 4 行 + rope_deltas）较复杂。**sanity 阶段用无 KV-cache 的贪心循环**（每步重算整段 forward，重建 mm_token_type_ids/attention_mask），规避增量 rope，O(n²) 但对 ~64 token 动作足够。生产可换官方 generate + cache。

11. **数据格式**：CoMEM web 轨迹（messages/response/similar_trajectories，base64）→ AC 单步 sharegpt `{id,image,conversations:[human,gpt]}`。轨迹库按 **high-level instruction 聚合**（7,329 个 instruction / 23,924 step）。检索 key = instruction 文本。

12. **检索后端**：CoMEM `faiss-cpu`（env 缺）。实现 `faiss IndexFlatIP` 优先、**numpy 归一化内积 fallback**（语义等价），CLIP = `transformers.CLIPModel`（非 openai clip 包）。

## 3. 实现产物与 sanity 结果（2026-06-16，tokmem_env，1×H800）

新增文件（`scripts/`）：
- `qformer.py` — Perceiver Resampler，dim=2560，**91.8M** 参数（验证 forward→(1,8,2560)）
- `comem_encoder.py` — `CoMEMEncoder`：共享 Qwen3-VL-4B + LoRA(q/v) + Q-Former；`encode_trajectory()`
- `retrieval.py` — `CLIPTextEncoder`(force safetensors) + `TrajectoryRetriever`(faiss/numpy 双后端)
- `build_trajectory_db.py` — AC 单步→按 instruction 聚合轨迹 + CLIP 索引
- `comem_train.py` — `CoMEMModel`(24-token prefix 注入 + DeepStack-aware 生成 + CE loss) + 训练入口
- `sanity_check_comem.py` — 端到端自检

Sanity（全部 PASS，未跑训练）：
1. 编码器加载：可训练 **97.7M** = Q-Former 91.8M + LoRA 5.9M（≈2.5% of 4B）
2. `encode_trajectory` → (1,8,2560) bf16，finite ✅
3. `forward`：query L=709 → logits (1,**733**,151936)，loss=2.80 finite ✅
4. `backward`：梯度到达 Q-Former 与 LoRA ✅
5. `generate`：输出**正确读到当前截图**（"home screen… Tasks app not visible… open Tasks app"，与任务一致），但因 base 模型未训 AC 格式，输出是自然语言而非 `action:{}` JSON（属预期，需训练）
6. 轨迹库：23,924 单步 → **818** 条多步轨迹（mean 5.36 步）
7. CLIP 检索语义正确（contact→Contacts、alarm→闹钟、calendar→日历）

显存教训：移动端截图 1080×2400 默认 ~2500 vision token/张 → OOM；`configure_image_budget(max_pixels=200704)` 后单卡 H800 跑通。

遗留/生产化 TODO：
- 生成用的是无 KV-cache 贪心（O(n²)，仅 sanity）；生产需接官方 `generate`+cache+增量 mrope。
- 轨迹 step 顺序用 Action-history 长度近似（AC 数据无显式 step id）。
- 训练前需 `pip install faiss-cpu`（可选，已有 numpy fallback）。
- 融合 bank-12 procedural token（24 episodic + 12 → 36 prefix）尚未接入。

## 2. 不需要改 / 直接复用
- `qformer.py` 全文（只改默认维度）。
- 24-token prefix 截断/补齐策略、loss 砍 prefix 的思路。
- `scripts/data_utils.py` 的 `read_jsonl/parse_record/extract_action_json/build_user_content/BACKBONE_PATH`。
