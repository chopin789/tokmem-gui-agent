# KEY_FILES

标注：**[项目]** = 本项目代码，可改；**[upstream]** = OS-Genesis 等外部 vendor，只读。

## 训练脚本（src/）
- `src/train_noadapt.py` — TokMem NoAdapt：冻结 backbone，仅训 mem bank。2 epoch / lr=5e-3 / bs=1 / grad_accum=4。**[项目]**
- `src/train_adapt_phase1.py` — Adapt Phase 1：mem + LoRA(q,v) 联合训练。1 epoch / mem_lr=5e-3 / lora_lr=1e-4。**[项目]**
- `src/train_adapt_phase2.py` — Adapt Phase 2：merge LoRA → 冻结 backbone → 只训 mem。2 epoch / lr=5e-3。**[项目]**
- `src/train_lora_only.py` — LoRA-only baseline：去 mem token prefix（`strip_mem_prefix=True`），与 Phase 1 同 LoRA config。1 epoch / lr=1e-4 / bs=1 / grad_accum=4。**[项目]**
- `src/train_full_sft.py` — Qwen3-VL-4B Full SFT：2 epoch / lr=2e-5 / bs=1 / grad_accum=8 / bf16 / grad_ckpt。**[项目]**
- `src/tokmem_model.py` — TokMemModel，coupled mode（embed 与 lm_head 共享同一 `nn.Parameter`），monkey-patch backbone embed/lm_head。**[项目]**
- `src/tokmem_lora_model.py` — Phase 1 用，TokMem + LoRA 联合包装。**[项目]**
- `src/model_utils.py` — `get_vlm_class` / `locate_text_embed_tokens` / `locate_lm_head` / `get_text_hidden_size`，统一抽象 Qwen2VL/Qwen3VL 路径差异。**[项目]**

## 预处理 / 数据（src/）
- `src/preprocess_tokmem.py` — 原始 jsonl 过滤 answer + 在 assistant 开头插 `<MEM_X>` + 加 raw_uid。输出 `outputs/preprocessed/train_ac_tokmem.jsonl`。**[项目]**
- `src/build_trajectories.py` — 9,656 trajectory 分组（999 real + 7,159 stateless + 1,498 orphan），含一轮 history-rescue。输出 `outputs/preprocessed/trajectories.json`。**[项目]**
- `src/data_loader.py` — `OSGenesisDataset` + `TrajectoryOrderedSampler`；prefix-based loss mask（user 段 -100，assistant 段保留）。**[项目]**
- `src/save_checkpoint.py` — mem_bank `.pt` → 标准 HF ckpt；支持 `--phase1-lora-dir` 重做 LoRA merge；自动处理 `tie_word_embeddings`。**[项目]**

## 推理 / 评测（src/eval/）
- `src/eval/inference.py` — soft / oracle 推理，支持 `--shard N/M` 多 GPU 分片；按 `model_utils.get_vlm_class()` 自动选类；oracle 模式同步追加 `mm_token_type_ids`。**[项目]**
- `src/eval/strip_mem_token.py` — 合并 shard，去 mem prefix，并执行 `sanitize_pred`：处理非 dict JSON、scroll 幻觉字段、必需字段缺失，按 GT 顺序排序。**[项目]**
- `src/eval/run_eval.py` — subprocess 调用 `ac_eval.py`（cwd=evaluation/），写 `summary.json`。**[项目]**
- `src/eval/trajectory_sr.py` — 按 episode_id 聚合，复刻 ac_eval 判定逻辑算 trajectory SR。**[项目]**
- `src/eval/conditional_analysis.py` — routing accuracy / conditional delta / 混淆矩阵；`GT_TYPE_ALIAS = {"input_text": "type"}`。**[项目]**

## 失败 / 机制分析（src/eval/）
- `src/eval/failure_mode_analysis.py` — Base / NoAdapt / LoRA-only × HL/LL 失败模式分桶，含 per-sample transition 矩阵与 6 项预期断言。bucket：correct / parse_fail / action_type_wrong / coord_imprecise / coord_far / arg_wrong。**[项目]**
- `src/eval/bad_case_analysis.py` — LoRA-only 与 Adapt 的逐样本 diff（HL/LL），输出 `outputs/eval/bad_case_analysis.txt` / `_v2.txt`。**[项目]**
- `src/eval/compile_v1_v2_tables.py` — v1/v2 layout 全表与 routing accuracy 对比。**[项目]**
- `src/eval/dump_training_layout.py` — dump 训练样本的 chat template / token id 布局。**[项目]**

## Probes / Smoke
- `src/smoke_test.py` — 7 项验证（模型加载 / embed 路径 / loss mask / grad / VRAM / generation / chat template）。**[项目]**
- `src/probe_qwen3vl.py` — Qwen3-VL-4B 探测脚本。**[项目]**
- `src/probe_lora_targets.py` — LoRA target module 名称匹配探测。**[项目]**

## Upstream / 数据集（只读）
- `OS-Genesis-main/evaluation/android_control/ac_eval.py` — 官方 step SR / type SR 打分。**[upstream] 不改**。
- `OS-Genesis-main/evaluation/eval_json_files/ac_high_processing.jsonl` — 7,708 行 HL prompt。**[upstream]**
- `OS-Genesis-main/evaluation/eval_json_files/ac_low_processing.jsonl` — 7,708 行 LL prompt。**[upstream]**
- `OS-Genesis-main/evaluation/eval_json_files/android_control_test_data.jsonl` — GT。**[upstream]**
- `OS-Genesis-main/evaluation/eval_json_files/android_control_test_subsplits.json` — subsplit 索引。**[upstream]**
- `os_genesis_ac_training_data.jsonl` — 23,924 行 OS-Genesis 合成训练数据。**[upstream]**
- `os_genesis_mobile_screenshots/` — 16,007 PNG（UUID 命名）。**[upstream]**
- `OS-Genesis-main/evaluation/android_control/android_control/screenshots/` — AC 测试截图 symlinks。**[upstream]**

## Backbone（只读）
- `/gfs/space/private/xb/gui-agent/workspace/models/Qwen3-VL-4B-Instruct` — 主 backbone。**[vendor] 只读**。
- `/gfs/space/private/xb/gui-agent/workspace/models/Qwen2-VL-7B-Instruct` — Phase B 实验用。**[vendor] 只读**。

## LoRA / TokMem 配置点
- LoRA target / hyperparams：`src/train_lora_only.py:58-65`、`src/train_adapt_phase1.py`（`r=8, alpha=16, target=["q_proj","v_proj"], task_type="CAUSAL_LM"`）。
- mem_bank 形状与初始化：`src/tokmem_model.py`（coupled, `nn.Parameter[7, hidden_size]`，L2 median rescaling 初始化）。

## Eval 输出目录（outputs/eval/）
- `base_qwen3vl/` — Qwen3-VL-4B Base zero-shot。
- `noadapt_qwen3vl/` — TokMem NoAdapt（v1 layout）。
- `adapt_phase2_qwen3vl/` — TokMem Adapt Phase 2 final（v1 layout）。
- `lora_only_qwen3vl/` — LoRA-only baseline。
- `full_sft_qwen3vl/` — Full SFT。
- `noadapt_qwen3vl_v2/` / `adapt_phase2_qwen3vl_v2/` — v2 layout 实验（mem-after-thought），全面劣于 v1，**保留作为否决证据**。
- 子结构：每个 run 下 `<level>_<mode>/{predictions.jsonl, summary.json, trajectory_sr.json, conditional.json}`，其中 `<level> ∈ {hl, ll}`、`<mode> ∈ {soft, oracle}`。
- `bad_case_analysis.txt` / `bad_case_analysis_v2.txt` — `bad_case_analysis.py` 输出。
- `v1_v2_comparison.md` / `v2_layout_final_summary.md` — v1/v2 对比报告。
- `training_sample_layout.txt` — chat template + token id dump。
- `final_qwen3vl_summary*.md` / `final_qwen3vl_raw.json` — Qwen3-VL-4B 最终汇总。

## Checkpoints（outputs/ckpts/）
- `noadapt_qwen3vl_hf/` — NoAdapt 标准 HF ckpt。**[项目]**
- `adapt_phase2_qwen3vl_hf/` — Adapt Phase 2 标准 HF ckpt（LoRA 已合）。**[项目]**
- `full_sft_qwen3vl/final/` — Full SFT。**[项目]**
- `lora_only_qwen3vl/` — LoRA-only merged ckpt。**[项目]**
- `noadapt_qwen3vl/mem_bank_final.pt` / `adapt_phase2_qwen3vl/mem_bank_final.pt` — raw mem banks（≈50 KB）。**[项目]**
- `adapt_phase1_qwen3vl/adapter_model.safetensors` — Phase 1 LoRA adapter（11.8 MB）。**[项目]**

## 入口 handoff
- `HANDOFF.md` — 项目 README / 全局 handoff（本 docs/ 之外的总览）。**[项目]**
- `docs/PROJECT_STATE.md` / `docs/DECISIONS.md` / `docs/KEY_FILES.md` — 本套交接文档。**[项目]**

## 环境
- Python：`/gfs/space/private/xb/miniconda3/envs/tokmem_env/bin/python`（transformers 5.5.0 / torch 2.5.1+cu121 / peft 0.18.1）。**[只读]**
