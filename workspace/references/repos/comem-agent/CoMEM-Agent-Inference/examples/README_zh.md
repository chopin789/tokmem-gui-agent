# 示例脚本说明

本目录提供用于运行基线评测的示例脚本。

## 快速开始

给脚本添加可执行权限：

```bash
chmod +x *.sh
```

## 可用示例

### MMInA 评测

**Shopping 域：**

```bash
./run_mmina_shopping.sh
```

使用 Qwen2.5-VL 在 200 个 shopping 任务上评测 Agent。

**Wikipedia 域：**

```bash
./run_mmina_wikipedia.sh
```

使用 Qwen2.5-VL 在 308 个 Wikipedia 问答任务上评测。

### Mind2Web 评测

```bash
./run_mind2web.sh
```

使用 UI-TARS 在 `test_domain_Info` 上运行 Mind2Web 基准评测。

### WebVoyager 评测

```bash
./run_webvoyager.sh
```

在 WebVoyager 测试集上评测（示例为 GPT-4o）。

### 记忆增强评测

**文本记忆（Baseline）：**

```bash
./run_with_text_memory.sh
```

使用传统文本检索记忆进行评测。

**连续记忆（CoMEM）：**

```bash
./run_with_continuous_memory.sh
```

使用 CoMEM 连续记忆方案进行评测。

## 自定义运行

你可以修改示例脚本，也可以直接调用主脚本：

```bash
../run_baseline.sh \
    --eval_type mmina \
    --domain wikipedia \
    --model gemini \
    --max_steps 15 \
    --use_memory text
```

更多参数请查看：

```bash
../run_baseline.sh --help
```

## 支持配置

### 评测类型与域

**mmina：**
- `shopping`（200 个任务）
- `wikipedia`（308 个任务）
- `normal`（176 个任务）
- `multi567`（180 个任务）
- `compare`（100 个任务）
- `multipro`（86 个任务）

**mind2web：**
- `test_website`
- `test_domain_Info`
- `test_domain_Service`

**webvoyager：**
- `test`
- `Allrecipes`、`Amazon`、`Apple`、`ArXiv`
- `Booking`、`GitHub`、`Google_Map`、`Google_Search`
- `Google_Flights`、`ESPN`、`Huggingface`
- `BBC_News`、`Wolfram_Alpha`

### 支持模型

**开源模型：**
- `qwen2.5-vl` - Qwen 2.5 Vision-Language 7B
- `qwen2-vl` - Qwen 2 Vision-Language 7B
- `qwen2.5-vl-32b` - Qwen 2.5 VL 32B（需要更多显存）
- `ui-tars` - ByteDance UI-TARS 7B
- `cogagent` - CogAgent 9B
- `websight` - WebSight 7B

**商业 API（通过 OpenRouter）：**
- `gemini` - Google Gemini 2.5 Pro
- `claude` - Anthropic Claude Sonnet 4
- `gpt-4o` - OpenAI GPT-4o

**CoMEM 模型：**
- `agent-qformer`
- Qwen2.5-VL + Continuous Memory（`WenyiWU0111/lora_qformer_test_V4-700_merged`）
- UI-TARS-V1.5-7B + Continuous Memory（`WenyiWU0111/lora_qformer_uitars_test_V1-400_merged`）

提示：商业模型需要配置对应 API Key（环境变量或 OpenRouter）。

## 记忆类型

### 文本记忆

通过将轨迹转为文本 token 的方式进行记忆检索：

```bash
--use_memory
```

优点：
- 实现简单
- 可读性好

缺点：
- 轨迹越长，上下文越长
- 容易丢失视觉细节（控件位置、尺寸）
- 长提示下性能可能下降

### 连续记忆（CoMEM）

将轨迹编码为定长连续向量：

```bash
--use_continuous_memory
```

优点：
- **固定记忆大小**（每条轨迹固定为 8 个 embedding）
- **保留视觉信息**（位置、尺寸等细粒度信息）
- **可扩展性更好**（更多记忆通常带来更好效果）
- **参数高效**（仅微调约 1.2% 参数）

## 添加新模型

添加新模型的步骤：

1. 编辑 `agent/llm_config.py`
2. 找到 `create_direct_vllm_model` 函数
3. 在 `model_name_map` 和 `model_server_map` 中新增映射：

```python
model_name_map = {
    'your-model': 'HuggingFace/model-name',
    ...
}

model_server_map = {
    'your-model': 'http://localhost:PORT/v1',
    ...
}
```

4. 启动对应 vLLM 服务：

```bash
python -m vllm.entrypoints.openai.api_server \
    --model HuggingFace/model-name \
    --port PORT
```

5. 为新模型增加一个示例脚本。

## 自训练记忆模型

如果你想训练自己的连续记忆模型，请参考：

- CoMEM 训练仓库：
  [CoMEM Training](https://github.com/WenyiWU0111/CoMEM)

训练流程简述：
- 仅微调 Q-Former（约 1.2% 参数，LoRA）
- 使用约 1,500 样本训练
- 将轨迹编码为 8 个连续 embedding
- 基座 VLM 保持冻结
