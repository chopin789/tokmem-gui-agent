# CoMEM-Agent 环境配置与实验指南

## 项目概览

CoMEM-Agent 是一个**记忆增强的 GUI Agent**。它把过去成功完成 GUI 任务的轨迹（截图 + 动作序列）压缩成紧凑的连续向量（每条轨迹 → 8 个 token），推理时检索相关记忆注入模型，让 7B 开源模型达到 GPT-4o 级别的网页操作能力。

---

## 目录结构

```
/gfs/space/private/xb/gui-agent/workspace/references/repos/comem-agent/
├── CoMEM-Agent-Inference/          # 推理代码（你主要工作的目录）
│   ├── run.py                      # 主入口
│   ├── run.sh                      # 启动实验脚本
│   ├── run_baseline.sh             # baseline 评估脚本
│   ├── agent/                      # Agent 逻辑（ReAct 推理 + tool calling）
│   │   ├── llm_config.py           # 模型配置（端口、路径映射）⚠️ 已修改
│   │   └── agent.py                # Agent 核心逻辑
│   ├── memory/                     # 记忆模块（Q-Former 编码 + FAISS 检索）
│   │   ├── experience_memory.py    # 记忆编码与检索
│   │   └── help_functions.py       # 工具函数
│   ├── browser_env/                # Playwright 浏览器环境封装
│   ├── actions/                    # GUI 动作定义（CLICK, TYPE, SCROLL 等）
│   ├── tools/                      # 工具调用（SOM 标注、页面分析等）
│   ├── config/                     # 参数解析
│   │   └── argument_parser.py      # 所有命令行参数定义
│   ├── mmina/                      # MMInA 测试数据（从 mmina_data 拷贝）
│   │   ├── shopping/               # 200 tasks（需要 OneStopMarket 服务器）
│   │   ├── wikipedia/              # 308 tasks（用 Kiwix 离线 Wikipedia）
│   │   ├── normal/                 # 176 tasks
│   │   ├── compare/                # 100 tasks
│   │   ├── multi567/               # 180 tasks
│   │   └── multipro/               # 86 tasks
│   ├── MMInA_evaluation/           # MMInA 评估逻辑
│   ├── Mind2Web_evaluation/        # Mind2Web 评估逻辑
│   ├── webvoyager_evaluation/      # WebVoyager 评估逻辑
│   ├── data_preparation/           # 数据预处理与记忆索引构建
│   ├── utils/                      # 工具函数
│   ├── examples/                   # 示例脚本
│   └── results/                    # 实验结果输出
│
├── CoMEM-Agent-train/              # 训练代码（记忆编码器训练 + 数据飞轮）
│
├── models/                         # 模型文件
│   ├── qwen2.5-vl-7b/             # Qwen2.5-VL-7B-Instruct（主模型）
│   ├── ui-tars-7b/                # UI-TARS-1.5-7B（grounding 兜底模型）
│   ├── comem-qwen7b/              # CoMEM checkpoint（Q-Former + LoRA 合并后）
│   ├── vllm_qwen2.5-vl-7b.sh     # Qwen vLLM 启动脚本
│   └── vllm_ui-tars-7b.sh        # UI-TARS vLLM 启动脚本
│
├── playwright-browsers/            # Chromium headless shell
├── comem/                          # Python 虚拟环境（项目依赖）
└── requirements.txt                # 原始依赖列表
```

---

## 环境说明

### 三个运行环境

| 环境 | Python | 用途 | 激活方式 |
|------|--------|------|---------|
| **infer** | 3.10 | vLLM 模型服务 (torch 2.10.0 + vllm 0.17.1) | `source /gfs/space/private/xb/infer/.venv/bin/activate` |
| **comem** | 3.10 | 项目推理代码 (beartype, playwright, faiss 等) | `source /gfs/space/private/xb/gui-agent/workspace/references/repos/comem-agent/comem/bin/activate` |
| 系统 Python | 3.10 | apt 装系统库、通用工具 | 无需激活 |

### 端口映射

| 服务 | 端口 | 模型 | GPU |
|------|------|------|-----|
| 主模型 (Qwen2.5-VL-7B) | 8008 | Qwen/Qwen2.5-VL-7B-Instruct | GPU 0 |
| Grounding 模型 (UI-TARS) | 8009 | ByteDance-Seed/UI-TARS-1.5-7B | GPU 1 |

> ⚠️ 端口在 `agent/llm_config.py` 的 `model_server_map` 中配置，已从默认的 8000/8001 改为 8008/8009

### 代码修改记录

1. **agent/llm_config.py** 第 269 行：`args.getattr(...)` → `getattr(args, ...)`（原代码 bug）
2. **agent/llm_config.py** `model_server_map`：qwen2.5-vl 端口 8000→8008，ui-tars 端口 8001→8009

---

## 系统依赖（Chromium 运行所需）

每次换新机器都需要安装：

```bash
apt update && apt install -y \
  libnspr4 libnss3 libatk1.0-0 libatk-bridge2.0-0 \
  libcups2 libdrm2 libxkbcommon0 libxcomposite1 libxdamage1 \
  libxfixes3 libxrandr2 libgbm1 libasound2 libatspi2.0-0 libgtk-3-0
```

---

## Benchmark 说明

### MMInA
- **wikipedia**: 308 tasks，使用 Kiwix 离线 Wikipedia（library.kiwix.org）
- **shopping**: 200 tasks，需要 OneStopMarket 服务器（作者 AWS 实例，可能已关闭）
- **normal**: 176 tasks，2-3 hop 多跳任务
- **compare/multi567/multipro**: 更复杂的多跳任务

### Mind2Web
- 离线评估，使用缓存网页快照，不需要实时访问网站
- 数据需要单独下载放到 `Mind2Web/evaluation_data/` 目录

### WebVoyager
- 在线评估，需要实时访问 15 个真实网站
- 使用 LLM-as-Judge 评估任务完成度

---

## 已知问题

1. **Wikipedia 页面加载超时**: 服务器网络不稳定时，www.wikipedia.org 可能超时。任务数据中 start_url 是 kiwix.org，但 agent 可能自行导航到 wikipedia.org。
2. **Shopping 域不可用**: OneStopMarket 服务器 (ec2-3-146-212-252...:7770) 可能已关闭。
3. **评估阶段 Connection Error**: `training_data_collector` 尝试连接评估服务失败，不影响主流程。
4. **HuggingFace 镜像 404**: 腾讯云镜像对部分模型返回 404，CLIP 模型从本地缓存加载即可。
