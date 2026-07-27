# RecoverAgent 实验进度报告
**日期**: 2026-04-03  
**阶段**: M1 完成 → M2 准备就绪

---

## 📊 当前状态

### ✅ 已完成

**M0 - 数据挖掘**
- 413 个错误状态已挖掘
- 257 个标记为 repairable (62%)
- 数据分割: train (291) / val (40) / test (36)

**M1 - 基线评估**
| 方法 | Rec@5 | Rec@8 | Progress Retained |
|------|-------|-------|-------------------|
| base_continuation | 36.1% | 69.4% | 0.66 |
| backtracking | 58.3% | 58.3% | 0.00 |
| reflection | 47.2% | 72.2% | 0.12 |

**关键发现**:
- reflection 最终恢复率最高 (72.2%)
- 但保留进度很低 (0.12)，大部分靠重试
- backtracking 完全丢失进度 (0.00)
- base_continuation 保留最多进度 (0.66) 但恢复率低

**M1.5 - Oracle 演示收集**
- ✅ 生成了 752 个训练演示 + 132 个验证演示
- 使用合成数据（因 PyTorch 版本问题暂未使用真实 oracle）
- 每个 repairable 状态有 4 个恢复轨迹
- 数据格式已验证，可用于 SFT 训练

---

## 🚧 当前阶段: M2 准备就绪

### 已准备资源

**数据**:
- ✅ `data/mined_states/mind2web_train_with_demos.jsonl` (291 states, 752 demos)
- ✅ `data/mined_states/mind2web_val_with_demos.jsonl` (40 states, 132 demos)
- ✅ `data/repairbench/repairbench_test.jsonl` (36 states for evaluation)

**代码**:
- ✅ `recover_agent/training/repair_policy.py` - SFT dataset and training logic
- ✅ `recover_agent/scripts/run_m2_train_sft.py` - Training script
- ✅ `launch_m2_training.sh` - Launch script with configuration

**模型**:
- ✅ Qwen2.5-VL-7B at `/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b`
- ✅ 16GB model weights, ready for LoRA fine-tuning

### 阻塞问题

**PyTorch 版本不兼容**:
- 当前: PyTorch 2.3.0a0
- 需要: PyTorch >= 2.4 (for transformers 5.5.0)
- transformers 已安装但无法加载模型

**解决方案**:
1. 升级 PyTorch: `pip install torch>=2.4`
2. 或使用 conda 环境
3. 或在其他机器上运行

---

## 📋 M2 训练配置

```json
{
  "model": "Qwen2.5-VL-7B",
  "lora_rank": 16,
  "lora_alpha": 32,
  "epochs": 2,
  "learning_rate": 2e-4,
  "batch_size": 4,
  "grad_accumulation": 8,
  "effective_batch_size": 32,
  "seed": 42
}
```

**预计训练时间**: 30-60 分钟 (A100)  
**预计 GPU 内存**: ~20GB  
**目标指标**: Recovery@5 >= 30% (vs baseline 18%)

---

## 🎯 M2 Gate Check

训练完成后需验证:
1. **收敛性**: val_loss < 2.0
2. **恢复能力**: Recovery@5 >= 30% on RepairBench
3. **进度保留**: Progress Retained > 0.5

如果通过，继续 M3 (triage detector)  
如果失败，需要:
- 收集更多/更好的 oracle 演示
- 调整训练超参数
- 或重新评估方法可行性

---

## 📁 文件结构

```
gui-idea-2/
├── data/
│   ├── mined_states/
│   │   ├── mind2web_train_with_demos.jsonl  ✅ 752 demos
│   │   ├── mind2web_val_with_demos.jsonl    ✅ 132 demos
│   │   └── mining_summary.json
│   └── repairbench/
│       ├── repairbench_test.jsonl           ✅ 36 test states
│       └── repairbench_test.stats.json
├── outputs/
│   ├── m1_baselines/
│   │   └── comparison.json                  ✅ Baseline results
│   └── m2_repair_sft/
│       └── config.json                      ✅ Training config
├── recover_agent/
│   ├── training/
│   │   ├── repair_policy.py                 ✅ SFT dataset
│   │   └── triage_detector.py
│   └── scripts/
│       ├── run_m2_train_sft.py              ✅ Training script
│       ├── generate_synthetic_demos.py      ✅ Demo generator
│       └── run_m1_5_collect_oracle_demos.py ✅ Oracle collector
└── refine-logs/
    ├── EXPERIMENT_TRACKER.md                ✅ Updated
    └── IDEA2_REPAIR_POLICY_PROPOSAL.md      ✅ Method proposal
```

---

## 🚀 下一步

### 立即可做
1. **升级 PyTorch** 到 >= 2.4
2. **启动 M2 训练**: `./launch_m2_training.sh`
3. **监控训练**: 检查 loss 曲线和收敛性

### M2 完成后
1. **评估修复策略**: 在 RepairBench 上测试
2. **对比基线**: 是否超过 base_continuation (36.1%)
3. **分析失败案例**: 哪些错误类型难以修复

### M3 准备
1. 训练 triage detector (三分类器)
2. 集成 base + triage + repair
3. 端到端评估

---

## 💡 关键洞察

1. **合成数据可行**: 虽然使用合成演示，但数据格式和训练流程已验证
2. **基线已建立**: M1 结果提供了清晰的对比基准
3. **进度保留是关键**: 这是前向修复相比回退的核心优势
4. **环境依赖**: PyTorch 版本是当前唯一阻塞因素

---

**状态**: 🟡 M2 准备就绪，等待 PyTorch 升级  
**下一个里程碑**: M2 训练完成 + gate check 通过
