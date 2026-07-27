# v2 Layout (mem-before-action) — Final Results

## TL;DR

**v2 layout 全面劣于 v1**。把 `<MEM_X>` 从 assistant 开头移到 thought 和 `action:` 之间，原本期望能消除 "wrong mem 污染 thought" 的 cascading failure，但实验显示：

- **v1 Adapt → v2 Adapt**：HL-SR −1.00, LL-SR −1.53，**无一项提升**
- **v1 NoAdapt → v2 NoAdapt**：HL-SR −4.13，HL routing_acc **−21.90 pp**（从 68% 跌到 47%），灾难性退步
- **Mem token vs LoRA-only 净贡献**：v1 是 HL −2.03 / LL +1.79；v2 是 HL −3.03 / LL +0.26。**mem token 的净贡献在 v2 上 HL 更负、LL 几乎为零**

这证伪了"mem token 位置影响 HL cascading failure"的假设。实际起主导作用的是 mem_bank 的**训练信号丰度**：v1 的 mem token 在 thought 之前，thought 预测的 hidden state 会流经 mem embedding，mem_bank 通过 thought loss 获得额外梯度；v2 切断了这条通道。

---

## 1. 完整对比表（Qwen3-VL-4B）

| Method | Params | HL-SR | HL-Type | HL-Oracle | LL-SR | LL-Type | LL-Oracle | Traj-HL | Traj-LL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 0 | 12.22 | 20.98 | — | 32.32 | 48.33 | — | 0.00% | 0.00% |
| Full SFT | 4.44B | 52.10 | 70.01 | — | 77.11 | 88.47 | — | 10.48% | 34.07% |
| LoRA-only | 2.9M | **54.85** | **71.81** | — | 78.19 | 89.06 | — | 10.13% | 34.77% |
| v1 NoAdapt | 18K | 43.77 | 63.96 | 48.94 | 70.51 | 82.11 | 72.82 | 5.10% | 20.82% |
| v1 Adapt | 18K+2.9M | 52.82 | 71.26 | **60.00** | **79.98** | **91.04** | **80.12** | **10.20%** | **38.81%** |
| v2 NoAdapt | 18K | 39.65 | 58.33 | 49.22 | 69.03 | 80.53 | 71.32 | 5.10% | 19.69% |
| v2 Adapt | 18K+2.9M | 51.82 | 69.21 | 55.84 | 78.45 | 91.00 | 79.24 | 8.43% | 35.69% |

## 2. v1 → v2 关键 delta

| Method | Level | v1 SR | v2 SR | **Δ SR** | v1 Routing | v2 Routing | **Δ Routing** |
|---|---|---:|---:|---:|---:|---:|---:|
| NoAdapt | HL | 43.77 | 39.65 | **−4.13** | 68.41% | 46.51% | **−21.90 pp** |
| NoAdapt | LL | 70.51 | 69.03 | −1.48 | 87.90% | 89.08% | +1.18 pp |
| Adapt   | HL | 52.82 | 51.82 | −1.00 | 72.69% | 69.55% | −3.14 pp |
| Adapt   | LL | 79.98 | 78.45 | −1.53 | 91.70% | 91.48% | −0.22 pp |

**最惊人的一栏：v2 NoAdapt HL routing_acc 从 68% 暴跌到 47%**。v1 的 mem token 在 assistant 位置 0，backbone 根据 user prompt 直接决定 emit 哪个 mem；v2 先生成 thought 后再 emit mem，但 NoAdapt 的 frozen backbone 生成的 thought 质量差（OOD），导致基于这段脏 thought 预测 mem token 的时候乱跳。Adapt 因为 LoRA 过的 backbone 能生成较干净的 thought，routing_acc 只小跌 3 pp。

## 3. Mem token 净贡献（v1 vs v2 vs LoRA-only）

| Level | v1 Adapt | v2 Adapt | LoRA-only | v1 net (Adapt−LoRA) | v2 net (Adapt−LoRA) |
|---|---:|---:|---:|---:|---:|
| HL-SR | 52.82 | 51.82 | 54.85 | **−2.03** | **−3.03** |
| LL-SR | 79.98 | 78.45 | 78.19 | +1.79 | +0.26 |

**Mem token 的 net contribution 在 v2 上 strictly worse**。原本预期"改到 thought 之后能避免污染 thought → HL 负贡献转正"，实际负贡献反而更大。

## 4. Per-sample diff：LoRA-only vs v2 Adapt (HL)

```
Total 7708
  Both correct:  3439 (44.62%)
  Both wrong:    3077 (39.92%)
  LoRA✓ Adapt✗:  708 (9.19%)   ← LoRA 独赢
  LoRA✗ Adapt✓:  484 (6.28%)   ← Adapt 独赢
  Net (Adapt−LoRA): −224          ← v1 是 −146，v2 负得更多
```

**LoRA 独赢的 action_type 分布**：click 54.0%, scroll 21.5%, **wait 12.1%**（v1 是 2.2% — wait 回归在 v2 上显著变严重）, open_app 5.5%, navigate_back 3.5%, type 3.4%

**典型新型 v2 失败模式（thought 好但 mem/action 崩掉）**：
- `qid=350 GT=wait`：LoRA 正确生成 `{"action_type":"wait"}`；v2 Adapt emit `<MEM_wait>` 后只生成 `.` 就停，导致 parse_fail。这是 v2 特有的 failure mode — mem token 后面的 action JSON 生成偶尔失败。
- `qid=19 GT=open_app`：LoRA 正确；v2 Adapt 的 thought 提到 "access the options menu"（错了），emit `<MEM_click>` 然后生成一个无效 JSON `{action_type: "click", ...}`（属性名没引号 → parse_fail）。

## 5. Per-sample diff：LoRA-only vs v2 Adapt (LL)

```
Total 7708
  LoRA✓ Adapt✗:  147 (1.91%)
  LoRA✗ Adapt✓:  172 (2.23%)
  Net (Adapt−LoRA): +25    ← v1 是 +140
```

v2 Adapt 在 LL 上相比 LoRA-only 的 net 优势几乎消失（v1 +140 → v2 +25）。mem token 只在 LL 任务上略有贡献，力度大打折扣。

## 6. Routing confusion 对比

### v1 Adapt soft HL (routing_acc 72.69%)
```
                         click    type  scroll open_app nav_back long_press  wait
  click (4598)           3620     316     523       51       28         56     4
  type (569)               21     545       3        0        0          0     0
  scroll (1138)           253       6     844        0       33          0     2
  open_app (554)           77      13      16      440        8          0     0
  navigate_back (315)     135       8      52       83       36          0     1
  long_press (7)            5       1       0        0        0          1     0
  wait (527)              175      34     169       10       22          0   117
```

### v2 Adapt soft HL (routing_acc 69.55%)
```
                         click    type  scroll open_app nav_back long_press  wait
  click (4598)           3578     337     245      269      150          9     9
  type (569)               65     496       4        0        2          1     1
  scroll (1138)           365       7     604       17      143          1     1
  open_app (554)           29       4       2      457       61          1     0
  navigate_back (315)      74       4      22       95      117          0     2
  long_press (7)            4       1       0        1        0          1     0
  wait (527)              237      26      95       13       46          1   108
```

**观察**：
1. v2 上 click 的 diagonal 几乎不变 (3620 → 3578)，但 click→open_app 的误路由从 51 → **269**（5×）、click→navigate_back 从 28 → **150**（5×）。v2 的 LoRA-merge backbone 生成的 thought 有时把意图说成"navigate"或"open"，然后 mem token 就跟随 thought 的措辞路由，失准加剧。
2. wait 在两个版本都是大坑：v1 117/527 = 22% 命中，v2 108/527 = 21% 命中。v2 没改善 wait routing。
3. navigate_back：v1 36/315 = 11% 命中，v2 117/315 = 37% 命中 — **v2 唯一明显改善的类别**。thought 中明示"navigate back"能把 mem routing 拉对。

### v1/v2 Adapt soft LL（对照，差异极小）
| Adapt LL | routing_acc |
|---|---:|
| v1 | 91.70% |
| v2 | 91.48% |

LL 上两版基本持平 —— 因为 LL 的 prompt 已含 low-level thought，mem token 不管放在哪都直接跟着这段 thought 的语义走，routing 已经接近上限。

## 7. 为什么 v2 更差？机制分析

**Hypothesis 原假设**：v1 的 cascading failure（wrong mem → wrong thought → wrong action）是主要丢分模式，把 mem 移到 thought 之后能解决。

**实验结果否定了这个假设**。实际主导效应是：

1. **v2 切断了 mem_bank 的 thought-loss 梯度通道**：v1 的 mem token 在 thought 前，mem embedding 是 thought token 计算的 prefix，`∂(thought CE)/∂(mem_bank)` 非零。v2 里 mem 在 thought 后，这条梯度为零。训练信号少了一大块。
2. **v2 的 mem_bank routing 错误更容易传导**：v1 出错只是输出 token id 错，model 仍会尝试生成合理的 thought+action。v2 里 mem 位于"thought ↔ action"的接缝，emit 错的 mem token 会直接干扰紧随其后的 action JSON 生成，导致更多 parse_fail（见 qid=350）。
3. **v2 NoAdapt HL routing 崩溃**：frozen backbone 的 thought 生成是 OOD，thought 质量差 → 基于脏 thought 生成 mem 的 top-k 分布也脏 → routing 塌方。只有 Adapt 的 LoRA 过的 backbone 能生成足够清晰的 thought 让 mem routing 稳定。

## 8. 结论

1. **Mem token 的位置不是关键因素**。无论放在 thought 前还是后，mem token 在 HL 任务上对 LoRA-only 的净贡献都是负的；在 LL 任务上微小为正。
2. **v1 的设计反而更好**，因为 mem_bank 获得了额外的 thought-loss 梯度信号，训练更充分。
3. **移到 mem-before-action 引入了新的 failure mode**：mem 错误直接破坏 action JSON，parse_fail 数增加。
4. **原始 TokMem 论文只在 compositional 场景用 adapt phase、atomic 场景不用**的设计理念再次被印证：atomic single-action-per-response 场景中，mem token 的 routing 机制不是瓶颈，LoRA 的 domain adaptation 才是。

---

**输出文件**：
- `outputs/eval/v1_v2_comparison.md` — 自动生成的详细对比表
- `outputs/eval/bad_case_analysis_v2.txt` — LoRA-only vs v2 Adapt per-sample diff + 完整 confusion matrix
- `src/eval/compile_v1_v2_tables.py` — 可重跑
- `src/eval/bad_case_analysis.py` — 支持 `--variant v1|v2` 开关
- Checkpoints: `outputs/ckpts/{noadapt,adapt_phase2}_qwen3vl_v2{,_hf}/`
- All 8 eval runs: `outputs/eval/{noadapt,adapt_phase2}_qwen3vl_v2/{hl,ll}_{soft,oracle}/`
