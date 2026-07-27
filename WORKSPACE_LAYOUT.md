# Local workspace layout

两个原目录已合并到：

```text
/gfs/space/private/xb/gui-agent
```

仓库根目录保存当前 TokMem GUI Agent 主线代码、benchmark adapter、实验脚本和
结果摘要；体积较大或属于历史探索的本地资产统一放在 `workspace/`。其中源码、
脚本和文档可以进入 Git；模型、数据、checkpoint、完整输出及参考论文 PDF 被
忽略，不会随主仓推送。

## Directory map

```text
workspace/
|-- models/
|   |-- Qwen3-VL-4B-Instruct
|   |-- Qwen2-VL-7B-Instruct
|   `-- qwen2.5-vl-7b
|-- prototypes/
|   |-- android-control-v1/    # 早期 TokMem Android Control 原型
|   |-- screenspot-token/      # ScreenSpot token-memory Plan B
|   |-- recover-agent/         # recoverability / repair 研究
|   |-- memorygate-cmae/       # MemoryGate-CMAE 方案
|   `-- undo-cost-critic/       # undo-cost critic 方案与 review
`-- references/
    |-- papers/                # 本地参考论文
    `-- repos/
        |-- comem-agent/       # CoMEM 参考实现（仅源码）
        `-- tokmem/            # TokMem 参考实现（仅源码和轻量结果）
```

`android-control-v1/data/os_genesis_aw_training_data.jsonl` 是旧目录中独有的 AW
数据，因此保留。它的 AC 数据、screenshots 和 OS-Genesis 源码与主仓
`OS-Genesis-mobile-data/`、`OS-Genesis/` 内容重复，已去重。旧原型的 11 个
关键评测摘要位于 `android-control-v1/results-summary/`。

## Cleanup decisions

合并时移除了以下不应留在论文项目工作树中的内容：

- 重复的 OS-Genesis 源码、AC JSONL、screenshots 及压缩包；
- 旧 Android 原型约 98 GB checkpoints 和完整 prediction/eval dump；
- CoMEM 的训练轨迹、浏览器缓存、虚拟环境、可下载数据集，以及
  `comem-qwen7b`、`ui-tars-7b` 权重；
- TokMem 和 ScreenSpot 的可下载数据副本与嵌套 Git 历史；
- Clash、Codex 压缩包、Claude/Codex 会话配置、自动化工具副本和临时 notebook；
- Python cache、临时环境和无效安装残留。

仍被当前或历史实验直接引用的三个 backbone 均保留在统一的 `models/` 下。
旧代码中的绝对路径已映射到本布局；核心主线脚本则使用仓库相对路径，并支持
通过 `TOKMEM_BACKBONE` 覆盖默认模型。
