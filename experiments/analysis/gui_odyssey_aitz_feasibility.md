# GUI-Odyssey / AITZ 离线多步评测可行性调研

## 本地仓库

- GUI-Odyssey: `/gemini/space/private/xb/gui-agent/GUI-Odyssey`, commit `5cdf76d9bd72034f3cb36bcf2cad77b8dcc81251`
- AITZ / CoAT: `/gemini/space/private/xb/gui-agent/CoAT`, commit `9ab1a9f0e76581c50c84f8ebc6ada1a2084a0c71`
- GUI-Odyssey 小文件探查缓存: `/tmp/guiodyssey_probe`

## GUI-Odyssey

### 获取地址

- Code: https://github.com/OpenGVLab/GUI-Odyssey
- Latest dataset: https://huggingface.co/datasets/hflqf88888/GUIOdyssey
- Old dataset: https://huggingface.co/datasets/OpenGVLab/GUI-Odyssey

### 数据格式

最新版数据仓库结构:

```text
annotations/*.json
screenshots/*.png
splits/{app_split,device_split,random_split,task_split}.json
all_annot.json
```

单个 episode annotation:

```text
episode_id: str
device_info: {product, release_version, sdk_version, h, w, device_name}
task_info: {category, app, meta_task, task, instruction}
step_length: int
steps: list[step]
```

step 字段:

```text
step: int
screenshot: str, e.g. 7872483543119388_0.png
action: CLICK | SCROLL | LONG_PRESS | TEXT | COMPLETE | INCOMPLETE
info: normalized [0,1000] coords / scroll start-end / special keys / text
ps: extra note or scroll trajectory
description: screenshot description
intention: next-action rationale
context: history summary
low_level_instruction: low-level instruction
sam2_bbox: clicked/long-pressed target bbox, normalized [0,1000]
```

注意: `introduction.md` 写的是 `TYPE`，但实际 annotation 和 `data/format_converter.py` 使用 `TEXT`，并在转换时输出 `TYPE: ...`。

截图是路径引用，不是内嵌；最新版 HF 页面说明解压后应有 127,893 张截图。分辨率随设备变化，`all_annot.json` 里设备包括 Pixel 7 Pro 1440x3120、Pixel 8 Pro 1344x2992、Small Phone 720x1280、Pixel Tablet 2560x1600、Pixel Fold 2208x1840、Medium Phone 等。

### 任务规模

基于下载的 `all_annot.json` 统计:

| item | value |
| --- | --- |
| episodes | 8,334 |
| steps/screenshots | 127,893 |
| avg steps | 15.35 |
| median steps | 14 |
| unique apps in all_annot | 228 |
| categories | General_Tool 1821, Multi_Apps 1736, Information_Management 1423, Social_Sharing 1316, Media_Entertainment 1080, Web_Shopping 958 |

Split:

| split | train | test |
| --- | ---: | ---: |
| random | 6,668 | 1,666 |
| app | 7,165 | 1,169 |
| device | 6,953 | 1,381 |
| task | 7,199 | 1,135 |

### 评测脚本和指标

入口: `GUI-Odyssey/src/eval_mm/evaluate_GUIOdyssey.py`

需要先运行:

```bash
cd GUI-Odyssey/data
python format_converter.py --his_len 4 --level high --type standard
```

这会生成 `data/test_anno/high_*_split.json` / `low_*_split.json`。官方 eval 读取这些 JSON，构造 Qwen-VL chat prompt，模型输出 command-style action。

模型输出/GT 格式:

```text
CLICK: (x, y)
LONG_PRESS: (x, y)
SCROLL: UP/DOWN/LEFT/RIGHT
TYPE: text
PRESS_BACK / PRESS_HOME / PRESS_RECENT
COMPLETE
IMPOSSIBLE
```

`GUIOdyssey_action_matching.py` 定义 step matching:

- action type 必须相同。
- `TYPE`: Levenshtein/substring，阈值 0.5。
- `SCROLL`: 方向严格相同。
- `CLICK`/`LONG_PRESS`: 如果预测点落入 `sam2_bbox` 即正确；否则归一化坐标欧式距离阈值 `0.14`。
- `COMPLETE` / `IMPOSSIBLE` / `PRESS_*`: 类型正确即正确。

指标:

- `AMS`: step-level action matching score。
- `SR`: episode success rate，episode 内所有 step 都正确才算成功。
- `action_type`: type accuracy。
- `text`: text/type action accuracy。
- `random_split` 用按 6 类 category 均值的计算方式；其他 split 直接全量统计。

评测本身不需要 emulator/adb，只需要本地 annotation 和截图。emulator 只用于原始数据采集。

### 与 AC action space 兼容性

AC: `click/type/scroll/open_app/navigate_back/long_press/wait`

| AC | GUI-Odyssey | 适配 |
| --- | --- | --- |
| click | CLICK | 需要把像素坐标映射到 0-1000；或直接输出 GUI-Odyssey command |
| type | TEXT -> TYPE | 基本一致 |
| scroll | SCROLL UP/DOWN/LEFT/RIGHT | 基本一致，注意方向语义 |
| open_app | 无显式动作，通常是 CLICK app icon | 需要 prompt/adapter 映射 |
| navigate_back | KEY_BACK -> PRESS_BACK | 可映射 |
| long_press | LONG_PRESS | 基本一致 |
| wait | 无 | 需要禁用/映射到 COMPLETE 或作为 invalid |
| done | COMPLETE / INCOMPLETE | AC 没有训练内显式 done，需要新增终止输出 |

整体兼容性: 中等。主要差异是 `open_app` 和 `wait` 不存在，GUI-Odyssey 有 `COMPLETE/INCOMPLETE/PRESS_*`，输出格式不是 JSON。

## AITZ / Android-in-the-Zoo

### 获取地址

- Official code/data: https://github.com/IMNearth/CoAT
- Official data: README 中 Google Drive / BaiduNetdisk，约 2.6GB。
- Community HF mirror: https://huggingface.co/datasets/leosltl/Android-in-the-Zoo-mirror
- Mobile world-model mirror with page-state files: https://huggingface.co/datasets/xwk123/Mobile-GUI-Worldmodel-SFT, contains `aitz.tar.gz` (~2.05GB).

### 数据格式

官方/镜像结构:

```text
android_in_the_zoo/
├── train/{general,google_apps,install,single,web_shopping}/<episode>/
└── test/{general,google_apps,install,web_shopping}/<episode>/
```

每个 episode 目录里有 step screenshots 和一个 episode JSON。样例 `CoAT/data-example/GOOGLE_APPS-523638528775825151/*.json` 是 list，每个 step 包含:

```text
episode_id
episode_length
step_id
instruction
ui_positions
ui_text
ui_types
result_action_type
result_action_text
result_touch_yx
result_lift_yx
image_path
image_full_path
coat_screen_desc
coat_action_think
coat_action_desc
coat_action_result
```

截图是路径引用。官方样例截图为 270x600。UI tree 不是 Android a11y XML，而是 OCR/图标节点: `ui_positions/ui_text/ui_types`。

### 任务规模

README 统计:

| subset | train episodes | train screens | test episodes | test screens |
| --- | ---: | ---: | ---: | ---: |
| General | 323 | 2405 | 156 | 1202 |
| Install | 286 | 2519 | 134 | 1108 |
| GoogleApps | 166 | 1268 | 76 | 621 |
| Single | 844 | 2594 | 0 | 0 |
| WebShopping | 379 | 5133 | 140 | 1793 |
| Total | 1998 | 13919 | 506 | 4724 |

总计 18,643 screen-action pairs，2500+ instructions。

### Action space / 评测

AITZ 继承 AITW action enum:

```text
TYPE = 3
DUAL_POINT = 4  # click or scroll, based on touch/lift distance
PRESS_BACK = 5
PRESS_HOME = 6
PRESS_ENTER = 7
STATUS_TASK_COMPLETE = 10
STATUS_TASK_IMPOSSIBLE = 11
```

CoAT prompt/evaluator 的 action API:

```text
click_element(bbox=...) or click_element(idx=...)
scroll(direction=up/down/left/right)
input(text="")
press_enter()
press_home()
press_back()
stop(task_status=success/failure)
```

`CoAT/coat/evaluate.py` 的 `ActionEvaluator` 指标:

- `format_hit`
- step `type_match`
- step `exact_match`
- per-action type/exact acc
- episode `success_rate`
- episode `goal_progress`

限制: `run_coat.py` 声明了 `--task eval`，但主函数没有实际调用 `ActionEvaluator`；也就是说 eval class 有，但完整 batch eval 入口需要自己补一层 wrapper。

### 与 AC action space 兼容性

| AC | AITZ | 适配 |
| --- | --- | --- |
| click | DUAL_POINT/click_element | 可映射；CoAT 评测偏 bbox/idx |
| type | TYPE/input | 一致 |
| scroll | DUAL_POINT/scroll | 一致 |
| open_app | 无显式动作 | 需要映射成 click app/icon 或安装流程 |
| navigate_back | PRESS_BACK | 一致 |
| long_press | 无 | 不支持 |
| wait | 无 | 不支持 |
| done | STATUS_TASK_COMPLETE/IMPOSSIBLE / stop | 需要新增终止输出 |

整体兼容性: 中等偏低。动作集合少于 AC，且 click grounding 偏 bbox/idx，不是 AC 的直接 x/y JSON。

## 结论

推荐优先使用 GUI-Odyssey，而不是 AITZ，作为 Android World 的离线多步替代 benchmark。

原因:

1. GUI-Odyssey 是明确的跨 app、多步、离线 benchmark，规模更大，任务更长，覆盖 app/device/task 泛化 split。
2. 官方仓库提供完整 preprocessing + evaluation 入口，指标清楚，评测不依赖 emulator。
3. 与 AC 的核心动作 `click/type/scroll/long_press/back` 更接近；有 `sam2_bbox`，比纯点距更利于容忍 click grounding。
4. AITZ 更适合作为 CoAT/语义监督或小规模补充评测；它的数据可用性好、下载小，但 benchmark 评测入口不完整，动作空间缺 `long_press/wait/open_app`，并且更像 AITW step-action evaluation。

适配成本:

- GUI-Odyssey: 中等。需要写 Qwen3-VL inference adapter，把 AC JSON 转成 GUI-Odyssey command-style action，或直接让模型输出 `CLICK: (x,y)` 等格式；需要处理坐标 0-1000 归一化、`COMPLETE/IMPOSSIBLE` 终止动作、`PRESS_BACK`、多分辨率截图。完整截图下载成本高: 92.8GB。
- AITZ: 中等偏高。需要补 batch eval wrapper，处理 CoAT action JSON nesting，click 要从 AC point 转 bbox/idx 或修改 evaluator；截图下载小很多，约 2.6GB，但动作覆盖和任务规模都弱于 GUI-Odyssey。
