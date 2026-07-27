# GUI-Odyssey base/tokmem and LoRA diagnosis

Run directory: `experiments/odyssey/{base,lora,tokmem}/task_split/`.

## Base vs TokMem raw output identity

| metric | count | rate |
|---|---:|---:|
| raw byte-level identical | 3106 / 3635 | 85.45% |
| raw different | 529 / 3635 | 14.55% |
| final action identical | 3210 / 3635 | 88.31% |
| final action different | 425 / 3635 | 11.69% |

Among raw-different steps: final action same = 105, final action different = 424.
Outcome on raw-different/action-different steps: {'both_correct': 159, 'both_wrong': 244, 'tokmem_better': 13, 'tokmem_worse': 8}.

## Five raw-different examples

### 0081349207433064 step 0 (0081349207433064_0.png)
Gold: `CLICK: (292, 107)`
Base action: `CLICK: (285, 112)` match `click_correct`
Base raw: `action: {"action_type":"click","x":285,112}<|im_end|>`
TokMem action: `CLICK: (285, 108)` match `click_correct`
TokMem raw: `action: {"action_type":"click","x":285,108}<|im_end|>`

### 0081349207433064 step 4 (0081349207433064_4.png)
Gold: `CLICK: (200, 287)`
Base action: `CLICK: (337, 282)` match `click_correct`
Base raw: `action: {"action_type":"click","x":337, 282}<|im_end|>`
TokMem action: `CLICK: (337, 280)` match `click_correct`
TokMem raw: `action: {"action_type":"click","x":337, 280}<|im_end|>`

### 0081349207433064 step 10 (0081349207433064_10.png)
Gold: `CLICK: (957, 829)`
Base action: `CLICK: (958, 825)` match `click_correct`
Base raw: `action: {"action_type":"click","x":958, 825}<|im_end|>`
TokMem action: `CLICK: (958, 826)` match `click_correct`
TokMem raw: `action: {"action_type":"click","x":958, 826}<|im_end|>`

### 0098639810726156 step 3 (0098639810726156_3.png)
Gold: `CLICK: (450, 355)`
Base action: `CLICK: (499, 348)` match `click_correct`
Base raw: `action: {"action_type":"click","x":499, 348}<|im_end|>`
TokMem action: `CLICK: (499, 347)` match `click_correct`
TokMem raw: `action: {"action_type":"click","x":499, 347}<|im_end|>`

### 0098639810726156 step 8 (0098639810726156_8.png)
Gold: `CLICK: (785, 333)`
Base action: `CLICK: (676, 135)` match `click_fail`
Base raw: `action: {"action_type":"click","x":676, 135}<|im_end|>`
TokMem action: `CLICK: (676, 136)` match `click_fail`
TokMem raw: `action: {"action_type":"click","x":676, 136}<|im_end|>`

## LoRA CLICK coordinate diagnosis

| model | pred CLICK / gold CLICK | median dist | p90 dist | >300px | mean dx | mean dy | raw y>1000 |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 2090 / 2311 (90.44%) | 121.04 | 713.80 | 701 | 22.69 | 8.75 | 104 |
| tokmem | 2092 / 2311 (90.52%) | 118.83 | 710.37 | 701 | 22.12 | 7.20 | 107 |
| lora | 1823 / 2311 (78.88%) | 391.62 | 677.43 | 1193 | -60.52 | 1.48 | 780 |

### First 10 CLICK examples
| episode | step | gold | base pred | tokmem pred | lora pred | lora raw |
|---|---:|---|---|---|---|---|
| 0081349207433064 | 0 | `CLICK: (292, 107)` | `CLICK: (285, 112)` | `CLICK: (285, 108)` | `CLICK: (293, 120)` | `action: {"action_type":"click","x":293,"y":120}<\|im_end\|>` |
| 0081349207433064 | 1 | `CLICK: (386, 83)` | `CLICK: (500, 500)` | `CLICK: (500, 500)` | `TYPE: ` | `action: {"action_type":"type","x":292,"y":107}<\|im_end\|>` |
| 0081349207433064 | 3 | `CLICK: (908, 709)` | `CLICK: (880, 687)` | `CLICK: (880, 687)` | `CLICK: (500, 500)` | `action: {"action_type":"click","x":540,"y":1200}<\|im_end\|>` |
| 0081349207433064 | 4 | `CLICK: (200, 287)` | `CLICK: (337, 282)` | `CLICK: (337, 280)` | `CLICK: (292, 107)` | `action: {"action_type":"click","x":292,"y":107}<\|im_end\|>` |
| 0081349207433064 | 6 | `CLICK: (151, 643)` | `CLICK: (908, 709)` | `CLICK: (908, 709)` | `CLICK: (500, 500)` | `action: {"action_type":"click","x":540,"y":1200}<\|im_end\|>` |
| 0081349207433064 | 8 | `CLICK: (578, 269)` | `CLICK: (570, 257)` | `CLICK: (570, 257)` | `CLICK: (200, 287)` | `action: {"action_type":"click","x":200,"y":287}<\|im_end\|>` |
| 0081349207433064 | 9 | `CLICK: (976, 904)` | `CLICK: (963, 909)` | `CLICK: (963, 909)` | `TYPE: ` | `action: {"action_type":"type","x":540,"y":1200}<\|im_end\|>` |
| 0081349207433064 | 10 | `CLICK: (957, 829)` | `CLICK: (958, 825)` | `CLICK: (958, 826)` | `CLICK: (500, 500)` | `action: {"action_type":"click","x":540,"y":1200}<\|im_end\|>` |
| 0081349207433064 | 12 | `CLICK: (387, 503)` | `CLICK: (476, 499)` | `CLICK: (476, 499)` | `TYPE: ` | `action: {"action_type":"type","x":540,"y":1200}<\|im_end\|>` |
| 0098639810726156 | 0 | `CLICK: (686, 140)` | `CLICK: (626, -42)` | `CLICK: (626, -42)` | `CLICK: (500, 500)` | `action: {"action_type":"click","x":540,"y":1200}<\|im_end\|>` |

## TokMem live loading check

Model path used: `/gemini/space/private/xb/model/Qwen3-VL-4B-Instruct`.
Loaded token ids: `[151669, 151670, 151671, 151672, 151673, 151674, 151675]`.

| token | id | fresh norm | trained norm | max abs delta | mean abs delta | first 8 trained values |
|---|---:|---:|---:|---:|---:|---|
| `<MEM_click>` | 151669 | 0.3611 | 1.7407 | 0.099213 | 0.027323 | `[0.061523, 0.039551, 0.048096, 0.026367, -0.043945, -0.026611, -0.028809, 0.038086]` |
| `<MEM_type>` | 151670 | 0.3611 | 1.6722 | 0.093796 | 0.026195 | `[0.035889, 0.029419, 0.025879, -0.012939, -0.03125, -0.008362, -0.0271, 0.025024]` |
| `<MEM_scroll>` | 151671 | 0.3583 | 1.8503 | 0.117043 | 0.029031 | `[0.021729, 0.05835, 0.041504, 0.030518, -0.022949, -0.013123, -0.066406, 0.00296]` |
| `<MEM_open_app>` | 151672 | 0.3583 | 1.9466 | 0.116852 | 0.030858 | `[0.031494, 0.047363, -0.002136, 0.046387, 0.020752, -0.004395, 0.014221, 0.007416]` |
| `<MEM_navigate_back>` | 151673 | 0.3583 | 1.6742 | 0.132263 | 0.025821 | `[0.013123, 0.039795, 0.008179, -0.007599, 0.035156, -0.025635, -0.00325, 0.0047]` |
| `<MEM_long_press>` | 151674 | 0.3583 | 2.0853 | 0.133636 | 0.032514 | `[-0.019653, 0.005432, -0.014038, 0.043945, 0.033691, -0.034912, -0.062988, 0.00046]` |
| `<MEM_wait>` | 151675 | 0.3583 | 1.7628 | 0.102188 | 0.027883 | `[-0.010376, 0.035645, 0.00354, 0.032227, 0.058838, 0.0177, -0.018188, 0.026611]` |

### Odyssey first 5 generated token prefixes
| episode | step | first 10 tokens | decoded prefix |
|---|---:|---|---|
| 9559278787293973 | 0 | `['action', ':', 'Ġ{"', 'action', '_type', '":"', 'click', '","', 'x', '":']` | `action: {"action_type":"click","x":146, "y":394}<\|im_end\|>` |
| 9559278787293973 | 1 | `['action', ':', 'Ġ{"', 'action', '_type', '":"', 'click', '","', 'x', '":']` | `action: {"action_type":"click","x":499, 940}<\|im_end\|>` |
| 9559278787293973 | 2 | `['action', ':', 'Ġ{"', 'action', '_type', '":"', 'type', '","', 'x', '":']` | `action: {"action_type":"type","x":499,"y":74}<\|im_end\|>` |
| 9559278787293973 | 3 | `['action', ':', 'Ġ{"', 'action', '_type', '":"', 'click', '","', 'x', '":']` | `action: {"action_type":"click","x":499,135}<\|im_end\|>` |
| 9559278787293973 | 4 | `['action', ':', 'Ġ{"', 'action', '_type', '":"', 'click', '","', 'x', '":']` | `action: {"action_type":"click","x":285,732}<\|im_end\|>` |

### AC high first 5 generated token prefixes
| index | question_id | first 10 tokens | decoded prefix |
|---:|---|---|---|
| 0 | 19 | `['<MEM_open_app>', 'Low', '-level', 'Ġthought', ':', 'ĠTo', 'Ġshare', 'Ġthe', 'Ġbook', 'Ġwith']` | `<MEM_open_app>Low-level thought: To share the book with Natalie Larson, I need to access the sharing options within the PocketBook app. action: {"action": "click", "target": "share` |
| 1 | 20 | `['<MEM_click>', 'Low', '-level', 'Ġthought', ':', 'ĠClick', 'Ġon', 'Ġthe', 'Ġbook', 'Ġcover']` | `<MEM_click>Low-level thought: Click on the book cover "The Queen's Gambit" to open its details. action: {"action_type": "click", "x": 200, "y": 280}<\|im_end\|>` |
| 2 | 21 | `['<MEM_click>', 'Low', '-level', 'Ġthought', ':', 'ĠClick', 'Ġthe', 'Ġthree', '-dot', 'Ġmenu']` | `<MEM_click>Low-level thought: Click the three-dot menu icon to access more options for sharing the book. action: {"action_type": "click", "x": 1027.5, "y": 209.0}<\|im_end\|>` |
| 3 | 22 | `['<MEM_click>', 'Low', '-level', 'Ġthought', ':', 'ĠClick', 'Ġon', 'Ġthe', "Ġ'", 'Share']` | `<MEM_click>Low-level thought: Click on the 'Share' option in the pop-up menu to initiate sharing the book. action: {"action_type": "click", "x": 844.0, "y": 231.0}<\|im_end\|>` |
| 4 | 23 | `['<MEM_click>', 'Low', '-level', 'Ġthought', ':', 'ĠClick', 'Ġon', 'Ġthe', "Ġ'", 'Drive']` | `<MEM_click>Low-level thought: Click on the 'Drive' option in the share menu to share the book with Natalie Larson via her Gmail address. action: {"action_type": "click", "x": 885.5` |

Conclusion: checkpoint loading is real and AC inference uses the mem route. GUI-Odyssey prompts do not trigger mem-token generation, so TokMem usually behaves like the base model on this OOD benchmark.
