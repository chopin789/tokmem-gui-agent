# GUI-Odyssey anomaly diagnosis and fixed 200-episode results

Eval set: same 200 complete task_split test episodes, 3635 steps.

## Root causes

- SCROLL was not a case-sensitivity issue: the official matcher lowercases direction strings. The adapter had two issues: AC-style direction describes content movement while GUI-Odyssey labels finger gesture direction, and some model outputs omit `direction`. The adapter now inverts content direction (`down -> UP`, `up -> DOWN`, `left -> RIGHT`, `right -> LEFT`) and defaults missing direction to `UP`.
- LoRA CLICK was not a parse or load failure: parse_valid stayed 100%, and LoRA predictions were present. The main issue is distribution mismatch: the AC-trained LoRA often emits AC phone-pixel or center-template coordinates, while GUI-Odyssey evaluates normalized 0-1000 coordinates. The prompt now explicitly asks for GUI-Odyssey normalized coordinates.
- TYPE accuracy was inflated by the official text matcher because empty prediction text can pass substring matching. The local evaluator now uses strict text matching that rejects empty predictions.

## Before vs after
| model | old AMS | fixed AMS | old type acc | fixed type acc | old Text Acc | fixed Text Acc |
| --- | --- | --- | --- | --- | --- | --- |
| base | 42.20 | 39.94 | 68.72 | 70.04 | 86.57 | 60.19 |
| lora | 19.42 | 11.20 | 62.45 | 59.81 | 84.49 | 23.61 |
| tokmem | 42.23 | 39.94 | 68.80 | 69.99 | 85.88 | 60.19 |

## Fixed final metrics
| model | episodes | steps | AMS | Episode SR | Action Type Acc | Parse Valid | Text Acc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base | 200 | 3635 | 39.94 | 0.00 | 70.04 | 99.86 | 60.19 |
| lora | 200 | 3635 | 11.20 | 0.00 | 59.81 | 100.00 | 23.61 |
| tokmem | 200 | 3635 | 39.94 | 0.00 | 69.99 | 99.86 | 60.19 |

## SCROLL diagnosis

Old base gold-SCROLL count: 345. Predicted action types: {'CLICK': 323, 'SCROLL': 13, 'PRESS_BACK': 3, 'COMPLETE': 4, 'TYPE': 2}. Predicted SCROLL directions: {'': 13}.
| episode | step | screenshot | base raw | base pred | gold | match |
| --- | --- | --- | --- | --- | --- | --- |
| 9559278787293973 | 4 | 9559278787293973_4.png | action: {"action_type":"click","x":285,732}<\|im_end\|> | CLICK: (285, 732) | SCROLL: UP | action_fail |
| 2765205357083945 | 12 | 2765205357083945_12.png | action: {"action_type":"click","x":540,1200}<\|im_end\|> | CLICK: (500, 500) | SCROLL: UP | action_fail |
| 6071435662232546 | 5 | 6071435662232546_5.png | action: {"action_type":"scroll","x":499,"y":821}<\|im_end\|> | SCROLL:  | SCROLL: UP | scroll_fail |
| 6071435662232546 | 6 | 6071435662232546_6.png | action: {"action_type":"click","x":499, 680}<\|im_end\|> | CLICK: (499, 680) | SCROLL: UP | action_fail |
| 6071435662232546 | 9 | 6071435662232546_9.png | action: {"action_type":"click","x":615, 819}<\|im_end\|> | CLICK: (615, 819) | SCROLL: LEFT | action_fail |
| 0401351835645192 | 11 | 0401351835645192_11.png | action: {"action_type":"click","x":899, 907}<\|im_end\|> | CLICK: (899, 907) | SCROLL: UP | action_fail |
| 2803993314796469 | 10 | 2803993314796469_10.png | action: {"action_type":"click","x":894,664}<\|im_end\|> | CLICK: (894, 664) | SCROLL: UP | action_fail |
| 2803993314796469 | 11 | 2803993314796469_11.png | action: {"action_type":"click","x":894,66}<\|im_end\|> | CLICK: (894, 66) | SCROLL: UP | action_fail |
| 7788191150792129 | 4 | 7788191150792129_4.png | action: {"action_type":"click","x":200, 800}<\|im_end\|> | CLICK: (200, 800) | SCROLL: UP | action_fail |
| 7788191150792129 | 5 | 7788191150792129_5.png | action: {"action_type":"click","x":109, 868}<\|im_end\|> | CLICK: (109, 868) | SCROLL: UP | action_fail |

Fixed base gold-SCROLL exact: 0/345; most remaining failures are model action-type errors, not direction string formatting.

## LoRA CLICK diagnosis

| episode | step | gold | base raw | base pred | base match | lora raw | lora pred | lora match |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 9559278787293973 | 0 | CLICK: (148, 391) | action: {"action_type":"click","x":146, "y":394}<\|im_end\|> | CLICK: (146, 394) | click_correct | action: {"action_type":"click","x":166.69444444444443,"y":814.2222222222222}<\|im_end\|> | CLICK: (167, 814) | click_fail |
| 9559278787293973 | 1 | CLICK: (296, 369) | action: {"action_type":"click","x":499, 940}<\|im_end\|> | CLICK: (499, 940) | click_fail | action: {"action_type":"click","x":540,"y":1200}<\|im_end\|> | CLICK: (500, 500) | click_fail |
| 9559278787293973 | 3 | CLICK: (254, 143) | action: {"action_type":"click","x":499,135}<\|im_end\|> | CLICK: (499, 135) | click_fail | action: {"action_type":"click","x":540,"y":1200}<\|im_end\|> | CLICK: (500, 500) | click_fail |
| 9559278787293973 | 5 | CLICK: (350, 533) | action: {"action_type":"click","x":377, 530}<\|im_end\|> | CLICK: (377, 530) | click_correct | action: {"action_type":"click","x":540,"y":1200}<\|im_end\|> | CLICK: (500, 500) | click_fail |
| 9559278787293973 | 7 | CLICK: (140, 143) | action: {"action_type":"click","x":146, 394}<\|im_end\|> | CLICK: (146, 394) | click_fail | action: {"action_type":"click","x":540,"y":1200}<\|im_end\|> | COMPLETE | action_fail |
| 9559278787293973 | 8 | CLICK: (293, 78) | action: {"action_type":"click","x":350,533}<\|im_end\|> | CLICK: (350, 533) | click_fail | action: {"action_type":"type","x":540,"y":1200}<\|im_end\|> | TYPE:  | action_fail |
| 9559278787293973 | 10 | CLICK: (930, 914) | action: {"action_type":"click","x":917, 917}<\|im_end\|> | CLICK: (917, 917) | click_correct | action: {"action_type":"click","x":540,"y":1200}<\|im_end\|> | CLICK: (500, 500) | click_fail |
| 9559278787293973 | 12 | CLICK: (622, 523) | action: {"action_type":"click","x":146, 394}<\|im_end\|> | CLICK: (146, 394) | click_fail | action: {"action_type":"click","x":153, "y":402}<\|im_end\|> | CLICK: (153, 402) | click_fail |
| 9559278787293973 | 13 | CLICK: (894, 930) | action: {"action_type":"click","x":710,79}<\|im_end\|> | CLICK: (710, 79) | click_fail | action: {"action_type":"click","x":930.5,"y":914}<\|im_end\|> | CLICK: (930, 914) | click_correct |
| 9559278787293973 | 14 | CLICK: (894, 930) | action: {"action_type":"click","x":894,930}<\|im_end\|> | CLICK: (894, 930) | click_correct | action: {"action_type":"click","x":540,"y":1200}<\|im_end\|> | CLICK: (500, 500) | click_fail |

Old LoRA pred-CLICK normalized coordinate stats on gold CLICK: n=1823, x median=500.0, y median=500.0, y p90=861.0, max y=1000.0. Many predictions clustered around template/center or AC-pixel-derived values.

Old LoRA raw AC click coordinate stats over all parsed click predictions: n=2568, x median=540.0, y median=907.0, y p90=1200.0, max y=2400.0, raw y > 1000 count=1183. This confirms many LoRA outputs are in AC phone-pixel scale or AC template center rather than GUI-Odyssey normalized scale.

## TYPE diagnosis

| episode | step | gold | base raw | base pred | base strict match | lora raw | lora pred | lora strict match |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 9559278787293973 | 2 | TYPE: fitness class | action: {"action_type":"type","x":499,"y":74}<\|im_end\|> | TYPE:  | type_fail | action: {"action_type":"click","x":675,"y":188}<\|im_end\|> | CLICK: (675, 188) | action_fail |
| 9559278787293973 | 9 | TYPE: dumbbell | action: {"action_type":"type","x": 499, "y": 78}<\|im_end\|> | TYPE:  | type_fail | action: {"action_type":"type","x":293,"y":78}<\|im_end\|> | TYPE:  | type_fail |
| 9559278787293973 | 15 | TYPE: fitness class | action: {"action_type":"type","x":499,"y":120}<\|im_end\|> | TYPE:  | type_fail | action: {"action_type":"type","x":540,"y":1200}<\|im_end\|> | TYPE:  | type_fail |
| 2765205357083945 | 3 | TYPE: grocery store | action: {"action_type":"type","x":499,"y":166}<\|im_end\|> | TYPE:  | type_fail | action: {"action_type":"type","x":540,"y":1200}<\|im_end\|> | TYPE:  | type_fail |
| 2765205357083945 | 9 | TYPE: Best Market | action: {"action_type":"type","x":499,"y":377}<\|im_end\|> | TYPE:  | type_fail | action: {"action_type":"type","x":644.5,"y":661.5,"text":"grocery store"}<\|im_end\|> | TYPE: grocery store | type_fail |
| 6071435662232546 | 3 | TYPE: 'The Alchemist' by Paulo Coelho book review | action: {"action_type":"type","x":499,"y":59}<\|im_end\|> | TYPE:  | type_fail | action: {"action_type":"type","x":527.5,"y":72.5}<\|im_end\|> | TYPE:  | type_fail |
| 6071435662232546 | 12 | TYPE: 'The Alchemist' by Paulo Coelho | action: {"action_type":"type","x":499,"y":46}<\|im_end\|> | TYPE:  | type_fail | action: {"action_type":"type","x":540,"y":1200}<\|im_end\|> | TYPE:  | type_fail |
| 0401351835645192 | 2 | TYPE: knitting class | action: {"action_type":"type","x":540,"y":1200}<\|im_end\|> | TYPE:  | type_fail | action: {"action_type":"type","x":540,"y":1200}<\|im_end\|> | TYPE:  | type_fail |
| 0401351835645192 | 8 | TYPE: knitting wool | action: {"action_type":"type","x":499,"y":85}<\|im_end\|> | TYPE:  | type_fail | action: {"action_type":"type","x":316.0,"y":127.0}<\|im_end\|> | TYPE:  | type_fail |
| 0401351835645192 | 17 | TYPE: knitting class | action: {"action_type":"type","x":499,"y":126}<\|im_end\|> | TYPE:  | type_fail | action: {"action_type":"type","x":540,"y":1200}<\|im_end\|> | TYPE:  | type_fail |
Old base: gold TYPE=432, pred TYPE=374, empty TYPE text=374.
Old lora: gold TYPE=432, pred TYPE=376, empty TYPE text=326.
Old tokmem: gold TYPE=432, pred TYPE=374, empty TYPE text=370.

## Fixed per-action exact accuracy
| action | count | base | lora | tokmem |
| --- | --- | --- | --- | --- |
| CLICK | 2311 | 50.84 | 10.39 | 50.89 |
| COMPLETE | 196 | 5.61 | 29.08 | 5.10 |
| IMPOSSIBLE | 4 | 0.00 | 0.00 | 0.00 |
| LONG_PRESS | 32 | 18.75 | 0.00 | 18.75 |
| PRESS_BACK | 5 | 0.00 | 0.00 | 0.00 |
| PRESS_HOME | 310 | 0.00 | 0.00 | 0.00 |
| SCROLL | 345 | 0.00 | 2.32 | 0.00 |
| TYPE | 432 | 60.19 | 23.61 | 60.19 |

## Fixed per-action type accuracy
| action | count | base | lora | tokmem |
| --- | --- | --- | --- | --- |
| CLICK | 2311 | 92.82 | 78.62 | 92.82 |
| COMPLETE | 196 | 5.61 | 29.08 | 5.10 |
| IMPOSSIBLE | 4 | 0.00 | 0.00 | 0.00 |
| LONG_PRESS | 32 | 56.25 | 9.38 | 56.25 |
| PRESS_BACK | 5 | 0.00 | 0.00 | 0.00 |
| PRESS_HOME | 310 | 0.00 | 0.00 | 0.00 |
| SCROLL | 345 | 0.00 | 2.90 | 0.00 |
| TYPE | 432 | 86.11 | 66.44 | 85.88 |
