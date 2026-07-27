# Token Ablation Bad Case Analysis

Scope: AC-HL (`ac_high`), comparing 7-token TokMem, flat-12, and bank-12 step predictions.

## Q1: bank-12 的 +4.1pp 从哪来？

Overall: bank-12 Step-SR = 48.08%, 7-token Step-SR = 43.98%, delta = 4.10pp.
bank-12 对而 7-token 错: 768 steps; 7-token 对而 bank-12 错: 452 steps; net +316 steps.

### bank-12 wins by gold action type
| gold action | bank correct / 7-token wrong | 7-token correct / bank wrong | net |
|---|---:|---:|---:|
| click | 528 | 359 | 169 |
| scroll | 125 | 43 | 82 |
| open_app | 57 | 21 | 36 |
| navigate_back | 31 | 12 | 19 |
| type | 22 | 15 | 7 |
| wait | 5 | 2 | 3 |

### Click role Step-SR
| click role | n | 7-token Step-SR | bank-12 Step-SR | delta | bank wins | bank losses |
|---|---:|---:|---:|---:|---:|---:|
| click_confirm | 61 | 50.82% | 75.41% | 24.59pp | 18 | 3 |
| click_select | 3706 | 49.43% | 52.97% | 3.53pp | 419 | 288 |
| click_navigate | 678 | 53.24% | 53.83% | 0.59pp | 64 | 60 |
| click_focus_input | 153 | 24.18% | 36.60% | 12.42pp | 27 | 8 |

### bank-12 routing
Family routing accuracy: 71.24% (5491/7708).
Role routing accuracy: 51.99% (3278/6305).
Pair routing accuracy: 51.72% (3261/6305).

Top role confusions:
| gold role | pred role | count |
|---|---|---:|
| select | navigate | 761 |
| enter | search | 383 |
| select | enter | 281 |
| select | explore | 253 |
| navigate | select | 230 |
| explore | select | 229 |
| select | confirm | 178 |
| select | search | 146 |
| explore | navigate | 136 |
| navigate | explore | 92 |

### Soft routing vs oracle routing
| setting | Step-SR | Type-SR | Parse valid |
|---|---:|---:|---:|
| bank-12 soft | 48.08% | 70.64% | 97.89% |
| bank-12 oracle route | 59.02% | 88.25% | 93.66% |
| oracle - soft | 10.94pp | 17.61pp | -4.23pp |

Among bank-only wins, route status = {'family_correct_no_role': 85, 'pair_correct': 425, 'family_correct_role_wrong': 235, 'family_wrong': 15, 'family_wrong_no_role': 8}.
Interpretation: the +4.1pp is mostly not because bank soft routing is globally better than 7-token family routing; their family routing is similar (bank 71.24%, 7-token 71.12%). The real gain is that when bank picks a useful ACT/ROLE pair, the role token improves action generation, especially click_confirm and click_focus_input. The oracle gap (+10.94pp Step-SR) shows routing is still the main remaining bottleneck.

## Q2: flat-12 为什么反而更差？

flat-12 Step-SR = 40.31%, 7-token Step-SR = 43.98%, delta = -3.67pp.

### Routing accuracy
| model | family routing | role routing | pair routing |
|---|---:|---:|---:|
| 7-token | 71.12% | NA | NA |
| flat-12 | 71.74% | 46.60% | 46.15% |

Flat family routing is slightly higher than 7-token, so the drop is not a family-routing failure. The issue is role-level fragmentation: many role tokens are confused or under-trained, and a wrong flat token changes both family and role semantics in one token.

### Flat token routing confusions
| gold token | pred token | count |
|---|---|---:|
| `<MEM_click_select>` | `<MEM_click_navigate>` | 705 |
| `<MEM_click_select>` | `<MEM_click_focus_input>` | 385 |
| `<MEM_type_form>` | `<MEM_type_search>` | 344 |
| `<MEM_click_select>` | `<MEM_click_confirm>` | 321 |
| `<MEM_click_navigate>` | `<MEM_click_select>` | 266 |
| `<MEM_click_select>` | `<MEM_scroll_explore>` | 214 |
| `<MEM_wait>` | `<MEM_click_select>` | 177 |
| `<MEM_scroll_explore>` | `<MEM_click_select>` | 174 |
| `<MEM_click_select>` | `<MEM_type_search>` | 168 |
| `<MEM_scroll_explore>` | `<MEM_click_navigate>` | 135 |
| `<MEM_click_select>` | `<MEM_type_form>` | 125 |
| `<MEM_wait>` | `<MEM_scroll_explore>` | 107 |
| `<MEM_open_app>` | `<MEM_scroll_explore>` | 97 |
| `<MEM_navigate_back>` | `<MEM_click_navigate>` | 97 |
| `<MEM_navigate_back>` | `<MEM_scroll_explore>` | 76 |

Click-only confusions:
| gold click token | pred token | count |
|---|---|---:|
| `<MEM_click_select>` | `<MEM_click_navigate>` | 705 |
| `<MEM_click_select>` | `<MEM_click_focus_input>` | 385 |
| `<MEM_click_select>` | `<MEM_click_confirm>` | 321 |
| `<MEM_click_navigate>` | `<MEM_click_select>` | 266 |
| `<MEM_click_select>` | `<MEM_scroll_explore>` | 214 |
| `<MEM_click_select>` | `<MEM_type_search>` | 168 |
| `<MEM_click_select>` | `<MEM_type_form>` | 125 |
| `<MEM_click_select>` | `<MEM_open_app>` | 47 |
| `<MEM_click_navigate>` | `<MEM_click_confirm>` | 44 |
| `<MEM_click_focus_input>` | `<MEM_click_select>` | 43 |
| `<MEM_click_focus_input>` | `<MEM_type_search>` | 42 |
| `<MEM_click_navigate>` | `<MEM_scroll_explore>` | 34 |
| `<MEM_click_select>` | `<MEM_long_press>` | 29 |
| `<MEM_click_navigate>` | `<MEM_type_search>` | 26 |
| `<MEM_click_navigate>` | `<MEM_click_focus_input>` | 25 |

### Flat token train distribution
| flat token | train count |
|---|---:|
| `<MEM_click_select>` | 8038 |
| `<MEM_click_navigate>` | 7328 |
| `<MEM_open_app>` | 2060 |
| `<MEM_click_focus_input>` | 1465 |
| `<MEM_scroll_explore>` | 1228 |
| `<MEM_click_confirm>` | 1115 |
| `<MEM_type_form>` | 1008 |
| `<MEM_navigate_back>` | 686 |
| `<MEM_type_search>` | 502 |
| `<MEM_long_press>` | 212 |
| `<MEM_wait>` | 72 |

Imbalance is severe: click_select + click_navigate dominate, while wait=72, long_press=212, type_search=502, navigate_back=686 are low-frequency. Also `<MEM_scroll_navigate>` has no training examples under the final heuristic, so it cannot be learned.

### 5 typical cases: flat-12 wrong, 7-token correct

Case 1: index 10, image `android_control/screenshots/episode_662_screenshot_1.png`, gold `{"action_type": "click", "x": 334, "y": 2268}`
Gold flat token: `<MEM_click_select>`; role: `select`
7-token raw: `<MEM_click>Low-level thought: Click the search icon at the bottom of the screen to open the search bar.
action: {"action_type": "click", "x": 334.5, "y": 2269.0}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|`
7-token pred: `action: {"action_type":"click","x":334.5,"y":2269.0}`
flat-12 raw: `<MEM_click_focus_input>Low-level thought: Click on the search icon at the bottom of the screen to start searching for the Mona Lisa painting.
action: {"action_type": "click", "x": "334.5", "y": "2269.0"}<|im_end|>`
flat-12 pred: `action: {"action_type":"click","x":"334.5","y":"2269.0"}`

Case 2: index 44, image `android_control/screenshots/episode_1624_screenshot_2.png`, gold `{"action_type": "type", "text": "Sofa"}`
Gold flat token: `<MEM_type_form>`; role: `enter`
7-token raw: `<MEM_type>Low-level thought: Type 'sofa' in the search bar to look for sofas on Amazon.
action: {"action_type": "type", "text": "sofa", "x": 638.5, "y": 198.0}<|im_end|>`
7-token pred: `action: {"action_type":"type","text":"sofa","x":638.5,"y":198.0}`
flat-12 raw: `<MEM_type_search>Low-level thought: Type 'sofa for my living room' into the search bar to initiate the search.
action: {"action_type": "type", "text": "sofa for my living room", "x": 638.5, "y": 198.0}<|im_end|>`
flat-12 pred: `action: {"action_type":"type","text":"sofa for my living room","x":638.5,"y":198.0}`

Case 3: index 76, image `android_control/screenshots/episode_2666_screenshot_1.png`, gold `{"action_type": "scroll", "direction": "right"}`
Gold flat token: `<MEM_scroll_explore>`; role: `explore`
7-token raw: `<MEM_scroll>Low-level thought: Scroll right to reveal more animation options.
action: {"action_type": "scroll", "direction": "right"}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_en`
7-token pred: `action: {"action_type":"scroll","direction":"right"}`
flat-12 raw: `<MEM_scroll_explore>Low-level thought: The Zoom Out transition option is not visible on the current screen. I will scroll down to reveal more animation options.
action: {"action_type": "scroll", "direction": "down"}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_`
flat-12 pred: `action: {"action_type":"scroll","direction":"down"}`

Case 4: index 132, image `android_control/screenshots/episode_5455_screenshot_0.png`, gold `{"action_type": "click", "x": 823, "y": 227}`
Gold flat token: `<MEM_click_confirm>`; role: `confirm`
7-token raw: `<MEM_click>Low-level thought: Click the 'Share' button at the top right corner of the screen to open the sharing options.
action: {"action_type":"click","x":980.5,"y":227.5}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|>`
7-token pred: `action: {"action_type":"click","x":980.5,"y":227.5}`
flat-12 raw: `<MEM_open_app>Low-level thought: To send the sketch to Bianca Rossi, I need to first open the Share app.
action: {"action_type":"open_app", "app_name":"Share"}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><`
flat-12 pred: `action: {"action_type":"open_app","app_name":"Share"}`

Case 5: index 138, image `android_control/screenshots/episode_5595_screenshot_0.png`, gold `{"action_type": "click", "x": 945, "y": 325}`
Gold flat token: `<MEM_click_navigate>`; role: `navigate`
7-token raw: `<MEM_click>Low-level thought: Click on the Stopwatch tab to switch to the Stopwatch mode.
action: {"action_type":"click","x":944.5,"y":367.0}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|`
7-token pred: `action: {"action_type":"click","x":944.5,"y":367.0}`
flat-12 raw: `<MEM_click_navigate>Low-level thought: Click on the Stopwatch tab.
action: {"action_type":"click","x":827.0,"y":1051.5}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><`
flat-12 pred: `action: {"action_type":"click","x":827.0,"y":1051.5}`
