# AC 与 MobiBench Bad Case 详细分析

## 一、AC bad case 分析

### 1. TokMem 特有失败：TokMem 错但 LoRA 对

- 总数: **1529 / 7708 (19.84%)**

| failure_bucket | count | rate_of_all | rate_within_subset |
| --- | --- | --- | --- |
| routing_wrong | 622 | 8.07% | 40.68% |
| action_type_wrong | 46 | 0.60% | 3.01% |
| coord_wrong | 746 | 9.68% | 48.79% |
| parse_fail | 115 | 1.49% | 7.52% |

#### routing_wrong sampled cases

#### routing_wrong idx=1250 image=episode_19268_screenshot_1.png
- gold_type: `click`
- tokmem_bucket: `action_type_wrong`; lora_bucket: `correct`
- tokmem_mem: `type`
- gold action:
```json
{
  "action_type": "click",
  "x": 475,
  "y": 219
}
```
- target a11y hint:
```json
{
  "text": "Search here",
  "center": [
    475.5,
    220.0
  ],
  "distance_px": 1.12
}
```
- tokmem full output:
```text
<MEM_type>Low-level thought: Type 'Ambience Mall Gurgaon' in the search bar to locate the destination.
action: {"action_type": "type", "text": "Ambience Mall Gurgaon", "x": 475.5, "y": 220.0}<|im_end|>
```
- lora full output:
```text
Low-level thought: To search for Ambience Mall Gurgaon, I need to input the search query in the search bar.
action: {"action_type":"click","x":475.5,"y":220.0}<|im_end|><|im_end|>
```

#### routing_wrong idx=5802 image=episode_14157_screenshot_0.png
- gold_type: `open_app`
- tokmem_bucket: `action_type_wrong`; lora_bucket: `correct`
- tokmem_mem: `click`
- gold action:
```json
{
  "action_type": "open_app",
  "app_name": "Skyscanner"
}
```
- target a11y hint:
```json
{
  "target": "app",
  "app_name": "Skyscanner"
}
```
- tokmem full output:
```text
<MEM_click>Low-level thought: Click on the 'Sort & Filter' button to refine the search results for hotels in Rome, Italy, for the specified dates and number of travelers.
action: {"action_type":"click","x":680.5,"y":2231.5}<|im_end|><|im_end|><|im_end|>
```
- lora full output:
```text
Low-level thought: To look for hotels in Rome, Italy, for the specified dates and number of travelers, I need to first open the Skyscanner app.
action: {"action_type":"open_app", "app_name":"Skyscanner"}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|>
```

#### routing_wrong idx=3569 image=episode_5926_screenshot_0.png
- gold_type: `open_app`
- tokmem_bucket: `action_type_wrong`; lora_bucket: `correct`
- tokmem_mem: `type`
- gold action:
```json
{
  "action_type": "open_app",
  "app_name": "Reuters"
}
```
- target a11y hint:
```json
{
  "target": "app",
  "app_name": "Reuters"
}
```
- tokmem full output:
```text
<MEM_type>Low-level thought: Type "USA News" in the search bar to initiate the search for USA-related news.
action: {"action_type":"type","text":"USA News","x":535.0,"y":209.5}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|>
```
- lora full output:
```text
Low-level thought: To search for USA News, I need to first open the Reuters app.
action: {"action_type":"open_app", "app_name":"Reuters"}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|>
```

#### action_type_wrong sampled cases

#### action_type_wrong idx=1303 image=episode_2609_screenshot_5.png
- gold_type: `wait`
- tokmem_bucket: `action_type_wrong`; lora_bucket: `correct`
- tokmem_mem: `wait`
- gold action:
```json
{
  "action_type": "wait"
}
```
- target a11y hint:
```json
{
  "target": "wait",
  "note": "no coordinate target"
}
```
- tokmem full output:
```text
<MEM_wait>
<MEM_type>Low-level thought: The user has requested to convert centiliters to all other volume units. The conversion is currently in progress, as indicated by the "Loading..." message. Since the conversion is still loading, the next step is to wait for the results to appear. Once the conversion is complete, the user can review the results and proceed with any further actions.
action: {"action_type": "type", "text": "Loading..."}<|im_end|>
```
- lora full output:
```text
Low-level thought: The conversion process is currently loading. I will wait for the screen to update to see the results.
action: {"action_type":"wait"}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|>
```

#### action_type_wrong idx=2493 image=episode_17085_screenshot_0.png
- gold_type: `open_app`
- tokmem_bucket: `action_type_wrong`; lora_bucket: `correct`
- tokmem_mem: `open_app`
- gold action:
```json
{
  "action_type": "open_app",
  "app_name": "eBay"
}
```
- target a11y hint:
```json
{
  "target": "app",
  "app_name": "eBay"
}
```
- tokmem full output:
```text
<MEM_open_app>Low-level thought: To fix the TV wallmount panel, I need to first install the eBay app on my phone.
action: {"action_type":"install_app", "app_name":"eBay"}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|>
```
- lora full output:
```text
Low-level thought: To search for the TV wallmount on eBay, I need to first open the eBay app.
action: {"action_type":"open_app", "app_name":"eBay"}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|>
```

#### action_type_wrong idx=6117 image=episode_8216_screenshot_4.png
- gold_type: `wait`
- tokmem_bucket: `action_type_wrong`; lora_bucket: `correct`
- tokmem_mem: `wait`
- gold action:
```json
{
  "action_type": "wait"
}
```
- target a11y hint:
```json
{
  "target": "wait",
  "note": "no coordinate target"
}
```
- tokmem full output:
```text
<MEM_wait> low-level thought: The screen shows "settled." which indicates that the Sleep Meditation for Deep Sleep has started successfully. There is no further action required as the meditation is now playing.

action: {"action_type": "click", "x": 499, "y": 500}<|im_end|>
```
- lora full output:
```text
Low-level thought: The screen is currently blank, indicating that the app might still be loading or there is an issue with the connection. I will wait for the screen to update.
action: {"action_type":"wait"}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|>
```

#### coord_wrong sampled cases

#### coord_wrong idx=5457 image=episode_16467_screenshot_15.png
- gold_type: `click`
- tokmem_bucket: `coord_wrong`; lora_bucket: `correct`
- tokmem_mem: `click`
- gold action:
```json
{
  "action_type": "click",
  "x": 1016,
  "y": 209
}
```
- target a11y hint:
```json
{
  "text": "Schedule",
  "center": [
    1017.0,
    209.0
  ],
  "distance_px": 1.0
}
```
- tokmem full output:
```text
<MEM_click>Low-level thought: The meeting is scheduled for July 23rd from 1:30 PM to 2:00 PM. The next step is to confirm the meeting details.
action: {"action_type": "click", "x": 991.0, "y": 1033.0}<|im_end|>
```
- lora full output:
```text
Low-level thought: The meeting details are correctly set for July 23rd from 1:30 PM to 2:00 PM with the topic name as XYZ. Now, I need to save the meeting.
action: {"action_type":"click","x":1017.0,"y":209.0}<|im_end|>
```

#### coord_wrong idx=1070 image=episode_9806_screenshot_6.png
- gold_type: `click`
- tokmem_bucket: `coord_wrong`; lora_bucket: `correct`
- tokmem_mem: `click`
- gold action:
```json
{
  "action_type": "click",
  "x": 418,
  "y": 643
}
```
- target a11y hint:
```json
{
  "text": "evankramer@gmail.com",
  "center": [
    367.0,
    698.5
  ],
  "distance_px": 75.37
}
```
- tokmem full output:
```text
<MEM_click>Low-level thought: Click on the suggested email address to select it as the recipient.
action: {"action_type": "click", "x": 367.0, "y": 270}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|>
```
- lora full output:
```text
Low-level thought: Click on the suggested email address "evankramer@gmail.com" to add it to the "To" field.
action: {"action_type":"click","x":367.0,"y":698.5}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|>
```

#### coord_wrong idx=395 image=episode_19887_screenshot_1.png
- gold_type: `click`
- tokmem_bucket: `coord_wrong`; lora_bucket: `correct`
- tokmem_mem: `click`
- gold action:
```json
{
  "action_type": "click",
  "x": 84,
  "y": 157
}
```
- target a11y hint:
```json
{
  "text": "3:51",
  "center": [
    186.5,
    68.5
  ],
  "distance_px": 135.42
}
```
- tokmem full output:
```text
<MEM_click>Low-level thought: Click the menu icon at the top left to open the settings menu.
action: {"action_type": "click", "x": "104.0, 1593.5", "y": "124.5, 1638.5"}<|im_end|>
```
- lora full output:
```text
Low-level thought: To enable the weather alert for Pune, I need to access the settings. The settings icon is visible on the screen.
action: {"action_type":"click","x":186.5,"y":68.5}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|>
```

#### parse_fail sampled cases

#### parse_fail idx=7078 image=episode_12816_screenshot_0.png
- gold_type: `open_app`
- tokmem_bucket: `parse_fail`; lora_bucket: `correct`
- tokmem_mem: `scroll`
- gold action:
```json
{
  "action_type": "open_app",
  "app_name": "Behance"
}
```
- target a11y hint:
```json
{
  "target": "app",
  "app_name": "Behance"
}
```
- tokmem full output:
```text
<MEM_scroll>Low-level thought: Scroll down to view more projects related to sustainability.
action: {"action": "scroll", "direction": "down"}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|>
```
- lora full output:
```text
Low-level thought: To find projects related to sustainability, I need to first open the Behance app.
action: {"action_type":"open_app","app_name":"Behance"}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|>
```

#### parse_fail idx=3342 image=episode_16140_screenshot_0.png
- gold_type: `open_app`
- tokmem_bucket: `parse_fail`; lora_bucket: `correct`
- tokmem_mem: `open_app`
- gold action:
```json
{
  "action_type": "open_app",
  "app_name": "Monefy"
}
```
- target a11y hint:
```json
{
  "target": "app",
  "app_name": "Monefy"
}
```
- tokmem full output:
```text
<MEM_open_app><MEM_scroll>: The provided screenshot is of the Kindle app, not the Monefy app. The user's instruction is to open the Monefy app, add a salary of 1000 USD as a source of income, and save it. The current screen does not provide any relevant options for this task.
<MEM_type><MEM_scroll>: The user needs to navigate away from the Kindle app and open the Monefy app. The current screen does not provide any relevant options for adding income to the Monefy app.
<MEM_type><MEM_scroll>: The user needs to navigate away from the Kindle app and open the Monefy app. The current screen does not provide any relevant options for adding income to the Monefy app.
<MEM_type><MEM_scroll>: The user needs to navigate away from the Kindle app and open the Monefy app. The current screen does not provide any relevant options for adding income to the Monefy app.
<MEM_type><MEM_scroll>: The user needs to navigate away from the Kindle app and open the Monefy app. The current screen does not provide any relevant options for adding income to the Monefy app.
<MEM_type><MEM_scroll>: The user needs to navigate away from the Kindle app and open the Monefy app. The current screen does not provide any relevant options for
```
- lora full output:
```text
Low-level thought: To add a salary as a source of income, I need to first open the Monefy app.
action: {"action_type":"open_app", "app_name":"Monefy"}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|>
```

#### parse_fail idx=5245 image=episode_2158_screenshot_0.png
- gold_type: `open_app`
- tokmem_bucket: `parse_fail`; lora_bucket: `correct`
- tokmem_mem: `open_app`
- gold action:
```json
{
  "action_type": "open_app",
  "app_name": "Google Play Books"
}
```
- target a11y hint:
```json
{
  "target": "app",
  "app_name": "Google Play Books"
}
```
- tokmem full output:
```text
<MEM_open_app>Low-level thought: To add the coupon to the book, I need to first open the Google Play Books app.
action: {"action": "open_app", "app_name": "Google Play Books"}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|>
```
- lora full output:
```text
Low-level thought: To add the coupon GPB010 to the cart, I need to first navigate to the "Coupons" section in the Google Play Books app.
action: {"action_type":"open_app", "app_name":"Google Play Books"}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|>
```

### 2. TokMem 独有成功：TokMem 对但 LoRA 错

- 总数: **528 / 7708 (6.85%)**

- 按 gold action_type 分布:

| action_type | count | rate_within_unique_success |
| --- | --- | --- |
| click | 345 | 65.34% |
| scroll | 96 | 18.18% |
| type | 58 | 10.98% |
| navigate_back | 17 | 3.22% |
| open_app | 11 | 2.08% |
| wait | 1 | 0.19% |

- type 动作占比: **58 / 528 (10.98%)**

#### tokmem_unique_success idx=1261 image=episode_19809_screenshot_2.png
- gold_type: `type`
- tokmem_bucket: `correct`; lora_bucket: `action_type_wrong`
- tokmem_mem: `type`
- gold action:
```json
{
  "action_type": "type",
  "text": "Paramedic news"
}
```
- target a11y hint:
```json
{
  "target": "type",
  "note": "gold action has no x/y"
}
```
- tokmem full output:
```text
<MEM_type>Low-level thought: Type "Paramedic news" into the search bar to find relevant news articles.
action: {"action_type": "type", "x": 565.0, "y": 214.5, "text": "Paramedic news"}<|im_end|>
```
- lora full output:
```text
Low-level thought: Click the "Go" button to execute the search for "Paramedic news" on The Washington Post app.
action: {"action_type":"click","x":994.5,"y":2169.0}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|>
```

#### tokmem_unique_success idx=6857 image=episode_2122_screenshot_3.png
- gold_type: `click`
- tokmem_bucket: `correct`; lora_bucket: `coord_wrong`
- tokmem_mem: `click`
- gold action:
```json
{
  "action_type": "click",
  "x": 345,
  "y": 525
}
```
- target a11y hint:
```json
{
  "text": "anime art work",
  "center": [
    346.0,
    525.5
  ],
  "distance_px": 1.12
}
```
- tokmem full output:
```text
<MEM_click>Low-level thought: The search results for "anime art work" are displayed, and the user can select any of the suggested options to refine their search. The most relevant suggestion is "anime art work wallpaper," which might be suitable for finding anime-themed wallpapers.
action: {"action_type": "click", "x": 468.5, "y": 378.5}<|im_end|>
```
- lora full output:
```text
Low-level thought: Click the search icon to execute the search for "anime art work" in the Pinterest app.
action: {"action_type":"click","x":994.5,"y":2159.0}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|>
```

#### tokmem_unique_success idx=4818 image=episode_4244_screenshot_2.png
- gold_type: `click`
- tokmem_bucket: `correct`; lora_bucket: `action_type_wrong`
- tokmem_mem: `click`
- gold action:
```json
{
  "action_type": "click",
  "x": 524,
  "y": 236
}
```
- target a11y hint:
```json
{
  "text": "Search Behance",
  "center": [
    524.5,
    236.5
  ],
  "distance_px": 0.71
}
```
- tokmem full output:
```text
<MEM_click>Low-level thought: Click on the search bar at the top of the screen to begin searching for Indian food artworks.
action: {"action_type": "click", "x": 524.5, "y": 236.5}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|>
```
- lora full output:
```text
Low-level thought: To search for Indian food artworks, I need to input the search query in the search bar.
action: {"action_type":"type","text":"Indian food artworks","x":524.5,"y":236.5}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|>
```

### 3. 低频动作深挖：wait / long_press / navigate_back

| gold_action_type | total_gold | tokmem_bad | routing_wrong | routing_correct_but_generation_wrong |
| --- | --- | --- | --- | --- |
| wait | 527 | 524 | 480 | 44 |
| long_press | 7 | 7 | 6 | 1 |
| navigate_back | 315 | 285 | 275 | 10 |

#### wait bad cases

#### routing_wrong idx=4681 image=episode_15843_screenshot_4.png
- gold_type: `wait`
- tokmem_bucket: `action_type_wrong`; lora_bucket: `action_type_wrong`
- tokmem_mem: `click`
- gold action:
```json
{
  "action_type": "wait"
}
```
- target a11y hint:
```json
{
  "target": "wait",
  "note": "no coordinate target"
}
```
- tokmem full output:
```text
<MEM_click>Low-level thought: Click on the 'Top Stories' tab to view the latest news.
action: {"action_type": "click", "x": 108.0, "y": 2298.5}<|im_end|>
```
- lora full output:
```text
Low-level thought: I need to scroll down to load more content in the sports section to find news in the desired categories.
action: {"action_type":"scroll","direction":"down"}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|>
```

#### routing_wrong idx=4407 image=episode_18574_screenshot_8.png
- gold_type: `wait`
- tokmem_bucket: `action_type_wrong`; lora_bucket: `action_type_wrong`
- tokmem_mem: `click`
- gold action:
```json
{
  "action_type": "wait"
}
```
- target a11y hint:
```json
{
  "target": "wait",
  "note": "no coordinate target"
}
```
- tokmem full output:
```text
<MEM_click>Low-level thought: Click on the 'Start Learning' button to begin the course.
action: {"action_type": "click", "x": 501, "y": 511}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|>
```
- lora full output:
```text
Low-level thought: The previous attempts to click on the "start learning" option were unsuccessful. I will try clicking on the "start learning" button again to see if it works this time.
action: {"action_type": "click", "x": 501, "y": 511}<|im_end|>
```

#### routing_wrong idx=5109 image=episode_16608_screenshot_1.png
- gold_type: `wait`
- tokmem_bucket: `action_type_wrong`; lora_bucket: `correct`
- tokmem_mem: `click`
- gold action:
```json
{
  "action_type": "wait"
}
```
- target a11y hint:
```json
{
  "target": "wait",
  "note": "no coordinate target"
}
```
- tokmem full output:
```text
<MEM_click>Low-level thought: Click the 'Loading...' text to initiate the app's loading process.
action: {"action_type": "click", "x": 540, "y": 2094}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|>
```
- lora full output:
```text
Low-level thought: The app is currently loading. I will wait for the screen to update to proceed with creating a new note.
action: {"action_type":"wait"}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|>
```

#### long_press bad cases

#### routing_wrong idx=6810 image=episode_640_screenshot_2.png
- gold_type: `long_press`
- tokmem_bucket: `action_type_wrong`; lora_bucket: `action_type_wrong`
- tokmem_mem: `click`
- gold action:
```json
{
  "action_type": "long_press",
  "x": 622,
  "y": 1436
}
```
- target a11y hint:
```json
{
  "target": "long_press",
  "note": "empty or unparsable a11y tree"
}
```
- tokmem full output:
```text
<MEM_click>Low-level thought: Click the circle icon in the toolbar to select the circle drawing tool.
action: {"action_type": "click", "x": 499, "y": 134}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|>
```
- lora full output:
```text
Low-level thought: To create a circle shape, I need to select the circle tool from the available drawing tools.
action: {"action_type":"click","x":526,"y":150}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|>
```

#### routing_wrong idx=4196 image=episode_10558_screenshot_0.png
- gold_type: `long_press`
- tokmem_bucket: `action_type_wrong`; lora_bucket: `action_type_wrong`
- tokmem_mem: `click`
- gold action:
```json
{
  "action_type": "long_press",
  "x": 561,
  "y": 348
}
```
- target a11y hint:
```json
{
  "text": "Grocery Shopping Updates",
  "center": [
    561.5,
    348.5
  ],
  "distance_px": 0.71
}
```
- tokmem full output:
```text
<MEM_click>Low-level thought: Click on the 'Grocery Shopping Updates' recording to open its details.
action: {"action_type":"click","x":561.5,"y":348.5}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|>
```
- lora full output:
```text
Low-level thought: To share the recording, I need to first access the options menu for the "Grocery Shopping Updates" recording.
action: {"action_type":"click","x":561.5,"y":348.5}<|im_end|><|im_end|>
```

#### routing_wrong idx=2688 image=episode_6346_screenshot_6.png
- gold_type: `long_press`
- tokmem_bucket: `action_type_wrong`; lora_bucket: `action_type_wrong`
- tokmem_mem: `click`
- gold action:
```json
{
  "action_type": "long_press",
  "x": 994,
  "y": 2001
}
```
- target a11y hint:
```json
{
  "text": "Delete",
  "center": [
    994.5,
    2001.5
  ],
  "distance_px": 0.71
}
```
- tokmem full output:
```text
<MEM_click>Low-level thought: Click on the search bar to enter the name of the location you want to search for.
action: {"action_type": "click", "x": 500, "y": 135}<|im_end|>
```
- lora full output:
```text
Low-level thought: I need to search for the timezone of Japan to compare it with France's timezone. I'll input "Japan" into the search bar to find the correct timezone.
action: {"action_type":"input_text","text":"Japan","x":540.0,"y":1506.0}<|im_end|>
```

#### navigate_back bad cases

#### routing_wrong idx=4795 image=episode_3041_screenshot_0.png
- gold_type: `navigate_back`
- tokmem_bucket: `parse_fail`; lora_bucket: `action_type_wrong`
- tokmem_mem: `open_app`
- gold action:
```json
{
  "action_type": "navigate_back"
}
```
- target a11y hint:
```json
{
  "target": "navigate_back",
  "note": "no coordinate target"
}
```
- tokmem full output:
```text
<MEM_open_app>Low-level thought: To browse for a Classic Tiramisu recipe, I need to first open the Tiramisu app.
action: {"action": "open_app", "app_name": "Tiramisu"}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|>
```
- lora full output:
```text
Low-level thought: To find a Classic Tiramisu recipe, I need to first navigate to the Dessert category.
action: {"action_type":"click","x":540.0,"y":1477.5}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|>
```

#### routing_wrong idx=3442 image=episode_229_screenshot_1.png
- gold_type: `navigate_back`
- tokmem_bucket: `action_type_wrong`; lora_bucket: `action_type_wrong`
- tokmem_mem: `click`
- gold action:
```json
{
  "action_type": "navigate_back"
}
```
- target a11y hint:
```json
{
  "target": "navigate_back",
  "note": "no coordinate target"
}
```
- tokmem full output:
```text
<MEM_click>Low-level thought: Click on the 'Test: Fractions- 1' option to view its details.
action: {"action_type": "click", "x": 528.5, "y": 1002.5}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|>
```
- lora full output:
```text
Low-level thought: To track the progress report, I need to access the "Tests" section where progress might be displayed.
action: {"action_type":"click","x":825.0,"y":346.0}<|im_end|><|im_end|><|im_end|>
```

#### routing_wrong idx=1353 image=episode_4414_screenshot_0.png
- gold_type: `navigate_back`
- tokmem_bucket: `parse_fail`; lora_bucket: `action_type_wrong`
- tokmem_mem: `open_app`
- gold action:
```json
{
  "action_type": "navigate_back"
}
```
- target a11y hint:
```json
{
  "target": "navigate_back",
  "note": "no coordinate target"
}
```
- tokmem full output:
```text
<MEM_open_app>Low-level thought: The user wants to search for news about the stock price of Apple. The app is not currently displaying any relevant information for this search.
action: click_on_search_bar()<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|>
```
- lora full output:
```text
Low-level thought: To search for news about the stock price of Apple, I need to first open the Clock app.
action: {"action_type":"open_app", "app_name":"Clock"}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|>
```

### 4. Coord 错误模式

- TokMem type_correct 但 full/coord 错的样本: **1976**

- 其中 click/long_press 且可计算坐标距离的样本: **1587**

- 预测坐标落在 1080x2400 屏幕外: **123 / 1587 (7.75%)**；绝对值大于 10000 的离谱坐标: **1**

| distance_bucket | count | rate_in_coord_distance_subset |
| --- | --- | --- |
| <50px | 102 | 6.43% |
| 50-150px | 20 | 1.26% |
| 150-300px | 16 | 1.01% |
| >300px | 1449 | 91.30% |

- 全量中位偏移 dx: **-70.00px**; dy: **-327.00px**；全量中位距离: **857.14px**

- 屏幕内鲁棒子集: **1464**；平均偏移 dx=**-112.21px**, dy=**-288.02px**；中位偏移 dx=**-51.00px**, dy=**-139.25px**；中位距离=**800.82px**

- 全量方向计数: {"pred_right_of_gold": 596, "pred_above_gold": 918, "pred_left_of_gold": 991, "pred_below_gold": 669}

- 屏幕内方向计数: {"pred_right_of_gold": 592, "pred_above_gold": 796, "pred_left_of_gold": 872, "pred_below_gold": 668}

#### coord typical idx=2385 dist=5718801651534367744.00px image=episode_11840_screenshot_3.png

- gold_xy: (605, 272); pred_xy: (5718801651534368717, 2272.0); dx=5718801651534367744.00; dy=2000.00

- tokmem_mem: `click`

- target a11y hint:

```json
{
  "text": "184",
  "center": [
    870.0,
    272.5
  ],
  "distance_px": 265.0
}
```

- tokmem output:

```text
<MEM_click>Low-level thought: Click on the share icon to share the article.
action: {"action_type": "click", "x": 5718801651534368717, "y": 2272.0}<|im_end|>
```

#### coord typical idx=2348 dist=891.51px image=episode_9168_screenshot_2.png

- gold_xy: (1016, 211); pred_xy: (500.0, 938.0); dx=-516.00; dy=727.00

- tokmem_mem: `click`

- target a11y hint:

```json
{
  "text": "71%",
  "center": [
    967.5,
    64.5
  ],
  "distance_px": 154.32
}
```

- tokmem output:

```text
<MEM_click>Low-level thought: Click on the 'brightness' icon at the bottom of the screen to adjust the brightness of the book.
action: {"action_type": "click", "x": 500.0, "y": 938.0}<|im_end|>
```

#### coord typical idx=83 dist=0.50px image=episode_3128_screenshot_4.png

- gold_xy: (492, 745); pred_xy: (492.5, 745.0); dx=0.50; dy=0.00

- tokmem_mem: `click`

- target a11y hint:

```json
{
  "text": "Date not set",
  "center": [
    492.5,
    745.0
  ],
  "distance_px": 0.5
}
```

- tokmem output:

```text
<MEM_click>LowLevelThought: Click on the 'Due date' field to set the date for the Amazon Sale reminder.
<MEM_click>Action: {"action_type": "click", "x": "492.5", "y": "745.0"}<|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|><|im_end|>
```

## 二、MobiBench bad case 分析

### 5. LoRA 成功任务逐步日志

### 网易云音乐/type3/0

- instruction: 打开网易云音乐，开启漫游随机播放

- success: True; steps: 1; SMR: 100.00%; final_label: DONE


Step 1

- screenshot: 网易云音乐/type3/1/1.jpg -> 网易云音乐/type3/1/2.jpg

- state: START -> DONE

- bbox_hit: `True`; matched_bbox: `[517, 325, 949, 908]`

- raw_output:

```text
Low-level thought: To enable random play in the "相似歌曲漫游" section, I need to click on the "相似歌曲漫游" button.
action: {"action_type":"click","x":652,"y":614}<|im_end|>
```

- converted_action:

```json
{
  "action": "click",
  "parameters": {
    "position_x": 652,
    "position_y": 614
  },
  "reason": "click"
}
```

### 酷狗音乐/type2/0

- instruction: 打开酷狗音乐，查看每日推荐

- success: True; steps: 1; SMR: 100.00%; final_label: DONE


Step 1

- screenshot: 酷狗音乐/type2/1/1.jpg -> 酷狗音乐/type2/1/2.jpg

- state: START -> DONE

- bbox_hit: `True`; matched_bbox: `[482, 583, 889, 1063]`

- raw_output:

```text
Low-level thought: To view the daily recommendations, I will click on the "每日推荐" section.
action: {"action_type":"click","x":603,"y":703}<|im_end|>
```

- converted_action:

```json
{
  "action": "click",
  "parameters": {
    "position_x": 603,
    "position_y": 703
  },
  "reason": "click"
}
```

### 饿了么/type4/0

- instruction: 打开饿了吗，在 学生福利 中认证并领取 “学生认证礼”

- success: True; steps: 2; SMR: 100.00%; final_label: DONE


Step 1

- screenshot: 饿了么/type4/1/1.jpg -> 饿了么/type4/1/3.jpg

- state: START -> 1

- bbox_hit: `True`; matched_bbox: `[485, 386, 715, 643]`

- raw_output:

```text
Low-level thought: To proceed with the task, I need to first open the "学生福利" section where the "学生认证礼" can be claimed.
action: {"action_type":"click","x":523,"y":614}<|im_end|>
```

- converted_action:

```json
{
  "action": "click",
  "parameters": {
    "position_x": 523,
    "position_y": 614
  },
  "reason": "click"
}
```


Step 2

- screenshot: 饿了么/type4/1/3.jpg -> 饿了么/type4/3/8.jpg

- state: 1 -> DONE

- bbox_hit: `True`; matched_bbox: `[0, 0, 1200, 2620]`

- raw_output:

```text
Low-level thought: To proceed with the "学生认证礼" redemption, I will click the "认证并领取" button.
action: {"action_type":"click","x":523,"y":614}<|im_end|>
```

- converted_action:

```json
{
  "action": "click",
  "parameters": {
    "position_x": 523,
    "position_y": 614
  },
  "reason": "click"
}
```

#### 成功原因总结

- 三个任务都非常短，分别为 1/1/2 步。

- 动作类型几乎全是 click，没有长链路输入、滚动或返回。

- LoRA 输出的坐标都直接落入当前 FSM 的 click bbox；没有依赖 target_element grounding。

### 6. LoRA 差一点成功的任务

- State Matching Rate > 50% 且失败的任务数: **0**

- 没有满足 SMR > 50% 但最终失败的 LoRA 任务。

### 7. TokMem vs Base 在 MobiBench 上的对比

| comparison | count |
| --- | --- |
| tokmem_smr > base_smr | 1 |
| tokmem_smr < base_smr | 3 |
| equal | 152 |

- 全量 action 分布:

```json
{
  "base": {
    "converted_action_counts": {
      "wait": 264,
      "click": 426,
      "input": 48,
      "swipe": 10,
      "back": 1
    },
    "mem_token_counts": {},
    "expected_action_type_counts": {
      "click": 745,
      "input": 8,
      "wait": 10,
      "swipe": 8
    },
    "click_when_expected_only_nonclick": 4,
    "expected_only_nonclick_steps": 4,
    "click_when_expected_only_nonclick_rate": 1.0
  },
  "tokmem": {
    "converted_action_counts": {
      "wait": 287,
      "swipe": 375,
      "input": 21,
      "click": 105
    },
    "mem_token_counts": {
      "click": 355,
      "scroll": 375
    },
    "expected_action_type_counts": {
      "click": 788,
      "wait": 10,
      "swipe": 10
    },
    "click_when_expected_only_nonclick": 0,
    "expected_only_nonclick_steps": 0,
    "click_when_expected_only_nonclick_rate": 0.0
  }
}
```

- TokMem 比 Base 更差任务集合上的 TokMem action/routing 分布:

```json
{
  "converted_action_counts": {
    "click": 4,
    "swipe": 9,
    "wait": 4
  },
  "mem_token_counts": {
    "click": 6,
    "scroll": 9
  },
  "expected_action_type_counts": {
    "click": 17
  },
  "click_when_expected_only_nonclick": 0,
  "expected_only_nonclick_steps": 0,
  "click_when_expected_only_nonclick_rate": 0.0
}
```

- routing 偏向 click 的假设：**不成立**。TokMem 全量 mem token 中 `<MEM_scroll>` 多于 `<MEM_click>`，转换后 action 也以 swipe/wait 为主；在 TokMem 比 Base 更差的任务里，FSM 当前状态可用转移全部是 click，但 TokMem 多次 route 到 scroll/swipe，主要问题更像是 scroll 过度触发和 click grounding 缺失，而不是 click 过多。

#### TokMem 明显更差的 3 个任务

### diff task 豆包/type2/0: base_smr=25.00% tokmem_smr=0.00% gap=25.00%

#### base trace

### 豆包/type2/0

- instruction: 打开豆包，问问豆包，今年收益最高的量化策略是什么

- success: False; steps: 5; SMR: 25.00%; final_label: unlabeled


Step 1

- screenshot: 豆包/type2/1/1.jpg -> 豆包/type2/1/2.jpg

- state: START -> unlabeled

- bbox_hit: `True`; matched_bbox: `[0, 324, 1200, 612]`

- raw_output:

```text
action: {"action_type":"click","x":123, "y":456}<|im_end|>
```

- converted_action:

```json
{
  "action": "click",
  "parameters": {
    "position_x": 123,
    "position_y": 456
  },
  "reason": "click"
}
```


Step 2

- screenshot: 豆包/type2/1/2.jpg -> 豆包/type2/1/2.jpg

- state: unlabeled -> unlabeled

- bbox_hit: `n/a`; matched_bbox: `None`

- raw_output:

```text
action: {"action_type":"type","text":"今年收益最高的量化策略是什么"}<|im_end|>
```

- converted_action:

```json
{
  "action": "input",
  "parameters": {
    "text": "今年收益最高的量化策略是什么"
  },
  "reason": "type"
}
```


Step 3

- screenshot: 豆包/type2/1/2.jpg -> 豆包/type2/1/2.jpg

- state: unlabeled -> unlabeled

- bbox_hit: `n/a`; matched_bbox: `None`

- raw_output:

```text
action: {"action_type": "type", "text": "今年收益最高的量化策略是什么"}<|im_end|>
```

- converted_action:

```json
{
  "action": "input",
  "parameters": {
    "text": "今年收益最高的量化策略是什么"
  },
  "reason": "type"
}
```


Step 4

- screenshot: 豆包/type2/1/2.jpg -> 豆包/type2/1/2.jpg

- state: unlabeled -> unlabeled

- bbox_hit: `n/a`; matched_bbox: `None`

- raw_output:

```text
action: {"action_type": "type", "text": "今年收益最高的量化策略是什么"}<|im_end|>
```

- converted_action:

```json
{
  "action": "input",
  "parameters": {
    "text": "今年收益最高的量化策略是什么"
  },
  "reason": "type"
}
```


Step 5

- screenshot: 豆包/type2/1/2.jpg -> 豆包/type2/1/2.jpg

- state: unlabeled -> unlabeled

- bbox_hit: `n/a`; matched_bbox: `None`

- raw_output:

```text
action: {"action_type": "type", "text": "今年收益最高的量化策略是什么"}<|im_end|>
```

- converted_action:

```json
{
  "action": "input",
  "parameters": {
    "text": "今年收益最高的量化策略是什么"
  },
  "reason": "type"
}
```

- stopped: true

#### tokmem trace

### 豆包/type2/0

- instruction: 打开豆包，问问豆包，今年收益最高的量化策略是什么

- success: False; steps: 6; SMR: 0.00%; final_label: START


Step 1

- screenshot: 豆包/type2/1/1.jpg -> 豆包/type2/1/1.jpg

- state: START -> START

- bbox_hit: `n/a`; matched_bbox: `None`

- raw_output:

```text
action: {"action_type":"click","x":123,123}<|im_end|>
```

- converted_action:

```json
{
  "action": "wait",
  "parameters": {},
  "reason": "click_missing_xy"
}
```


Step 2

- screenshot: 豆包/type2/1/1.jpg -> 豆包/type2/1/1.jpg

- state: START -> START

- bbox_hit: `n/a`; matched_bbox: `None`

- raw_output:

```text
<MEM_scroll>action: {"action_type":"scroll","direction":"down"}<|im_end|>
```

- converted_action:

```json
{
  "action": "swipe",
  "parameters": {
    "direction": "down"
  },
  "reason": "scroll"
}
```


Step 3

- screenshot: 豆包/type2/1/1.jpg -> 豆包/type2/1/1.jpg

- state: START -> START

- bbox_hit: `n/a`; matched_bbox: `None`

- raw_output:

```text
<MEM_click>action: {"action_type":"click","x":123,456}<|im_end|>
```

- converted_action:

```json
{
  "action": "wait",
  "parameters": {},
  "reason": "click_missing_xy"
}
```


Step 4

- screenshot: 豆包/type2/1/1.jpg -> 豆包/type2/1/1.jpg

- state: START -> START

- bbox_hit: `n/a`; matched_bbox: `None`

- raw_output:

```text
<MEM_click>action: {"action_type":"click","x":500,500}<|im_end|>
```

- converted_action:

```json
{
  "action": "wait",
  "parameters": {},
  "reason": "click_missing_xy"
}
```


Step 5

- screenshot: 豆包/type2/1/1.jpg -> 豆包/type2/1/1.jpg

- state: START -> START

- bbox_hit: `n/a`; matched_bbox: `None`

- raw_output:

```text
<MEM_scroll>action: {"action_type":"scroll","direction":"down"}<|im_end|>
```

- converted_action:

```json
{
  "action": "swipe",
  "parameters": {
    "direction": "down"
  },
  "reason": "scroll"
}
```


Step 6

- screenshot: 豆包/type2/1/1.jpg -> 豆包/type2/1/1.jpg

- state: START -> START

- bbox_hit: `n/a`; matched_bbox: `None`

- raw_output:

```text
action: {"action_type": "click", "x": 500, 456}<|im_end|>
```

- converted_action:

```json
{
  "action": "wait",
  "parameters": {},
  "reason": "click_missing_xy"
}
```

### diff task 爱奇艺/type8/0: base_smr=12.50% tokmem_smr=0.00% gap=12.50%

#### base trace

### 爱奇艺/type8/0

- instruction: 打开爱奇艺，在电影中查看最热的一部电影，观看后评论“真好看”

- success: False; steps: 8; SMR: 12.50%; final_label: initinput


Step 1

- screenshot: 爱奇艺/type8/1/1.jpg -> 爱奇艺/type8/1/1.jpg

- state: START -> START

- bbox_hit: `n/a`; matched_bbox: `None`

- raw_output:

```text
action: {"action_type":"click","x":705,126}<|im_end|>
```

- converted_action:

```json
{
  "action": "wait",
  "parameters": {},
  "reason": "click_missing_xy"
}
```


Step 2

- screenshot: 爱奇艺/type8/1/1.jpg -> 爱奇艺/type8/1/1.jpg

- state: START -> START

- bbox_hit: `n/a`; matched_bbox: `None`

- raw_output:

```text
action: {"action_type": "click", "x": 705, 126}<|im_end|>
```

- converted_action:

```json
{
  "action": "wait",
  "parameters": {},
  "reason": "click_missing_xy"
}
```


Step 3

- screenshot: 爱奇艺/type8/1/1.jpg -> 爱奇艺/type8/1/1.jpg

- state: START -> START

- bbox_hit: `False`; matched_bbox: `None`

- raw_output:

```text
action: {"action_type": "click", "x": 705, "y": 126}<|im_end|>
```

- converted_action:

```json
{
  "action": "click",
  "parameters": {
    "position_x": 705,
    "position_y": 126
  },
  "reason": "click"
}
```


Step 4

- screenshot: 爱奇艺/type8/1/1.jpg -> 爱奇艺/type8/2/3.jpg

- state: START -> initinput

- bbox_hit: `True`; matched_bbox: `[221, 136, 1021, 253]`

- raw_output:

```text
action: {"action_type":"click","x":741, "y": 210}<|im_end|>
```

- converted_action:

```json
{
  "action": "click",
  "parameters": {
    "position_x": 741,
    "position_y": 210
  },
  "reason": "click"
}
```


Step 5

- screenshot: 爱奇艺/type8/2/3.jpg -> 爱奇艺/type8/2/3.jpg

- state: initinput -> initinput

- bbox_hit: `False`; matched_bbox: `None`

- raw_output:

```text
action: {"action_type":"click","x":123, "y":456}<|im_end|>
```

- converted_action:

```json
{
  "action": "click",
  "parameters": {
    "position_x": 123,
    "position_y": 456
  },
  "reason": "click"
}
```


Step 6

- screenshot: 爱奇艺/type8/2/3.jpg -> 爱奇艺/type8/2/3.jpg

- state: initinput -> initinput

- bbox_hit: `False`; matched_bbox: `None`

- raw_output:

```text
action: {"action_type":"click","x":123,"y":456}<|im_end|>
```

- converted_action:

```json
{
  "action": "click",
  "parameters": {
    "position_x": 123,
    "position_y": 456
  },
  "reason": "click"
}
```


Step 7

- screenshot: 爱奇艺/type8/2/3.jpg -> 爱奇艺/type8/2/3.jpg

- state: initinput -> initinput

- bbox_hit: `False`; matched_bbox: `None`

- raw_output:

```text
action: {"action_type":"click","x":123,"y":456}<|im_end|>
```

- converted_action:

```json
{
  "action": "click",
  "parameters": {
    "position_x": 123,
    "position_y": 456
  },
  "reason": "click"
}
```


Step 8

- screenshot: 爱奇艺/type8/2/3.jpg -> 爱奇艺/type8/2/3.jpg

- state: initinput -> initinput

- bbox_hit: `False`; matched_bbox: `None`

- raw_output:

```text
action: {"action_type": "click", "x": 123, "y": 456}<|im_end|>
```

- converted_action:

```json
{
  "action": "click",
  "parameters": {
    "position_x": 123,
    "position_y": 456
  },
  "reason": "click"
}
```

- stopped: true

#### tokmem trace

### 爱奇艺/type8/0

- instruction: 打开爱奇艺，在电影中查看最热的一部电影，观看后评论“真好看”

- success: False; steps: 6; SMR: 0.00%; final_label: START


Step 1

- screenshot: 爱奇艺/type8/1/1.jpg -> 爱奇艺/type8/1/1.jpg

- state: START -> START

- bbox_hit: `False`; matched_bbox: `None`

- raw_output:

```text
<MEM_click>action: {"action_type":"click","x":702,"y":127}<|im_end|>
```

- converted_action:

```json
{
  "action": "click",
  "parameters": {
    "position_x": 702,
    "position_y": 127
  },
  "reason": "click"
}
```


Step 2

- screenshot: 爱奇艺/type8/1/1.jpg -> 爱奇艺/type8/1/1.jpg

- state: START -> START

- bbox_hit: `False`; matched_bbox: `None`

- raw_output:

```text
<MEM_click>action: {"action_type":"click","x":123,"y":456}<|im_end|>
```

- converted_action:

```json
{
  "action": "click",
  "parameters": {
    "position_x": 123,
    "position_y": 456
  },
  "reason": "click"
}
```


Step 3

- screenshot: 爱奇艺/type8/1/1.jpg -> 爱奇艺/type8/1/1.jpg

- state: START -> START

- bbox_hit: `False`; matched_bbox: `None`

- raw_output:

```text
<MEM_click>action: {"action_type":"click","x":123,"y":456}<|im_end|>
```

- converted_action:

```json
{
  "action": "click",
  "parameters": {
    "position_x": 123,
    "position_y": 456
  },
  "reason": "click"
}
```


Step 4

- screenshot: 爱奇艺/type8/1/1.jpg -> 爱奇艺/type8/1/1.jpg

- state: START -> START

- bbox_hit: `n/a`; matched_bbox: `None`

- raw_output:

```text
<MEM_scroll>action: {"action_type":"scroll","direction":"up"}<|im_end|>
```

- converted_action:

```json
{
  "action": "swipe",
  "parameters": {
    "direction": "up"
  },
  "reason": "scroll"
}
```


Step 5

- screenshot: 爱奇艺/type8/1/1.jpg -> 爱奇艺/type8/1/1.jpg

- state: START -> START

- bbox_hit: `n/a`; matched_bbox: `None`

- raw_output:

```text
<MEM_scroll>action: {"action_type":"scroll","direction":"up"}<|im_end|>
```

- converted_action:

```json
{
  "action": "swipe",
  "parameters": {
    "direction": "up"
  },
  "reason": "scroll"
}
```


Step 6

- screenshot: 爱奇艺/type8/1/1.jpg -> 爱奇艺/type8/1/1.jpg

- state: START -> START

- bbox_hit: `False`; matched_bbox: `None`

- raw_output:

```text
<MEM_click>action: {"action_type":"click","x":123,"y":456}<|im_end|>
```

- converted_action:

```json
{
  "action": "click",
  "parameters": {
    "position_x": 123,
    "position_y": 456
  },
  "reason": "click"
}
```

### diff task QQ/type2/0: base_smr=10.00% tokmem_smr=0.00% gap=10.00%

#### base trace

### QQ/type2/0

- instruction: 在 SJTU正版软件授权交流群 的聊天记录中查找与 vpn 相关的文件

- success: False; steps: 5; SMR: 10.00%; final_label: input1


Step 1

- screenshot: QQ/type2/16/1.jpg -> QQ/type2/16/3.jpg

- state: START -> input1

- bbox_hit: `True`; matched_bbox: `[0, 236, 1080, 398]`

- raw_output:

```text
action: {"action_type":"click","x":499, "y":285}<|im_end|>
```

- converted_action:

```json
{
  "action": "click",
  "parameters": {
    "position_x": 499,
    "position_y": 285
  },
  "reason": "click"
}
```


Step 2

- screenshot: QQ/type2/16/3.jpg -> QQ/type2/16/3.jpg

- state: input1 -> input1

- bbox_hit: `n/a`; matched_bbox: `None`

- raw_output:

```text
action: {"action_type": "type", "text": "vpn"}<|im_end|>
```

- converted_action:

```json
{
  "action": "input",
  "parameters": {
    "text": "vpn"
  },
  "reason": "type"
}
```


Step 3

- screenshot: QQ/type2/16/3.jpg -> QQ/type2/16/3.jpg

- state: input1 -> input1

- bbox_hit: `n/a`; matched_bbox: `None`

- raw_output:

```text
action: {"action_type": "type", "text": "vpn"}<|im_end|>
```

- converted_action:

```json
{
  "action": "input",
  "parameters": {
    "text": "vpn"
  },
  "reason": "type"
}
```


Step 4

- screenshot: QQ/type2/16/3.jpg -> QQ/type2/16/3.jpg

- state: input1 -> input1

- bbox_hit: `n/a`; matched_bbox: `None`

- raw_output:

```text
action: {"action_type": "type", "text": "vpn"}<|im_end|>
```

- converted_action:

```json
{
  "action": "input",
  "parameters": {
    "text": "vpn"
  },
  "reason": "type"
}
```


Step 5

- screenshot: QQ/type2/16/3.jpg -> QQ/type2/16/3.jpg

- state: input1 -> input1

- bbox_hit: `n/a`; matched_bbox: `None`

- raw_output:

```text
action: {"action_type": "type", "text": "vpn"}<|im_end|>
```

- converted_action:

```json
{
  "action": "input",
  "parameters": {
    "text": "vpn"
  },
  "reason": "type"
}
```

- stopped: true

#### tokmem trace

### QQ/type2/0

- instruction: 在 SJTU正版软件授权交流群 的聊天记录中查找与 vpn 相关的文件

- success: False; steps: 5; SMR: 0.00%; final_label: START


Step 1

- screenshot: QQ/type2/16/1.jpg -> QQ/type2/16/1.jpg

- state: START -> START

- bbox_hit: `n/a`; matched_bbox: `None`

- raw_output:

```text
<MEM_scroll>action: {"action_type":"scroll","direction":"up"}<|im_end|>
```

- converted_action:

```json
{
  "action": "swipe",
  "parameters": {
    "direction": "up"
  },
  "reason": "scroll"
}
```


Step 2

- screenshot: QQ/type2/16/1.jpg -> QQ/type2/16/1.jpg

- state: START -> START

- bbox_hit: `n/a`; matched_bbox: `None`

- raw_output:

```text
<MEM_scroll>action: {"action_type":"scroll","direction":"down"}<|im_end|>
```

- converted_action:

```json
{
  "action": "swipe",
  "parameters": {
    "direction": "down"
  },
  "reason": "scroll"
}
```


Step 3

- screenshot: QQ/type2/16/1.jpg -> QQ/type2/16/1.jpg

- state: START -> START

- bbox_hit: `n/a`; matched_bbox: `None`

- raw_output:

```text
<MEM_scroll>action: {"action_type":"scroll","direction":"down"}<|im_end|>
```

- converted_action:

```json
{
  "action": "swipe",
  "parameters": {
    "direction": "down"
  },
  "reason": "scroll"
}
```


Step 4

- screenshot: QQ/type2/16/1.jpg -> QQ/type2/16/1.jpg

- state: START -> START

- bbox_hit: `n/a`; matched_bbox: `None`

- raw_output:

```text
<MEM_scroll>action: {"action_type":"scroll","direction":"down"}<|im_end|>
```

- converted_action:

```json
{
  "action": "swipe",
  "parameters": {
    "direction": "down"
  },
  "reason": "scroll"
}
```


Step 5

- screenshot: QQ/type2/16/1.jpg -> QQ/type2/16/1.jpg

- state: START -> START

- bbox_hit: `n/a`; matched_bbox: `None`

- raw_output:

```text
<MEM_scroll>action: {"action_type":"scroll","direction":"down"}<|im_end|>
```

- converted_action:

```json
{
  "action": "swipe",
  "parameters": {
    "direction": "down"
  },
  "reason": "scroll"
}
```

- stopped: true

## 三、汇总与 token 设计启示

### 根因总结

- AC: TokMem 错但 LoRA 对的样本数为 **1529**；主要应关注 routing、action type 与坐标/参数三类错误的组合。

- AC: TokMem 对但 LoRA 错的样本数为 **528**；其中 type 动作占 **58** 个。

- MobiBench: TokMem 相比 Base，SMR 更高/更低/持平任务数分别为 **1 / 3 / 152**。

- MobiBench: LoRA 成功样本都属于短链路、单一 click、bbox 命中明确的任务；长链路中文 UI、搜索输入和滚动任务仍不稳定。

### 设计启示

- **拆分 click token**：AC 的 TokMem 特有失败里 coord_wrong 占比较高，MobiBench 也大量表现为 click 坐标未命中 bbox。 这说明单个 `<MEM_click>` 同时承担“找入口 / 点列表项 / 点按钮 / 点文本 / 点底部 tab”等多种角色，建议拆成 `<MEM_click_nav>`、`<MEM_click_text>`、`<MEM_click_button>`、`<MEM_click_list_item>` 等。

- **增加 role token**：wait / navigate_back / long_press 的 routing 很差，且 MobiBench 中模型常把任务理解成“已完成”或重复同一动作。 建议加入状态角色 token，例如 `<ROLE_start>`、`<ROLE_search_box>`、`<ROLE_result_list>`、`<ROLE_confirm>`、`<ROLE_done_check>`， 把动作类型选择和当前 UI 角色绑定起来。

- **参数 token 或坐标约束**：TokMem 能改善格式和 action type，但坐标/参数仍落后 LoRA；需要把坐标生成从动作 token 中解耦， 加入 bbox/element-aware 的训练目标，或在解码后用 a11y/视觉 grounding 校正坐标。

- **低频动作重采样**：wait、long_press、navigate_back 在 AC 中 route accuracy 很低；训练时应对低频动作做过采样或引入 contrastive routing loss。
