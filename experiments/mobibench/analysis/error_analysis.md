# MobiBench Error Analysis



## LoRA successful tasks

### lora: 网易云音乐/type3/0
- instruction: 打开网易云音乐，开启漫游随机播放
- success: True; steps: 1; state_score: 100.0000; final_label: DONE

Step 1
- screenshot: 网易云音乐/type3/1/1.jpg -> 网易云音乐/type3/1/2.jpg
- state: START -> DONE
- raw_output: `Low-level thought: To enable random play in the "相似歌曲漫游" section, I need to click on the "相似歌曲漫游" button.
action: {"action_type":"click","x":652,"y":614}<|im_end|>`
- parsed_ac_action: `{"action_type": "click", "x": 652, "y": 614}`
- converted_action: `{"action": "click", "parameters": {"position_x": 652, "position_y": 614}, "reason": "click"}`

### lora: 酷狗音乐/type2/0
- instruction: 打开酷狗音乐，查看每日推荐
- success: True; steps: 1; state_score: 100.0000; final_label: DONE

Step 1
- screenshot: 酷狗音乐/type2/1/1.jpg -> 酷狗音乐/type2/1/2.jpg
- state: START -> DONE
- raw_output: `Low-level thought: To view the daily recommendations, I will click on the "每日推荐" section.
action: {"action_type":"click","x":603,"y":703}<|im_end|>`
- parsed_ac_action: `{"action_type": "click", "x": 603, "y": 703}`
- converted_action: `{"action": "click", "parameters": {"position_x": 603, "position_y": 703}, "reason": "click"}`

### lora: 饿了么/type4/0
- instruction: 打开饿了吗，在 学生福利 中认证并领取 “学生认证礼”
- success: True; steps: 2; state_score: 100.0000; final_label: DONE

Step 1
- screenshot: 饿了么/type4/1/1.jpg -> 饿了么/type4/1/3.jpg
- state: START -> 1
- raw_output: `Low-level thought: To proceed with the task, I need to first open the "学生福利" section where the "学生认证礼" can be claimed.
action: {"action_type":"click","x":523,"y":614}<|im_end|>`
- parsed_ac_action: `{"action_type": "click", "x": 523, "y": 614}`
- converted_action: `{"action": "click", "parameters": {"position_x": 523, "position_y": 614}, "reason": "click"}`

Step 2
- screenshot: 饿了么/type4/1/3.jpg -> 饿了么/type4/3/8.jpg
- state: 1 -> DONE
- raw_output: `Low-level thought: To proceed with the "学生认证礼" redemption, I will click the "认证并领取" button.
action: {"action_type":"click","x":523,"y":614}<|im_end|>`
- parsed_ac_action: `{"action_type": "click", "x": 523, "y": 614}`
- converted_action: `{"action": "click", "parameters": {"position_x": 523, "position_y": 614}, "reason": "click"}`


## Base random failed tasks

### base: 多邻国/type1/0
- instruction: 打开多邻国，查看我的当前学习进度的最新进展
- success: False; steps: 6; state_score: 0.0000; final_label: START
- failure_category: action type 错（该 swipe 却 click）
- reason: 第 1 步执行 wait 后无状态变化；该状态需要的动作类型或参数与预测不匹配。

Step 1
- screenshot: 多邻国/type1/1/1.jpg -> 多邻国/type1/1/1.jpg
- state: START -> START
- raw_output: `action: {"action_type":"click","x":100, 928}<|im_end|>`
- parsed_ac_action: `{"action_type": "click"}`
- converted_action: `{"action": "wait", "parameters": {}, "reason": "click_missing_xy"}`

Step 2
- screenshot: 多邻国/type1/1/1.jpg -> 多邻国/type1/1/1.jpg
- state: START -> START
- raw_output: `action: {"action_type": "click", "x": 499, 456}<|im_end|>`
- parsed_ac_action: `{"action_type": "click"}`
- converted_action: `{"action": "wait", "parameters": {}, "reason": "click_missing_xy"}`

Step 3
- screenshot: 多邻国/type1/1/1.jpg -> 多邻国/type1/1/1.jpg
- state: START -> START
- raw_output: `The user wants to check their current learning progress in Duolingo. The screenshot shows the current stage as "第1阶段, 第1部分 点食物和饮料" (Stage 1, Part 1: Pointing to Food and Drinks) with a green progress bar indicating completion. The user has already completed 3 out of 4 steps (as shown by the 3 stars below the owl character). The next step is to view the current learning progress, which is already displayed on the screen.

Since the user's goal is to view their current learning progress, and the progress is already visible, no further action is required`
- parsed_ac_action: `null`
- converted_action: `{"action": "wait", "parameters": {}, "reason": "parse_fail"}`

Step 4
- screenshot: 多邻国/type1/1/1.jpg -> 多邻国/type1/1/1.jpg
- state: START -> START
- raw_output: `action: {"action_type": "click", "x": 623, 74}<|im_end|>`
- parsed_ac_action: `{"action_type": "click"}`
- converted_action: `{"action": "wait", "parameters": {}, "reason": "click_missing_xy"}`

Step 5
- screenshot: 多邻国/type1/1/1.jpg -> 多邻国/type1/1/1.jpg
- state: START -> START
- raw_output: `action: {"action_type": "click", "x": 499, 456}<|im_end|>`
- parsed_ac_action: `{"action_type": "click"}`
- converted_action: `{"action": "wait", "parameters": {}, "reason": "click_missing_xy"}`

Step 6
- screenshot: 多邻国/type1/1/1.jpg -> 多邻国/type1/1/1.jpg
- state: START -> START
- raw_output: `action: {"action_type":"click","x":499, 456}<|im_end|>`
- parsed_ac_action: `{"action_type": "click"}`
- converted_action: `{"action": "wait", "parameters": {}, "reason": "click_missing_xy"}`

### base: bilibili/type3/0
- instruction: 在b站搜一下up主小潮院长
- success: False; steps: 6; state_score: 0.0000; final_label: START
- failure_category: done 时机错误
- reason: 连续重复动作达到阈值后停止，最后状态 START 未到 DONE。

Step 1
- screenshot: bilibili/type3/1/1.jpg -> bilibili/type3/1/1.jpg
- state: START -> START
- raw_output: `action: {"action_type":"click","x":458,76}<|im_end|>`
- parsed_ac_action: `{"action_type": "click"}`
- converted_action: `{"action": "wait", "parameters": {}, "reason": "click_missing_xy"}`

Step 2
- screenshot: bilibili/type3/1/1.jpg -> bilibili/type3/1/1.jpg
- state: START -> START
- raw_output: `action: {"action_type": "click", "x": 458, "y": 78}<|im_end|>`
- parsed_ac_action: `{"action_type": "click", "x": 458, "y": 78}`
- converted_action: `{"action": "click", "parameters": {"position_x": 458, "position_y": 78}, "reason": "click"}`

Step 3
- screenshot: bilibili/type3/1/1.jpg -> bilibili/type3/1/1.jpg
- state: START -> START
- raw_output: `action: {"action_type": "type", "text": "小潮院长"}<|im_end|>`
- parsed_ac_action: `{"action_type": "type", "text": "小潮院长"}`
- converted_action: `{"action": "input", "parameters": {"text": "小潮院长"}, "reason": "type"}`

Step 4
- screenshot: bilibili/type3/1/1.jpg -> bilibili/type3/1/1.jpg
- state: START -> START
- raw_output: `action: {"action_type": "type", "text": "小潮院长"}<|im_end|>`
- parsed_ac_action: `{"action_type": "type", "text": "小潮院长"}`
- converted_action: `{"action": "input", "parameters": {"text": "小潮院长"}, "reason": "type"}`

Step 5
- screenshot: bilibili/type3/1/1.jpg -> bilibili/type3/1/1.jpg
- state: START -> START
- raw_output: `action: {"action_type": "type", "text": "小潮院长"}<|im_end|>`
- parsed_ac_action: `{"action_type": "type", "text": "小潮院长"}`
- converted_action: `{"action": "input", "parameters": {"text": "小潮院长"}, "reason": "type"}`

Step 6
- screenshot: bilibili/type3/1/1.jpg -> bilibili/type3/1/1.jpg
- state: START -> START
- raw_output: `action: {"action_type": "type", "text": "小潮院长"}<|im_end|>`
- parsed_ac_action: `{"action_type": "type", "text": "小潮院长"}`
- converted_action: `{"action": "input", "parameters": {"text": "小潮院长"}, "reason": "type"}`
- stopped: true

### base: 爱奇艺/type1/0
- instruction: 打开爱奇艺，搜索黑镜，并播放相关视频
- success: False; steps: 6; state_score: 0.0000; final_label: START
- failure_category: action type 错（该 swipe 却 click）
- reason: 第 1 步执行 wait 后无状态变化；该状态需要的动作类型或参数与预测不匹配。

Step 1
- screenshot: 爱奇艺/type1/1/1.jpg -> 爱奇艺/type1/1/1.jpg
- state: START -> START
- raw_output: `action: {"action_type":"click","x":446,70}<|im_end|>`
- parsed_ac_action: `{"action_type": "click"}`
- converted_action: `{"action": "wait", "parameters": {}, "reason": "click_missing_xy"}`

Step 2
- screenshot: 爱奇艺/type1/1/1.jpg -> 爱奇艺/type1/1/1.jpg
- state: START -> START
- raw_output: `action: {"action_type": "type", "text": "黑镜"}<|im_end|>`
- parsed_ac_action: `{"action_type": "type", "text": "黑镜"}`
- converted_action: `{"action": "input", "parameters": {"text": "黑镜"}, "reason": "type"}`

Step 3
- screenshot: 爱奇艺/type1/1/1.jpg -> 爱奇艺/type1/1/1.jpg
- state: START -> START
- raw_output: `action: {"action_type": "click", "x": 788, "y": 70}<|im_end|>`
- parsed_ac_action: `{"action_type": "click", "x": 788, "y": 70}`
- converted_action: `{"action": "click", "parameters": {"position_x": 788, "position_y": 70}, "reason": "click"}`

Step 4
- screenshot: 爱奇艺/type1/1/1.jpg -> 爱奇艺/type1/1/1.jpg
- state: START -> START
- raw_output: `action: {"action_type": "wait", "x": 500, "y": 500}<|im_end|>`
- parsed_ac_action: `{"action_type": "wait", "x": 500, "y": 500}`
- converted_action: `{"action": "wait", "parameters": {}, "reason": "wait"}`

Step 5
- screenshot: 爱奇艺/type1/1/1.jpg -> 爱奇艺/type1/1/1.jpg
- state: START -> START
- raw_output: `action: {"action_type": "click", "x": 788, "y": 70}<|im_end|>`
- parsed_ac_action: `{"action_type": "click", "x": 788, "y": 70}`
- converted_action: `{"action": "click", "parameters": {"position_x": 788, "position_y": 70}, "reason": "click"}`

Step 6
- screenshot: 爱奇艺/type1/1/1.jpg -> 爱奇艺/type1/1/1.jpg
- state: START -> START
- raw_output: `action: {"action_type": "type", "text": "黑镜"}<|im_end|>`
- parsed_ac_action: `{"action_type": "type", "text": "黑镜"}`
- converted_action: `{"action": "input", "parameters": {"text": "黑镜"}, "reason": "type"}`


## LoRA random failed tasks

### lora: 淘宝/type2/0
- instruction: 打开淘宝，查看我关注的店铺列表
- success: False; steps: 5; state_score: 0.0000; final_label: START
- failure_category: done 时机错误
- reason: 连续重复动作达到阈值后停止，最后状态 START 未到 DONE。

Step 1
- screenshot: 淘宝/type2/1/1.jpg -> 淘宝/type2/1/1.jpg
- state: START -> START
- raw_output: `Low-level thought: To view the list of followed stores, I need to click on the "关注" button.
action: {"action_type":"click","x":92,"y":456}<|im_end|>`
- parsed_ac_action: `{"action_type": "click", "x": 92, "y": 456}`
- converted_action: `{"action": "click", "parameters": {"position_x": 92, "position_y": 456}, "reason": "click"}`

Step 2
- screenshot: 淘宝/type2/1/1.jpg -> 淘宝/type2/1/1.jpg
- state: START -> START
- raw_output: `Low-level thought: To view the list of followed stores, I need to click on the "关注" button.
action: {"action_type":"click","x":923,"y":234}<|im_end|>`
- parsed_ac_action: `{"action_type": "click", "x": 923, "y": 234}`
- converted_action: `{"action": "click", "parameters": {"position_x": 923, "position_y": 234}, "reason": "click"}`

Step 3
- screenshot: 淘宝/type2/1/1.jpg -> 淘宝/type2/1/1.jpg
- state: START -> START
- raw_output: `Low-level thought: To view the list of followed stores, I need to click on the "关注" button.
action: {"action_type":"click","x":923,"y":234}<|im_end|>`
- parsed_ac_action: `{"action_type": "click", "x": 923, "y": 234}`
- converted_action: `{"action": "click", "parameters": {"position_x": 923, "position_y": 234}, "reason": "click"}`

Step 4
- screenshot: 淘宝/type2/1/1.jpg -> 淘宝/type2/1/1.jpg
- state: START -> START
- raw_output: `Low-level thought: To view the list of followed stores, I need to click on the "关注" button.
action: {"action_type":"click","x":923,"y":234}<|im_end|>`
- parsed_ac_action: `{"action_type": "click", "x": 923, "y": 234}`
- converted_action: `{"action": "click", "parameters": {"position_x": 923, "position_y": 234}, "reason": "click"}`

Step 5
- screenshot: 淘宝/type2/1/1.jpg -> 淘宝/type2/1/1.jpg
- state: START -> START
- raw_output: `Low-level thought: To view the list of followed stores, I need to click on the "关注" button.
action: {"action_type":"click","x":923,"y":234}<|im_end|>`
- parsed_ac_action: `{"action_type": "click", "x": 923, "y": 234}`
- converted_action: `{"action": "click", "parameters": {"position_x": 923, "position_y": 234}, "reason": "click"}`
- stopped: true

### lora: 携程/type6/0
- instruction: 打开携程，帮我订一个上海外滩附近的12月24日至12月25日的价格不超过400元的酒店，需要带早餐
- success: False; steps: 6; state_score: 0.0000; final_label: START
- failure_category: 坐标偏移（点错位置）
- reason: 第 1 步 click {'position_x': 258, 'position_y': 419} 后仍停在 START；坐标未命中当前 FSM 的可转移 bbox。

Step 1
- screenshot: 携程/type6/1/1.jpg -> 携程/type6/1/1.jpg
- state: START -> START
- raw_output: `Low-level thought: To find a hotel in Shanghai near the Bund with specific dates and price constraints, I need to start by clicking on the "上海的酒店" search bar to input the search criteria.
action: {"action_type":"click","x":258.0,"y":419.0}<|im_end|>`
- parsed_ac_action: `{"action_type": "click", "x": 258.0, "y": 419.0}`
- converted_action: `{"action": "click", "parameters": {"position_x": 258, "position_y": 419}, "reason": "click"}`

Step 2
- screenshot: 携程/type6/1/1.jpg -> 携程/type6/1/1.jpg
- state: START -> START
- raw_output: `Low-level thought: To find a hotel in Shanghai near the Bund with specific dates and price constraints, I need to use the search bar to input the query.
action: {"action_type":"type","x":258.0,"y":419.0}<|im_end|>`
- parsed_ac_action: `{"action_type": "type", "x": 258.0, "y": 419.0}`
- converted_action: `{"action": "input", "parameters": {"text": ""}, "reason": "type"}`

Step 3
- screenshot: 携程/type6/1/1.jpg -> 携程/type6/1/1.jpg
- state: START -> START
- raw_output: `Low-level thought: To find a hotel near Shanghai Bund with the specified criteria, I need to use the search bar to input the search criteria.
action: {"action_type":"click","x":258.0,"y":419.0}<|im_end|>`
- parsed_ac_action: `{"action_type": "click", "x": 258.0, "y": 419.0}`
- converted_action: `{"action": "click", "parameters": {"position_x": 258, "position_y": 419}, "reason": "click"}`

Step 4
- screenshot: 携程/type6/1/1.jpg -> 携程/type6/1/1.jpg
- state: START -> START
- raw_output: `Low-level thought: I need to search for hotels in Shanghai using the search bar to find options near the Bund with the specified dates and price range.
action: {"action_type":"type","x":258.0,"y":419.0}<|im_end|>`
- parsed_ac_action: `{"action_type": "type", "x": 258.0, "y": 419.0}`
- converted_action: `{"action": "input", "parameters": {"text": ""}, "reason": "type"}`

Step 5
- screenshot: 携程/type6/1/1.jpg -> 携程/type6/1/1.jpg
- state: START -> START
- raw_output: `Low-level thought: I need to search for hotels in Shanghai to find one near the Bund with the specified dates and price range.
action: {"action_type":"type","x":258.0,"y":419.0}<|im_end|>`
- parsed_ac_action: `{"action_type": "type", "x": 258.0, "y": 419.0}`
- converted_action: `{"action": "input", "parameters": {"text": ""}, "reason": "type"}`

Step 6
- screenshot: 携程/type6/1/1.jpg -> 携程/type6/1/1.jpg
- state: START -> START
- raw_output: `Low-level thought: I need to search for hotels in Shanghai to find one near the Bund with the specified dates and price range.
action: {"action_type":"type","x":258.0,"y":419.0}<|im_end|>`
- parsed_ac_action: `{"action_type": "type", "x": 258.0, "y": 419.0}`
- converted_action: `{"action": "input", "parameters": {"text": ""}, "reason": "type"}`

### lora: 小红书/type3/0
- instruction: 帮我搜索博主‘影视飓风’，并查看ta发布的第一条内容
- success: False; steps: 6; state_score: 0.0000; final_label: START
- failure_category: 坐标偏移（点错位置）
- reason: 第 1 步 click {'position_x': 966, 'position_y': 456} 后仍停在 START；坐标未命中当前 FSM 的可转移 bbox。

Step 1
- screenshot: 小红书/type3/1/1.jpg -> 小红书/type3/1/1.jpg
- state: START -> START
- raw_output: `Low-level thought: To search for the blogger '影视飓风', I need to click on the search icon to initiate the search process.
action: {"action_type":"click","x":966.0,"y":456.0}<|im_end|>`
- parsed_ac_action: `{"action_type": "click", "x": 966.0, "y": 456.0}`
- converted_action: `{"action": "click", "parameters": {"position_x": 966, "position_y": 456}, "reason": "click"}`

Step 2
- screenshot: 小红书/type3/1/1.jpg -> 小红书/type3/1/1.jpg
- state: START -> START
- raw_output: `Low-level thought: I need to search for the blogger "影视飓风" to proceed with the task. The search icon is visible on the screen.
action: {"action_type":"click","x":966.0,"y":456.0}<|im_end|>`
- parsed_ac_action: `{"action_type": "click", "x": 966.0, "y": 456.0}`
- converted_action: `{"action": "click", "parameters": {"position_x": 966, "position_y": 456}, "reason": "click"}`

Step 3
- screenshot: 小红书/type3/1/1.jpg -> 小红书/type3/1/1.jpg
- state: START -> START
- raw_output: `Low-level thought: To search for the blogger '影视飓风', I need to click on the search icon to initiate the search process.
action: {"action_type":"click","x":966.0,"y":456.0}<|im_end|>`
- parsed_ac_action: `{"action_type": "click", "x": 966.0, "y": 456.0}`
- converted_action: `{"action": "click", "parameters": {"position_x": 966, "position_y": 456}, "reason": "click"}`

Step 4
- screenshot: 小红书/type3/1/1.jpg -> 小红书/type3/1/1.jpg
- state: START -> START
- raw_output: `Low-level thought: I need to scroll down to find the search bar and search for the blogger "影视飓风."
action: {"action_type":"scroll","direction":"down"}<|im_end|>`
- parsed_ac_action: `{"action_type": "scroll", "direction": "down"}`
- converted_action: `{"action": "swipe", "parameters": {"direction": "down"}, "reason": "scroll"}`

Step 5
- screenshot: 小红书/type3/1/1.jpg -> 小红书/type3/1/1.jpg
- state: START -> START
- raw_output: `Low-level thought: I need to click on the search icon to initiate a search for the blogger "影视飓风."
action: {"action_type":"click","x":966.0,"y":456.0}<|im_end|>`
- parsed_ac_action: `{"action_type": "click", "x": 966.0, "y": 456.0}`
- converted_action: `{"action": "click", "parameters": {"position_x": 966, "position_y": 456}, "reason": "click"}`

Step 6
- screenshot: 小红书/type3/1/1.jpg -> 小红书/type3/1/1.jpg
- state: START -> START
- raw_output: `Low-level thought: I need to click on the search icon to initiate a search for the blogger "影视飓风."
action: {"action_type":"click","x":966.0,"y":456.0}<|im_end|>`
- parsed_ac_action: `{"action_type": "click", "x": 966.0, "y": 456.0}`
- converted_action: `{"action": "click", "parameters": {"position_x": 966, "position_y": 456}, "reason": "click"}`
