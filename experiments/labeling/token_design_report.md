# Token design auto-label report

Kept records: 23714
Dropped non-AC records: 210
Uncertain role records: 0

Note: bank mode follows the full role rule set, which yields 7 ACT tokens + 6 ROLE tokens = 13 special tokens.

## Family distribution

| family | count |
|---|---:|
| click | 17946 |
| open_app | 2060 |
| type | 1510 |
| scroll | 1228 |
| navigate_back | 686 |
| long_press | 212 |
| wait | 72 |

## Flat token distribution

| token | count |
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

## Bank role distribution

| token | count |
|---|---:|
| `<ROLE_select>` | 8038 |
| `<ROLE_navigate>` | 7328 |
| `<ROLE_enter>` | 2473 |
| `<ROLE_explore>` | 1228 |
| `<ROLE_confirm>` | 1115 |
| `<ROLE_search>` | 502 |

## Bank pair distribution

| pair | count |
|---|---:|
| `<ACT_click><ROLE_select>` | 8038 |
| `<ACT_click><ROLE_navigate>` | 7328 |
| `<ACT_open_app>` | 2060 |
| `<ACT_click><ROLE_enter>` | 1465 |
| `<ACT_scroll><ROLE_explore>` | 1228 |
| `<ACT_click><ROLE_confirm>` | 1115 |
| `<ACT_type><ROLE_enter>` | 1008 |
| `<ACT_navigate_back>` | 686 |
| `<ACT_type><ROLE_search>` | 502 |
| `<ACT_long_press>` | 212 |
| `<ACT_wait>` | 72 |
