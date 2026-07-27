# AC High Failure Analysis

Total steps: 7708

## Error Buckets

| mode | bucket | count | rate |
| --- | --- | --- | --- |
| base | parse_fail | 5133 | 66.59% |
| base | action_type_wrong | 473 | 6.14% |
| base | coord_wrong | 1131 | 14.67% |
| base | correct | 971 | 12.60% |
| tokmem | parse_fail | 249 | 3.23% |
| tokmem | action_type_wrong | 2093 | 27.15% |
| tokmem | coord_wrong | 1976 | 25.64% |
| tokmem | correct | 3390 | 43.98% |
| lora | parse_fail | 10 | 0.13% |
| lora | action_type_wrong | 1899 | 24.64% |
| lora | coord_wrong | 1408 | 18.27% |
| lora | correct | 4391 | 56.97% |

## Base Parse-Fail -> TokMem

| tokmem_bucket | count | rate within base parse_fail |
| --- | --- | --- |
| parse_fail | 246 | 4.79% |
| action_type_wrong | 1531 | 29.83% |
| coord_wrong | 1357 | 26.44% |
| correct | 1999 | 38.94% |

Unlock rate: 95.21% (4887/5133); direct fix rate: 38.94% (1999/5133).

## TokMem vs LoRA Type/Coord Gap

| mode | type_correct | type_accuracy | coord_accuracy_given_type_correct | full_correct | Step-SR |
| --- | --- | --- | --- | --- | --- |
| tokmem | 5366 | 69.62% | 63.18% | 3390 | 43.98% |
| lora | 5799 | 75.23% | 75.72% | 4391 | 56.97% |

LoRA - TokMem Step-SR gap decomposition: parse_fail 3.10%, action_type_wrong 2.52%, coord/param_wrong 7.37%; total 12.99%.

## Per-Action Step-SR

| gold_action_type | total | base | tokmem | lora |
| --- | --- | --- | --- | --- |
| click | 4598 | 13.14% | 49.17% | 61.85% |
| type | 569 | 40.77% | 75.92% | 71.88% |
| scroll | 1138 | 10.90% | 49.03% | 56.77% |
| open_app | 554 | 0.00% | 19.13% | 54.15% |
| navigate_back | 315 | 3.49% | 9.52% | 21.90% |
| long_press | 7 | 0.00% | 0.00% | 14.29% |
| wait | 527 | 0.00% | 0.57% | 23.15% |

## TokMem Routing Errors

| gold_action_type | total | route_accuracy | route_error | top_wrong_routes |
| --- | --- | --- | --- | --- |
| click | 4598 | 86.41% | 13.59% | [{"pred_route": "type", "count": 370, "rate": 0.08046976946498477}, {"pred_route": "scroll", "count": 145, "rate": 0.03153545019573728}, {"pred_route": "long_press", "count": 56, "rate": 0.012179208351457155}] |
| type | 569 | 90.33% | 9.67% | [{"pred_route": "click", "count": 51, "rate": 0.08963093145869948}, {"pred_route": "long_press", "count": 3, "rate": 0.005272407732864675}, {"pred_route": "scroll", "count": 1, "rate": 0.0017574692442882249}] |
| scroll | 1138 | 57.21% | 42.79% | [{"pred_route": "click", "count": 469, "rate": 0.4121265377855888}, {"pred_route": "navigate_back", "count": 12, "rate": 0.01054481546572935}, {"pred_route": "type", "count": 6, "rate": 0.005272407732864675}] |
| open_app | 554 | 46.57% | 53.43% | [{"pred_route": "click", "count": 243, "rate": 0.43862815884476536}, {"pred_route": "type", "count": 27, "rate": 0.048736462093862815}, {"pred_route": "scroll", "count": 18, "rate": 0.032490974729241874}] |
| navigate_back | 315 | 12.70% | 87.30% | [{"pred_route": "click", "count": 227, "rate": 0.7206349206349206}, {"pred_route": "open_app", "count": 21, "rate": 0.06666666666666667}, {"pred_route": "scroll", "count": 18, "rate": 0.05714285714285714}] |
| long_press | 7 | 14.29% | 85.71% | [{"pred_route": "click", "count": 6, "rate": 0.8571428571428571}] |
| wait | 527 | 8.54% | 91.46% | [{"pred_route": "click", "count": 308, "rate": 0.5844402277039848}, {"pred_route": "navigate_back", "count": 62, "rate": 0.11764705882352941}, {"pred_route": "scroll", "count": 44, "rate": 0.08349146110056926}] |

## TokMem Routing Confusion Matrix

| gold\pred | click | type | scroll | open_app | navigate_back | long_press | wait |
| --- | --- | --- | --- | --- | --- | --- | --- |
| click | 3973 | 370 | 145 | 25 | 25 | 56 | 4 |
| type | 51 | 514 | 1 | 0 | 0 | 3 | 0 |
| scroll | 469 | 6 | 651 | 0 | 12 | 0 | 0 |
| open_app | 243 | 27 | 18 | 258 | 8 | 0 | 0 |
| navigate_back | 227 | 8 | 18 | 21 | 40 | 0 | 1 |
| long_press | 6 | 0 | 0 | 0 | 0 | 1 | 0 |
| wait | 308 | 34 | 44 | 29 | 62 | 5 | 45 |
