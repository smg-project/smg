# Comparative tokenizer benchmark: this run
Written by `report.py` from the raw lines of `run.py run` and `ext.py`; README.md says what a cell measures.

## Encode, cold (SMG ns per token; in brackets the margin in % vs fastokens / gigatoken / tokenizers / v1 / tiktoken-rs)
| family | vocabulary | 256 | 2k | 32k | 128k | 500k | 1m |
|---|---|---|---|---|---|---|---|
| DeepSeek V4.1 | byte-level BPE | 127.8 (-48 / -1 / +1234 / +8 / -) | 94.0 (-42 / +13 / +1516 / +1 / -) | 58.9 (-18 / +55 / +2726 / +58 / -) | 49.8 (-16 / +61 / +3623 / +93 / -) | 35.1 (-6 / +52 / +5080 / +180 / -) | 28.2 (-7 / +48 / +6466 / +237 / -) |
| DeepSeek V3.2 | byte-level BPE | 120.5 (-32 / +9 / +1319 / +13 / -) | 94.5 (-40 / +10 / +1523 / +3 / -) | 58.3 (-19 / +68 / +2778 / +59 / -) | 47.8 (+3 / +71 / +3745 / +99 / -) | 35.4 (-5 / +50 / +5229 / +175 / -) | 28.2 (+1 / +43 / +6345 / +252 / -) |
| Llama 3.2 | byte-level BPE | 112.9 (-36 / -13 / +1117 / +26 / -) | 90.7 (-38 / -15 / +1221 / +2 / -) | 73.0 (-40 / +11 / +2190 / +23 / -) | 45.1 (-16 / +40 / +3593 / +84 / -) | 34.1 (-21 / +23 / +4556 / +140 / -) | 27.4 (-17 / +14 / +5747 / +200 / -) |
| Llama 4 | byte-level BPE | 125.4 (-35 / -26 / +1042 / +0 / -) | 121.1 (-34 / -4 / +1051 / +3 / -) | 73.5 (-14 / +36 / +2670 / +51 / -) | 62.9 (-9 / +33 / +3020 / +78 / -) | 44.1 (+0 / +25 / +3891 / +158 / -) | 31.6 (+15 / +22 / +5309 / +251 / -) |
| gpt-oss | byte-level BPE | 111.1 (-28 / -24 / +1227 / +13 / +281) | 96.2 (-21 / +38 / +1311 / +45 / +249) | 61.0 (-6 / +53 / +3194 / +119 / +375) | 53.4 (+1 / +47 / +3530 / +109 / +482) | 37.8 (+4 / +36 / +4142 / +181 / +685) | 30.5 (+15 / +23 / +5186 / +274 / +934) |
| Qwen 3.6 | byte-level BPE | 112.4 (-20 / -12 / +1709 / +195 / -) | 92.3 (-6 / -1 / +1728 / +176 / -) | 56.4 (-6 / +78 / +3500 / +341 / -) | 53.8 (-3 / +70 / +3698 / +395 / -) | 42.6 (+9 / +55 / +4669 / +527 / -) | 35.7 (+7 / +27 / +5540 / +642 / -) |
| GLM-5.3 | byte-level BPE | 132.1 (-39 / -31 / +896 / -12 / -) | 82.1 (-38 / +11 / +1303 / -12 / -) | 48.6 (-14 / +64 / +3091 / +58 / -) | 42.6 (-25 / +32 / +3579 / +94 / -) | 30.0 (-14 / +24 / +4589 / +158 / -) | 24.4 (-13 / +18 / +5829 / +232 / -) |
| MiniMax M3 | byte-level BPE | 97.9 (-22 / -8 / +1904 / +30 / -) | 91.8 (-41 / +13 / +1722 / +51 / -) | 58.5 (+13 / +44 / +2822 / +106 / -) | 47.5 (+9 / +59 / +3839 / +211 / -) | 38.9 (+12 / +32 / +4485 / +244 / -) | 32.2 (+25 / +33 / +5504 / +312 / -) |
| MiMo V2.6 | byte-level BPE | 118.6 (-37 / -22 / +1535 / +5 / -) | 83.2 (-35 / +1 / +1832 / +43 / -) | 48.8 (-8 / +60 / +3561 / +118 / -) | 42.8 (-8 / +50 / +4020 / +181 / -) | 35.0 (+1 / +23 / +5316 / +235 / -) | 32.0 (+1 / +8 / +5832 / +268 / -) |
| Mistral (tekken) | byte-level BPE (tekken.json) | 124.0 (+474 / -27 / +933 / - / -) | 92.2 (+589 / -12 / +1116 / - / -) | 52.9 (+1151 / +42 / +2632 / - / -) | 46.1 (+1265 / +48 / +3141 / - / -) | 35.8 (+1692 / +24 / +3886 / - / -) | 25.3 (+2492 / +23 / +5386 / - / -) |
| Gemma 3 | byte-fallback BPE | 180.4 (+165 / +85 / +599 / +156 / -) | 127.1 (+155 / +49 / +619 / +138 / -) | 75.1 (+204 / +67 / +1311 / +271 / -) | 73.5 (+184 / +37 / +1383 / +286 / -) | 48.6 (+317 / +37 / +2090 / +491 / -) | 36.5 (+344 / +53 / +2901 / +699 / -) |
| Gemma 4 | byte-fallback BPE | 155.1 (+172 / +108 / +555 / +141 / -) | 118.3 (+163 / +70 / +597 / +162 / -) | 70.9 (+175 / +52 / +1266 / +383 / -) | 64.2 (+177 / +36 / +1757 / +501 / -) | 45.6 (+288 / +21 / +2794 / +781 / -) | 32.9 (+292 / +21 / +4164 / +1198 / -) |
| Llama 2 (byte fallback) | byte-fallback BPE | 67.0 (+223 / +794 / +937 / +221 / -) | 33.2 (+265 / +582 / +1715 / +515 / -) | 20.6 (+294 / +296 / +3258 / +743 / -) | 21.2 (+210 / +205 / +3742 / +887 / -) | 14.3 (+347 / +301 / +8435 / +1849 / -) | 17.1 (+307 / +194 / +7903 / +1674 / -) |
| Kimi K3 | tiktoken file | 119.2 (+154 / -50 / - / - / +203) | 95.4 (+142 / -14 / - / - / +206) | 53.0 (+277 / +42 / - / - / +407) | 44.0 (+373 / +38 / - / - / +530) | 33.4 (+515 / +21 / - / - / +722) | 27.3 (+648 / +8 / - / - / +930) |
| BERT base | WordPiece | 84.5 (+1389 / - / +1109 / - / -) | 97.0 (+886 / - / +1029 / - / -) | 107.7 (+1050 / - / +894 / - / -) | 124.3 (+983 / - / +859 / - / -) | 104.6 (+1646 / - / +1174 / - / -) | 104.5 (+1643 / - / +1297 / - / -) |
| T5 small | Unigram | 364.8 (+332 / - / +328 / - / -) | 256.8 (+421 / - / +346 / - / -) | 249.3 (+483 / - / +482 / - / -) | 241.9 (+560 / - / +491 / - / -) | 240.1 (+663 / - / +504 / - / -) | 249.4 (+680 / - / +571 / - / -) |

## Encode, warm (SMG ns per token; in brackets the margin in % vs fastokens / gigatoken / tokenizers / v1 / tiktoken-rs)
| family | vocabulary | 256 | 2k | 32k | 128k | 500k | 1m |
|---|---|---|---|---|---|---|---|
| DeepSeek V4.1 | byte-level BPE | 10.6 (-9 / +25 / +10204 / +39 / -) | 8.9 (-3 / +40 / +13482 / +46 / -) | 14.4 (+76 / +77 / +8902 / +631 / -) | 15.2 (+6 / +80 / +11151 / +521 / -) | 16.3 (+7 / +76 / +11498 / +544 / -) | 16.3 (+17 / +75 / +10866 / +522 / -) |
| DeepSeek V3.2 | byte-level BPE | 10.6 (-10 / +24 / +10418 / +42 / -) | 9.1 (-5 / +39 / +13954 / +38 / -) | 14.6 (+41 / +67 / +9416 / +641 / -) | 15.4 (+23 / +72 / +11052 / +500 / -) | 16.0 (+24 / +70 / +11940 / +523 / -) | 17.3 (+17 / +63 / +10208 / +490 / -) |
| Llama 3.2 | byte-level BPE | 9.6 (-24 / -2 / +11984 / +17 / -) | 8.3 (-17 / -12 / +14380 / +14 / -) | 15.4 (-12 / -4 / +8657 / +497 / -) | 16.3 (-16 / +5 / +9257 / +420 / -) | 16.1 (-5 / +14 / +9896 / +409 / -) | 17.3 (-2 / +12 / +9031 / +407 / -) |
| Llama 4 | byte-level BPE | 10.8 (-29 / -9 / +10184 / +73 / -) | 9.2 (-20 / -14 / +13046 / +63 / -) | 16.2 (+0 / +9 / +9741 / +635 / -) | 17.6 (+58 / +11 / +10138 / +452 / -) | 17.0 (+64 / +15 / +10203 / +578 / -) | 19.5 (+54 / +12 / +8479 / +520 / -) |
| gpt-oss | byte-level BPE | 10.8 (-26 / -9 / +10859 / +75 / +1231) | 9.1 (-15 / -15 / +13338 / +65 / +1674) | 15.0 (-7 / +14 / +10560 / +678 / +1824) | 16.5 (+60 / +5 / +10222 / +483 / +1645) | 16.3 (+64 / +15 / +9869 / +598 / +1772) | 18.3 (+51 / +12 / +8355 / +544 / +1598) |
| Qwen 3.6 | byte-level BPE | 9.5 (-18 / -5 / +10273 / +1290 / -) | 8.5 (+5 / +0 / +12433 / +1620 / -) | 17.1 (+33 / +33 / +9083 / +1163 / -) | 21.8 (+85 / +13 / +8365 / +1089 / -) | 21.1 (+72 / +21 / +9434 / +1161 / -) | 21.8 (+60 / +31 / +8514 / +1178 / -) |
| GLM-5.3 | byte-level BPE | 9.8 (-19 / -1 / +10978 / +43 / -) | 9.2 (-2 / +2 / +12687 / +36 / -) | 14.3 (-5 / +9 / +8800 / +433 / -) | 14.9 (-10 / +18 / +10169 / +386 / -) | 15.0 (+3 / +25 / +8928 / +374 / -) | 14.8 (+10 / +42 / +9120 / +409 / -) |
| MiniMax M3 | byte-level BPE | 11.0 (-21 / -14 / +9845 / +117 / -) | 10.1 (+0 / -10 / +10646 / +101 / -) | 16.4 (+30 / +30 / +7149 / +465 / -) | 21.7 (+108 / +17 / +7226 / +528 / -) | 21.0 (+74 / +28 / +7648 / +536 / -) | 23.8 (+55 / +21 / +6895 / +485 / -) |
| MiMo V2.6 | byte-level BPE | 9.9 (-20 / -3 / +12536 / +35 / -) | 8.7 (+89 / +2 / +14323 / +31 / -) | 17.9 (+15 / +33 / +8102 / +408 / -) | 20.6 (+68 / +20 / +7855 / +479 / -) | 20.8 (+50 / +26 / +7984 / +452 / -) | 22.3 (+38 / +24 / +7799 / +428 / -) |
| Mistral (tekken) | byte-level BPE (tekken.json) | 10.2 (+5143 / -12 / +10554 / - / -) | 8.5 (+5776 / -16 / +13503 / - / -) | 13.6 (+4498 / +10 / +10048 / - / -) | 15.5 (+4028 / +11 / +8311 / - / -) | 14.7 (+4286 / +21 / +9351 / - / -) | 16.1 (+4026 / +17 / +8514 / - / -) |
| Gemma 3 | byte-fallback BPE | 10.9 (+785 / +71 / +4748 / +273 / -) | 9.3 (+686 / +83 / +4543 / +295 / -) | 13.6 (+544 / +99 / +4780 / +2063 / -) | 18.5 (+385 / +61 / +4585 / +1495 / -) | 15.6 (+526 / +112 / +6123 / +1622 / -) | 16.7 (+553 / +96 / +5977 / +1566 / -) |
| Gemma 4 | byte-fallback BPE | 7.6 (+669 / -2 / +11269 / +28 / -) | 6.8 (+586 / +7 / +12904 / +23 / -) | 8.5 (+593 / +68 / +11450 / +6 / -) | 10.5 (+487 / +68 / +11200 / +3598 / -) | 9.6 (+561 / +87 / +15529 / +4352 / -) | 10.4 (+692 / +95 / +14001 / +3856 / -) |
| Llama 2 (byte fallback) | byte-fallback BPE | 7.4 (+426 / +172 / +9721 / -15 / -) | 6.8 (+537 / +399 / +11072 / -5 / -) | 10.9 (+299 / +188 / +5741 / -53 / -) | 8.1 (+453 / +317 / +9993 / +2189 / -) | 9.1 (+379 / +332 / +12818 / -31 / -) | 8.3 (+579 / +401 / +14363 / -26 / -) |
| Kimi K3 | tiktoken file | 10.8 (+1058 / -8 / - / - / +1405) | 9.2 (+878 / -17 / - / - / +1906) | 15.2 (+1327 / +5 / - / - / +1600) | 15.5 (+1140 / +20 / - / - / +1574) | 16.3 (+1167 / +20 / - / - / +1603) | 17.4 (+1123 / +24 / - / - / +1491) |
| BERT base | WordPiece | 30.0 (+4237 / - / +3415 / - / -) | 34.6 (+2992 / - / +3061 / - / -) | 102.9 (+1142 / - / +1015 / - / -) | 123.8 (+1033 / - / +934 / - / -) | 106.4 (+1564 / - / +1232 / - / -) | 110.7 (+1629 / - / +1270 / - / -) |
| T5 small | Unigram | 223.8 (+377 / - / +333 / - / -) | 219.2 (+391 / - / +343 / - / -) | 259.3 (+358 / - / +337 / - / -) | 243.7 (+510 / - / +461 / - / -) | 251.4 (+642 / - / +524 / - / -) | 282.3 (+600 / - / +499 / - / -) |

## Encode, cold, 2k class: every implementation (ns per token)
| family | SMG | fastokens | gigatoken | tokenizers | v1 | tiktoken-rs |
|---|---|---|---|---|---|---|
| DeepSeek V4.1 | 94.0 | 54.7 | 106.3 | 1519.1 | 95.1 | - |
| DeepSeek V3.2 | 94.5 | 56.6 | 103.5 | 1534.3 | 97.2 | - |
| Llama 3.2 | 90.7 | 56.5 | 77.0 | 1198.6 | 92.6 | - |
| Llama 4 | 121.1 | 79.7 | 115.8 | 1394.4 | 125.2 | - |
| gpt-oss | 96.2 | 76.1 | 132.5 | 1356.3 | 139.7 | 335.8 |
| Qwen 3.6 | 92.3 | 87.0 | 91.0 | 1687.9 | 254.9 | - |
| GLM-5.3 | 82.1 | 51.1 | 90.7 | 1151.6 | 72.6 | - |
| MiniMax M3 | 91.8 | 54.1 | 104.0 | 1672.2 | 138.2 | - |
| MiMo V2.6 | 83.2 | 53.7 | 84.3 | 1608.5 | 119.1 | - |
| Mistral (tekken) | 92.2 | 635.1 | 81.2 | 1121.0 | - | - |
| Gemma 3 | 127.1 | 324.3 | 189.7 | 914.0 | 302.9 | - |
| Gemma 4 | 118.3 | 310.6 | 201.3 | 824.4 | 310.3 | - |
| Llama 2 (byte fallback) | 33.2 | 121.2 | 226.1 | 602.0 | 204.0 | - |
| Kimi K3 | 95.4 | 231.0 | 82.1 | - | - | 291.5 |
| BERT base | 97.0 | 957.1 | - | 1095.3 | - | - |
| T5 small | 256.8 | 1339.1 | - | 1145.5 | - | - |

## Encode, cold, 128k class: every implementation (ns per token)
| family | SMG | fastokens | gigatoken | tokenizers | v1 | tiktoken-rs |
|---|---|---|---|---|---|---|
| DeepSeek V4.1 | 49.8 | 41.9 | 80.0 | 1855.4 | 96.1 | - |
| DeepSeek V3.2 | 47.8 | 49.3 | 81.9 | 1837.7 | 95.2 | - |
| Llama 3.2 | 45.1 | 38.0 | 63.4 | 1665.9 | 83.1 | - |
| Llama 4 | 62.9 | 57.1 | 83.7 | 1964.2 | 112.1 | - |
| gpt-oss | 53.4 | 54.1 | 78.6 | 1938.3 | 111.9 | 310.8 |
| Qwen 3.6 | 53.8 | 52.0 | 91.2 | 2041.8 | 266.0 | - |
| GLM-5.3 | 42.6 | 32.1 | 56.3 | 1566.3 | 82.7 | - |
| MiniMax M3 | 47.5 | 51.9 | 75.6 | 1872.8 | 147.7 | - |
| MiMo V2.6 | 42.8 | 39.4 | 64.1 | 1764.1 | 120.5 | - |
| Mistral (tekken) | 46.1 | 629.8 | 68.1 | 1495.3 | - | - |
| Gemma 3 | 73.5 | 208.8 | 100.5 | 1089.6 | 283.8 | - |
| Gemma 4 | 64.2 | 177.9 | 87.1 | 1192.8 | 385.7 | - |
| Llama 2 (byte fallback) | 21.2 | 65.8 | 64.8 | 816.0 | 209.6 | - |
| Kimi K3 | 44.0 | 208.1 | 60.6 | - | - | 276.8 |
| BERT base | 124.3 | 1346.3 | - | 1191.5 | - | - |
| T5 small | 241.9 | 1596.8 | - | 1429.2 | - | - |

## Encode, warm, 2k class: every implementation (ns per token)
| family | SMG | fastokens | gigatoken | tokenizers | v1 | tiktoken-rs |
|---|---|---|---|---|---|---|
| DeepSeek V4.1 | 8.9 | 8.6 | 12.5 | 1214.6 | 13.1 | - |
| DeepSeek V3.2 | 9.1 | 8.7 | 12.6 | 1276.3 | 12.5 | - |
| Llama 3.2 | 8.3 | 6.9 | 7.3 | 1197.3 | 9.4 | - |
| Llama 4 | 9.2 | 7.3 | 7.9 | 1205.4 | 14.9 | - |
| gpt-oss | 9.1 | 7.7 | 7.7 | 1217.1 | 14.9 | 160.7 |
| Qwen 3.6 | 8.5 | 8.9 | 8.5 | 1065.2 | 146.2 | - |
| GLM-5.3 | 9.2 | 9.0 | 9.4 | 1171.7 | 12.5 | - |
| MiniMax M3 | 10.1 | 10.1 | 9.1 | 1084.2 | 20.3 | - |
| MiMo V2.6 | 8.7 | 16.5 | 8.9 | 1255.2 | 11.4 | - |
| Mistral (tekken) | 8.5 | 498.1 | 7.1 | 1153.2 | - | - |
| Gemma 3 | 9.3 | 72.9 | 17.0 | 430.9 | 36.6 | - |
| Gemma 4 | 6.8 | 46.6 | 7.3 | 882.1 | 8.3 | - |
| Llama 2 (byte fallback) | 6.8 | 43.3 | 33.9 | 759.3 | 6.4 | - |
| Kimi K3 | 9.2 | 90.1 | 7.6 | - | - | 184.9 |
| BERT base | 34.6 | 1069.5 | - | 1093.4 | - | - |
| T5 small | 219.2 | 1075.8 | - | 971.8 | - | - |

## Encode, warm, 128k class: every implementation (ns per token)
| family | SMG | fastokens | gigatoken | tokenizers | v1 | tiktoken-rs |
|---|---|---|---|---|---|---|
| DeepSeek V4.1 | 15.2 | 16.2 | 27.4 | 1715.7 | 94.8 | - |
| DeepSeek V3.2 | 15.4 | 19.1 | 26.5 | 1720.4 | 92.6 | - |
| Llama 3.2 | 16.3 | 13.7 | 17.0 | 1520.6 | 84.4 | - |
| Llama 4 | 17.6 | 27.9 | 19.5 | 1800.8 | 97.0 | - |
| gpt-oss | 16.5 | 26.5 | 17.4 | 1708.2 | 96.4 | 288.7 |
| Qwen 3.6 | 21.8 | 40.4 | 24.7 | 1847.4 | 259.6 | - |
| GLM-5.3 | 14.9 | 13.4 | 17.5 | 1527.5 | 72.3 | - |
| MiniMax M3 | 21.7 | 45.1 | 25.5 | 1590.8 | 136.5 | - |
| MiMo V2.6 | 20.6 | 34.6 | 24.7 | 1641.1 | 119.5 | - |
| Mistral (tekken) | 15.5 | 638.9 | 17.1 | 1301.7 | - | - |
| Gemma 3 | 18.5 | 89.8 | 29.8 | 868.1 | 295.5 | - |
| Gemma 4 | 10.5 | 61.7 | 17.6 | 1187.2 | 388.5 | - |
| Llama 2 (byte fallback) | 8.1 | 44.5 | 33.6 | 813.2 | 184.4 | - |
| Kimi K3 | 15.5 | 192.5 | 18.6 | - | - | 259.9 |
| BERT base | 123.8 | 1402.5 | - | 1280.1 | - | - |
| T5 small | 243.7 | 1485.6 | - | 1367.1 | - | - |

## Encode: SMG against each reference over all cells
| mode | reference | cells | SMG ahead by more than 20 % | inside the band | SMG behind by more than the band | geometric mean of reference time / SMG time | margin range, % |
|---|---|---|---|---|---|---|---|
| cold | fastokens | 96 | 43 | 34 | 19 | 1.91x | -48 .. +2492 |
| cold | gigatoken | 84 | 58 | 20 | 6 | 1.36x | -50 .. +794 |
| cold | tokenizers | 90 | 90 | 0 | 0 | 22.58x | +328 .. +8435 |
| cold | v1 | 72 | 61 | 11 | 0 | 2.69x | -12 .. +1849 |
| cold | tiktoken-rs | 12 | 12 | 0 | 0 | 5.49x | +203 .. +934 |
| cold | **SMG fastest of all columns** | 96 | 53 |  |  |  |  |
| warm | fastokens | 96 | 64 | 27 | 5 | 3.04x | -29 .. +5776 |
| warm | gigatoken | 84 | 41 | 43 | 0 | 1.33x | -17 .. +401 |
| warm | tokenizers | 90 | 90 | 0 | 0 | 71.37x | +333 .. +15529 |
| warm | v1 | 72 | 64 | 5 | 3 | 4.38x | -53 .. +4352 |
| warm | tiktoken-rs | 12 | 12 | 0 | 0 | 17.01x | +1231 .. +1906 |
| warm | **SMG fastest of all columns** | 96 | 63 |  |  |  |  |

## Encode: how firm the figures are
A column whose own encoder declined the file, so another crate did the work: BERT base (fastokens), T5 small (fastokens). These cells stay in the tables above and are left out of the group means below.
| mode | cells | SMG ahead of the fastest other implementation by more than 20 % | inside the band | SMG behind it by more than the band | cells with the same fastest column in every round | cells where SMG is fastest in every round | cells where SMG is fastest in no round | a column's slowest round / fastest round on a cell: median / 90th percentile |
|---|---|---|---|---|---|---|---|---|
| cold | 96 | 38 | 37 | 21 | 53 of 96 | 37 | 24 | 1.55x / 1.83x |
| warm | 96 | 42 | 49 | 5 | 41 of 96 | 36 | 10 | 1.64x / 2.04x |

Geometric mean of reference time / SMG time by vocabulary group:
| group | reference | cells per mode | cold | warm |
|---|---|---|---|---|
| byte-level BPE | fastokens | 54 | 0.84x | 1.15x |
| byte-level BPE | gigatoken | 54 | 1.23x | 1.18x |
| byte-level BPE | tokenizers | 54 | 29.60x | 100.85x |
| byte-level BPE | v1 | 54 | 2.08x | 4.32x |
| byte-level BPE | tiktoken-rs | 6 | 5.57x | 17.12x |
| other vocabularies | fastokens | 30 | 4.49x | 10.71x |
| other vocabularies | gigatoken | 30 | 1.64x | 1.64x |
| other vocabularies | tokenizers | 36 | 15.05x | 42.49x |
| other vocabularies | v1 | 18 | 5.76x | 4.55x |
| other vocabularies | tiktoken-rs | 6 | 5.41x | 16.90x |

## Encode: cells where a column's token count differs from SMG's
| family | column | classes |
|---|---|---|
| gpt-oss | tiktoken-rs | 32k, 128k, 500k, 1m |
| Qwen 3.6 | gigatoken | 32k, 128k, 500k, 1m |
| Qwen 3.6 | tokenizers | 32k, 128k |
| Mistral (tekken) | fastokens | 32k, 128k, 500k, 1m |
| Llama 2 (byte fallback) | fastokens | 2k, 128k, 500k, 1m |
| Llama 2 (byte fallback) | gigatoken | 2k, 128k, 500k, 1m |
| Llama 2 (byte fallback) | tokenizers | 2k, 128k |
| Kimi K3 | fastokens | 128k, 500k, 1m |
| Kimi K3 | gigatoken | 128k, 500k, 1m |
| Kimi K3 | tiktoken-rs | 128k, 500k, 1m |

## 64 streams: first delta (ns): SMG and every reference
| family | SMG | fastokens | gigatoken | tokenizers | tiktoken-rs |
|---|---|---|---|---|---|
| DeepSeek V4.1 | 171.0 | 916.0 | - | 948.0 | - |
| DeepSeek V3.2 | 131.0 | 1177.0 | - | 918.0 | - |
| Llama 3.2 | 156.0 | 635.0 | - | 932.0 | - |
| Llama 4 | 171.0 | 842.0 | - | 968.0 | - |
| gpt-oss | 189.0 | 751.0 | - | 1324.0 | 324.0 |
| Qwen 3.6 | 165.0 | 549.0 | - | 1094.0 | - |
| GLM-5.3 | 147.0 | 519.0 | - | 1100.0 | - |
| MiniMax M3 | 144.0 | 648.0 | - | 967.0 | - |
| MiMo V2.6 | 153.0 | 492.0 | - | 939.0 | - |
| Mistral (tekken) | 168.0 | 1052.0 | - | 1118.0 | - |
| Gemma 3 | 385.0 | 1430.0 | - | 1862.0 | - |
| Gemma 4 | 391.0 | 809.0 | - | 1535.0 | - |
| Llama 2 (byte fallback) | 398.0 | 1351.0 | - | 1841.0 | - |
| Kimi K3 | 129.0 | 515.0 | - | - | 227.0 |
| BERT base | 514.0 | 3168.0 | - | 1992.0 | - |
| T5 small | 392.0 | 751.0 | - | 726.0 | - |

## 64 streams: step p50 (ns): SMG and every reference
| family | SMG | fastokens | gigatoken | tokenizers | tiktoken-rs |
|---|---|---|---|---|---|
| DeepSeek V4.1 | 74.0 | 280.0 | - | 688.0 | - |
| DeepSeek V3.2 | 58.0 | 290.0 | - | 703.0 | - |
| Llama 3.2 | 54.0 | 286.0 | - | 688.0 | - |
| Llama 4 | 59.0 | 412.0 | - | 699.0 | - |
| gpt-oss | 77.0 | 289.0 | - | 1024.0 | 111.0 |
| Qwen 3.6 | 47.0 | 274.0 | - | 688.0 | - |
| GLM-5.3 | 56.0 | 285.0 | - | 733.0 | - |
| MiniMax M3 | 49.0 | 286.0 | - | 689.0 | - |
| MiMo V2.6 | 54.0 | 291.0 | - | 683.0 | - |
| Mistral (tekken) | 54.0 | 453.0 | - | 923.0 | - |
| Gemma 3 | 58.0 | 1022.0 | - | 1387.0 | - |
| Gemma 4 | 58.0 | 680.0 | - | 1109.0 | - |
| Llama 2 (byte fallback) | 61.0 | 1016.0 | - | 1281.0 | - |
| Kimi K3 | 55.0 | 272.0 | - | - | 95.0 |
| BERT base | 79.0 | 3527.0 | - | 2331.0 | - |
| T5 small | 68.0 | 506.0 | - | 507.0 | - |

## 64 streams: step p99 (ns): SMG and every reference
| family | SMG | fastokens | gigatoken | tokenizers | tiktoken-rs |
|---|---|---|---|---|---|
| DeepSeek V4.1 | 359.0 | 705.0 | - | 1760.0 | - |
| DeepSeek V3.2 | 257.0 | 964.0 | - | 1303.0 | - |
| Llama 3.2 | 185.0 | 1154.0 | - | 1465.0 | - |
| Llama 4 | 292.0 | 1517.0 | - | 1802.0 | - |
| gpt-oss | 380.0 | 1053.0 | - | 1908.0 | 385.0 |
| Qwen 3.6 | 181.0 | 646.0 | - | 1510.0 | - |
| GLM-5.3 | 258.0 | 1003.0 | - | 2256.0 | - |
| MiniMax M3 | 181.0 | 837.0 | - | 1193.0 | - |
| MiMo V2.6 | 203.0 | 1185.0 | - | 1203.0 | - |
| Mistral (tekken) | 183.0 | 901.0 | - | 1676.0 | - |
| Gemma 3 | 254.0 | 2365.0 | - | 3120.0 | - |
| Gemma 4 | 243.0 | 1590.0 | - | 2755.0 | - |
| Llama 2 (byte fallback) | 270.0 | 2422.0 | - | 2878.0 | - |
| Kimi K3 | 249.0 | 653.0 | - | - | 248.0 |
| BERT base | 293.0 | 7255.0 | - | 7167.0 | - |
| T5 small | 325.0 | 1307.0 | - | 1253.0 | - |

## batch call (Mtok/s): SMG and every reference
| family | SMG | fastokens | gigatoken | tokenizers | tiktoken-rs |
|---|---|---|---|---|---|
| DeepSeek V4.1 | 52.4 | - | 28.7 | 0.6 | - |
| DeepSeek V3.2 | 52.0 | - | 30.2 | 0.7 | - |
| Llama 3.2 | 34.9 | - | 41.1 | 0.7 | - |
| Llama 4 | 47.6 | - | 36.4 | 0.6 | - |
| gpt-oss | 49.6 | - | 36.1 | 0.7 | - |
| Qwen 3.6 | 39.7 | - | 26.9 | 0.5 | - |
| GLM-5.3 | 56.7 | - | 47.8 | 0.8 | - |
| MiniMax M3 | 38.6 | - | 24.1 | 0.7 | - |
| MiMo V2.6 | 42.4 | - | 21.4 | 0.6 | - |
| Mistral (tekken) | 49.8 | - | 35.3 | 0.8 | - |
| Gemma 3 | 55.1 | - | 4.4 | 1.3 | - |
| Gemma 4 | 76.1 | - | 5.1 | 1.2 | - |
| Llama 2 (byte fallback) | 96.7 | - | 9.1 | 2.0 | - |
| Kimi K3 | 52.6 | - | 41.2 | - | - |
| BERT base | 6.5 | - | - | 0.8 | - |
| T5 small | 3.7 | - | - | 0.7 | - |

## batch loop (Mtok/s): SMG and every reference
| family | SMG | fastokens | gigatoken | tokenizers | tiktoken-rs |
|---|---|---|---|---|---|
| DeepSeek V4.1 | 50.6 | 45.3 | 31.2 | 0.6 | - |
| DeepSeek V3.2 | 52.6 | 37.0 | 31.7 | 0.6 | - |
| Llama 3.2 | 50.5 | 47.6 | 30.6 | 0.6 | - |
| Llama 4 | 43.1 | 37.0 | 35.6 | 0.6 | - |
| gpt-oss | 51.8 | 40.4 | 39.2 | 0.6 | 2.2 |
| Qwen 3.6 | 38.0 | 30.4 | 23.0 | 0.5 | - |
| GLM-5.3 | 58.3 | 50.3 | 46.9 | 0.9 | - |
| MiniMax M3 | 43.2 | 31.3 | 26.7 | 0.6 | - |
| MiMo V2.6 | 42.5 | 31.4 | 25.6 | 0.7 | - |
| Mistral (tekken) | 53.9 | 1.4 | 35.0 | 0.7 | - |
| Gemma 3 | 56.5 | 5.8 | 31.0 | 1.2 | - |
| Gemma 4 | 71.2 | 10.3 | 51.2 | 1.2 | - |
| Llama 2 (byte fallback) | 106.3 | 23.7 | 31.6 | 2.5 | - |
| Kimi K3 | 54.3 | 4.1 | 44.7 | - | 3.1 |
| BERT base | 5.9 | 0.8 | - | 0.8 | - |
| T5 small | 2.5 | 0.7 | - | 0.7 | - |

## first delta of one stream (ns): SMG and every reference
| family | SMG | fastokens | gigatoken | tokenizers | tiktoken-rs |
|---|---|---|---|---|---|
| DeepSeek V4.1 | 54.0 | 265.0 | - | 648.0 | - |
| DeepSeek V3.2 | 55.0 | 271.0 | - | 647.0 | - |
| Llama 3.2 | 55.0 | 273.0 | - | 652.0 | - |
| Llama 4 | 59.0 | 404.0 | - | 659.0 | - |
| gpt-oss | 54.0 | 277.0 | - | 648.0 | 91.0 |
| Qwen 3.6 | 54.0 | 395.0 | - | 647.0 | - |
| GLM-5.3 | 55.0 | 267.0 | - | 647.0 | - |
| MiniMax M3 | 55.0 | 266.0 | - | 644.0 | - |
| MiMo V2.6 | 68.0 | 265.0 | - | 828.0 | - |
| Mistral (tekken) | 55.0 | 417.0 | - | 648.0 | - |
| Gemma 3 | 221.0 | 577.0 | - | 820.0 | - |
| Gemma 4 | 320.0 | 573.0 | - | 820.0 | - |
| Llama 2 (byte fallback) | 303.0 | 1282.0 | - | 3956.0 | - |
| Kimi K3 | 55.0 | 237.0 | - | - | 133.0 |
| BERT base | 216.0 | 1372.0 | - | 1601.0 | - |
| T5 small | 368.0 | 677.0 | - | 802.0 | - |

## full decode, 2048 ids (ns/token): SMG and every reference
| family | SMG | fastokens | gigatoken | tokenizers | tiktoken-rs |
|---|---|---|---|---|---|
| DeepSeek V4.1 | 5.7 | 22.8 | - | 120.6 | - |
| DeepSeek V3.2 | 5.3 | 27.1 | - | 136.2 | - |
| Llama 3.2 | 4.6 | 22.9 | - | 126.8 | - |
| Llama 4 | 8.3 | 35.1 | - | 221.6 | - |
| gpt-oss | 5.4 | 25.0 | - | 140.2 | 6.3 |
| Qwen 3.6 | 4.6 | 36.5 | - | 133.8 | - |
| GLM-5.3 | 4.7 | 22.3 | - | 128.7 | - |
| MiniMax M3 | 5.3 | 21.2 | - | 126.5 | - |
| MiMo V2.6 | 4.6 | 23.3 | - | 138.6 | - |
| Mistral (tekken) | 5.1 | 8.6 | - | 123.6 | - |
| Gemma 3 | 10.3 | 126.0 | - | 289.5 | - |
| Gemma 4 | 10.6 | 128.4 | - | 350.9 | - |
| Llama 2 (byte fallback) | 6.9 | 131.7 | - | 434.9 | - |
| Kimi K3 | 5.3 | 8.1 | - | - | 10.8 |
| BERT base | 7.4 | 671.4 | - | 778.9 | - |
| T5 small | 7.4 | 128.9 | - | 121.3 | - |

## full decode, 32768 ids (ns/token): SMG and every reference
| family | SMG | fastokens | gigatoken | tokenizers | tiktoken-rs |
|---|---|---|---|---|---|
| DeepSeek V4.1 | 9.3 | 39.7 | - | 165.9 | - |
| DeepSeek V3.2 | 9.2 | 43.6 | - | 178.9 | - |
| Llama 3.2 | 8.1 | 41.1 | - | 156.8 | - |
| Llama 4 | 7.3 | 42.0 | - | 169.6 | - |
| gpt-oss | 7.3 | 50.2 | - | 172.7 | 23.1 |
| Qwen 3.6 | 6.9 | 39.4 | - | 198.0 | - |
| GLM-5.3 | 7.1 | 35.7 | - | 229.0 | - |
| MiniMax M3 | 8.6 | 38.3 | - | 201.6 | - |
| MiMo V2.6 | 7.5 | 36.7 | - | 160.8 | - |
| Mistral (tekken) | 11.8 | - | - | 152.4 | - |
| Gemma 3 | 14.7 | 160.0 | - | 369.3 | - |
| Gemma 4 | 14.8 | 161.1 | - | 342.1 | - |
| Llama 2 (byte fallback) | 11.2 | 189.3 | - | 256.7 | - |
| Kimi K3 | 11.7 | 20.7 | - | - | 27.3 |
| BERT base | 11.2 | 737.1 | - | 786.6 | - |
| T5 small | 12.0 | 194.3 | - | 195.0 | - |

## incremental decode, 2048 ids (ns/token): SMG and every reference
| family | SMG | fastokens | gigatoken | tokenizers | tiktoken-rs |
|---|---|---|---|---|---|
| DeepSeek V4.1 | 105.3 | 334.5 | - | 767.1 | - |
| DeepSeek V3.2 | 99.1 | 344.5 | - | 790.1 | - |
| Llama 3.2 | 104.1 | 512.7 | - | 779.7 | - |
| Llama 4 | 121.6 | 549.3 | - | 1207.9 | - |
| gpt-oss | 97.9 | 354.9 | - | 813.7 | 148.4 |
| Qwen 3.6 | 102.0 | 375.8 | - | 794.8 | - |
| GLM-5.3 | 97.1 | 347.4 | - | 762.6 | - |
| MiniMax M3 | 102.1 | 354.7 | - | 774.6 | - |
| MiMo V2.6 | 97.7 | 335.4 | - | 804.1 | - |
| Mistral (tekken) | 99.8 | 533.2 | - | 780.7 | - |
| Gemma 3 | 105.0 | 769.6 | - | 1272.9 | - |
| Gemma 4 | 142.2 | 765.7 | - | 1264.1 | - |
| Llama 2 (byte fallback) | 120.4 | 993.8 | - | 2461.0 | - |
| Kimi K3 | 97.7 | 317.0 | - | - | 213.5 |
| BERT base | 126.7 | 2698.9 | - | 2802.4 | - |
| T5 small | 109.0 | 553.9 | - | 595.0 | - |

## incremental decode, 32768 ids (ns/token): SMG and every reference
| family | SMG | fastokens | gigatoken | tokenizers | tiktoken-rs |
|---|---|---|---|---|---|
| DeepSeek V4.1 | 105.6 | 374.0 | - | 988.5 | - |
| DeepSeek V3.2 | 104.0 | 420.9 | - | 847.1 | - |
| Llama 3.2 | 114.3 | 386.4 | - | 922.3 | - |
| Llama 4 | 105.2 | 386.8 | - | 1290.2 | - |
| gpt-oss | 108.2 | 456.4 | - | 878.3 | 169.7 |
| Qwen 3.6 | 112.3 | 365.2 | - | 996.5 | - |
| GLM-5.3 | 103.2 | 355.8 | - | 1035.0 | - |
| MiniMax M3 | 104.3 | 371.3 | - | 857.5 | - |
| MiMo V2.6 | 108.2 | 376.1 | - | 868.4 | - |
| Mistral (tekken) | 142.8 | - | - | 825.3 | - |
| Gemma 3 | 124.9 | 829.5 | - | 1482.3 | - |
| Gemma 4 | 120.2 | 867.2 | - | 1368.1 | - |
| Llama 2 (byte fallback) | 131.5 | 949.4 | - | 1609.1 | - |
| Kimi K3 | 115.6 | 331.8 | - | - | 172.4 |
| BERT base | 142.3 | 2411.4 | - | 2648.2 | - |
| T5 small | 118.1 | 589.9 | - | 602.6 | - |

## Load and memory (each cell: smg / fastokens / gigatoken / tokenizers / tiktoken-rs)
| family | load, ms | resident after load, MB | high-water mark after a 1m-token encode, MB | allocator calls, one 2k-token encode | growth per thread, 64 threads on one tokenizer, kB | resident level per thread, a tokenizer per thread, MB |
|---|---|---|---|---|---|---|
| DeepSeek V4.1 | 250.3 / 1041.1 / 585.2 / 305.2 / - | 64.2 / 113.3 / 65.6 / 62.4 / - | 84.5 / 186.7 / 92.0 / 445.0 / - | 1 / 6 / 2 / 25696 / - | 457 / 16526 / 39 / 5020 / - | 58.3 / 150.4 / 86.5 / 54.7 / - |
| DeepSeek V3.2 | 231.2 / 1008.4 / 550.3 / 254.4 / - | 61.5 / 113.2 / 65.4 / 62.1 / - | 81.7 / 187.2 / 93.3 / 444.9 / - | 1 / 6 / 2 / 25696 / - | 464 / 16514 / 38 / 5206 / - | 60.7 / 151.4 / 87.8 / 55.3 / - |
| Llama 3.2 | 343.9 / 1736.5 / 705.4 / 766.3 / - | 83.0 / 284.3 / 87.0 / 140.2 / - | 99.2 / 326.3 / 130.3 / 503.0 / - | 1 / 1 / 2 / 23352 / - | 600 / - / 42 / 4008 / - | 86.6 / - / 123.1 / 147.5 / - |
| Llama 4 | 738.3 / 3603.3 / 1255.4 / 1116.9 / - | 91.6 / 439.5 / 102.2 / 226.4 / - | 130.7 / 514.4 / 163.2 / 476.0 / - | 1 / 1 / 2 / 23179 / - | 456 / - / 41 / - / - | 100.0 / - / 161.1 / - / - |
| gpt-oss | 708.6 / 2964.4 / 1139.8 / 1110.4 / 301.3 | 87.7 / 409.7 / 101.9 / 232.8 / 57.7 | 133.3 / 485.4 / 163.4 / 479.7 / 67.7 | 1 / 1 / 2 / 23198 / 256 | 429 / - / 42 / - / 392 | 103.1 / - / 155.4 / - / 50.8 |
| Qwen 3.6 | 513.2 / 1978.5 / 1060.7 / 585.6 / - | 107.2 / 185.7 / 108.4 / 107.4 / - | 125.5 / 259.8 / 161.0 / 483.1 / - | 2 / 6 / 2 / 24529 / - | 468 / - / 43 / 5273 / - | 115.3 / - / 155.3 / 112.8 / - |
| GLM-5.3 | 535.6 / 2160.1 / 917.3 / 946.3 / - | 88.6 / 325.5 / 90.8 / 164.0 / - | 109.6 / 367.0 / 138.9 / 562.8 / - | 3 / 8 / 2 / 23309 / - | 591 / - / 42 / 4399 / - | 102.7 / - / 132.9 / 171.0 / - |
| MiniMax M3 | 488.6 / 1781.9 / 849.8 / 442.3 / - | 84.6 / 158.6 / 89.0 / 79.5 / - | 102.8 / 265.7 / 121.6 / 487.2 / - | 2 / 6 / 2 / 23231 / - | 456 / - / 43 / 5200 / - | 85.4 / - / 116.7 / 72.7 / - |
| MiMo V2.6 | 309.4 / 1335.7 / 618.0 / 334.8 / - | 66.2 / 209.3 / 70.6 / 84.9 / - | 87.9 / 256.3 / 102.7 / 549.4 / - | 2 / 6 / 2 / 24457 / - | 430 / - / 42 / 5261 / - | 64.5 / - / 98.9 / 100.5 / - |
| Mistral (tekken) | 222.7 / 231.4 / 732.5 / 692.6 / - | 47.0 / 71.6 / 86.2 / 147.7 / - | 59.5 / 95.8 / 129.1 / 505.4 / - | 1 / 7583 / 2 / 24426 / - | 446 / 442 / 42 / 3911 / - | 37.1 / 78.1 / 122.8 / 151.6 / - |
| Gemma 3 | 440.4 / 3962.1 / 1032.8 / 1455.1 / - | 57.5 / 473.5 / 95.3 / 292.8 / - | 91.5 / 507.4 / 166.9 / 430.9 / - | 6 / 544 / 2 / 8159 / - | 560 / - / 56 / - / - | 54.4 / - / 161.1 / - / - |
| Gemma 4 | 368.9 / 3245.2 / 1028.2 / 1469.0 / - | 53.8 / 467.6 / 90.8 / 292.4 / - | 80.1 / 501.5 / 161.2 / 356.9 / - | 1 / 20 / 2 / 5582 / - | 540 / - / 33 / - / - | 53.4 / - / 156.6 / - / - |
| Llama 2 (byte fallback) | 32.2 / 197.3 / 92.6 / 74.0 / - | 13.8 / 42.6 / 14.1 / 18.6 / - | 41.6 / 113.7 / 68.5 / 322.1 / - | 2 / 20 / 5 / 6032 / - | 384 / 1621 / 58 / 1057 / - | 6.7 / 38.3 / 33.2 / 18.1 / - |
| Kimi K3 | 168.1 / 2687.7 / 330.8 / - / 108.6 | 34.4 / 72.0 / 54.6 / - / 43.7 | 55.1 / 80.5 / 70.6 / - / 54.9 | 1 / 241 / 2 / - / 240 | 634 / 154 / 42 / - / 373 | 37.8 / 64.8 / 56.2 / - / 39.9 |
| BERT base | 41.6 / 65.4 / - / 29.7 / - | 17.6 / 19.4 / - / 13.9 / - | 28.0 / 588.2 / - / 480.0 / - | 4 / 24830 / - / 19443 / - | 34 / 1597 / - / 1500 / - | 11.4 / 12.3 / - / 7.3 / - |
| T5 small | 68.9 / 146.4 / - / 72.1 / - | 35.2 / 44.7 / - / 35.9 / - | 52.7 / 445.4 / - / 370.7 / - | 235 / 39522 / - / 34591 / - | 77 / 1130 / - / 1132 / - | 28.0 / 34.1 / - / 30.8 / - |

Killed by the kernel for lack of memory in the phase with 64 threads and a tokenizer per thread (no per-thread figure; the other figures come from the same cell with 8 threads): Llama 3.2 (fastokens); Llama 4 (fastokens); Llama 4 (tokenizers); gpt-oss (fastokens); gpt-oss (tokenizers); Qwen 3.6 (fastokens); GLM-5.3 (fastokens); MiniMax M3 (fastokens); MiMo V2.6 (fastokens); Gemma 3 (fastokens); Gemma 3 (tokenizers); Gemma 4 (fastokens); Gemma 4 (tokenizers).

## Concurrency: N threads on one shared tokenizer, 2k-token texts, cold (aggregate Mtok/s; in brackets the p99 of one encode in microseconds). Columns: smg / fastokens / gigatoken / tokenizers
| family | implementation | 1 threads | 2 threads | 4 threads | 16 threads |
|---|---|---|---|---|---|
| DeepSeek V4.1 | SMG | 8.60 (632) | 15.58 (599) | 26.18 (602) | 36.64 (12174) |
| DeepSeek V4.1 | fastokens | 10.66 (606) | 20.51 (434) | 43.63 (425) | 106.22 (8151) |
| DeepSeek V4.1 | gigatoken | 4.83 (2085) | 9.78 (942) | 16.53 (10294) | 22.39 (27237) |
| DeepSeek V4.1 | tokenizers | 0.54 (6400) | 0.81 (7589) | 1.04 (13686) | 1.06 (59576) |
| Llama 3.2 | SMG | 6.81 (623) | 19.35 (451) | 28.32 (877) | 30.98 (12350) |
| Llama 3.2 | fastokens | 12.65 (440) | 25.16 (404) | 43.18 (493) | 62.80 (472) |
| Llama 3.2 | gigatoken | 6.27 (813) | 12.34 (907) | 17.32 (10733) | 29.27 (20355) |
| Llama 3.2 | tokenizers | 0.70 (3952) | 0.95 (5950) | 1.15 (10409) | 1.21 (46723) |
| gpt-oss | SMG | 8.72 (588) | 14.81 (557) | 24.44 (1454) | 27.95 (12196) |
| gpt-oss | fastokens | 12.08 (530) | 23.71 (567) | 26.85 (770) | 177.08 (3387) |
| gpt-oss | gigatoken | 3.55 (7910) | 6.46 (7147) | 8.95 (18513) | 20.81 (30978) |
| gpt-oss | tokenizers | 0.61 (5886) | 0.85 (6265) | 1.20 (10280) | 1.21 (45011) |
| Qwen 3.6 | SMG | 7.30 (683) | 15.66 (507) | 38.86 (578) | 35.42 (12337) |
| Qwen 3.6 | fastokens | 9.23 (678) | 18.45 (499) | 41.85 (502) | 42.30 (8146) |
| Qwen 3.6 | gigatoken | 6.95 (1081) | 8.40 (1392) | 10.32 (10951) | 21.17 (27326) |
| Qwen 3.6 | tokenizers | 0.56 (4844) | 0.70 (7782) | 1.01 (11723) | 0.90 (68812) |
| Gemma 4 | SMG | 6.67 (698) | 12.36 (584) | 23.57 (860) | 26.66 (12516) |
| Gemma 4 | fastokens | 2.96 (1610) | 5.97 (1521) | 11.16 (1396) | 27.64 (11416) |
| Gemma 4 | gigatoken | 4.67 (1365) | 7.76 (938) | 10.57 (17996) | 22.54 (29769) |
| Gemma 4 | tokenizers | 1.11 (3293) | 1.99 (3196) | 2.94 (5078) | 3.56 (24515) |
| Kimi K3 | SMG | 7.35 (877) | 17.68 (1234) | 29.89 (868) | 38.65 (12172) |
| Kimi K3 | fastokens | 3.82 (1389) | 5.64 (1823) | 11.96 (1526) | 16.08 (16556) |
| Kimi K3 | gigatoken | 8.65 (728) | 15.34 (813) | 18.06 (10194) | 25.37 (20285) |
| Kimi K3 | tokenizers | - (-) | - (-) | - (-) | - (-) |

## Chat template: SMG `apply_chat_template` and Transformers `apply_chat_template` (microseconds per call: render / render + encode; in brackets Transformers' time divided by SMG's)
| family | one-turn | 10-turns | 100-turns-multilingual | long-document | tools-8-agent-12-steps | tools-8-one-turn |
|---|---|---|---|---|---|---|
| DeepSeek V4.1 | 3.9 / 5.1 (59x / 71x) | 34.6 / 45.2 (29x / 96x) | 827.7 / 1437.7 (12x / 77x) | 229.2 / 364.6 (3x / 159x) | 171.3 / 258.6 (28x / 51x) | 17.7 / 25.2 (61x / 116x) |
| DeepSeek V3.2 | 1.8 / 2.5 | 41.0 / 52.6 | 1053.3 / 1817.3 | 337.8 / 560.8 | 325.8 / 439.0 | 80.6 / 95.1 |
| Llama 3.2 | 6.0 / 7.7 (8x / 21x) | 19.1 / 39.9 (8x / 95x) | 526.2 / 1294.3 (4x / 74x) | 35.7 / 266.0 (18x / 224x) | 129.0 / 178.3 (6x / 49x) | 47.0 / 62.4 (5x / 37x) |
| Llama 4 | 7.6 / 9.0 (6x / 17x) | 35.1 / 61.2 (5x / 96x, reference timed on another content form) | 815.6 / 1715.9 (3x / 56x, reference timed on another content form) | 37.1 / 300.6 (17x / 229x) | 236.3 / 333.2 (4x / 32x) | 43.2 / 60.9 (4x / 36x) |
| gpt-oss | 10.5 / 12.5 (7x / 20x) | 22.3 / 46.8 (11x / 80x) | 510.7 / 1318.3 (4x / 71x) | 38.5 / 297.0 (20x / 193x) | 309.0 / 374.6 (5x / 19x) | 108.7 / 124.4 (7x / 14x) |
| Qwen 3.6 | 20.5 / 21.5 (6x / 11x) | 71.8 / 96.5 (6x / 41x) | 1138.7 / 2154.1 (2x / 34x) | 86.3 / 328.3 (5x / 148x) | 307.0 / 391.0 (5x / 22x) | 70.7 / 83.9 (6x / 33x) |
| GLM-5.3 | 16.3 / 17.3 (5x / 11x) | 51.8 / 75.0 (6x / 53x) | 927.3 / 1735.1 (3x / 50x) | 43.3 / 289.0 (16x / 176x) | 584.6 / 678.8 (6x / 14x) | 120.3 / 134.9 (4x / 12x) |
| MiniMax M3 | 20.5 / 25.3 (5x / 20x) | 63.8 / 95.2 (4x / 41x) | 1231.7 / 2630.4 (2x / 37x) | 73.5 / 465.8 (6x / 136x) | 465.2 / 621.2 (3x / 14x) | 112.0 / 147.3 (3x / 19x) |
| MiMo V2.6 | 13.7 / 14.5 | 60.1 / 84.6 (3x / 39x) | 1143.6 / 2146.8 (1x / 37x) | 53.4 / 314.3 (6x / 166x) | 336.1 / 425.3 (3x / 17x) | 58.2 / 70.9 (4x / 23x) |
| Mistral (tekken) | 32.7 / 33.3 (7x / 10x) | 231.3 / 248.8 (4x / 17x) | 2449.5 / 2986.2 (4x / 35x) | 275.9 / 384.1 (3x / 142x) | 727.5 / 802.1 (3x / 10x) | 91.3 / 92.6 (4x / 16x) |
| Gemma 3 | 9.5 / 11.4 (5x / 10x) | 57.7 / 91.6 (3x / 35x) | 1105.9 / 1874.4 (1x / 32x) | 38.3 / 276.1 (6x / 145x) | - | 24.4 / 25.5 (4x / 6x) |
| Gemma 4 | 35.3 / 37.3 (4x / 6x, reference timed on another content form) | 205.3 / 249.1 (7x / 23x, reference timed on another content form) | 3881.7 / 4252.1 (7x / 22x, reference timed on another content form) | 66.9 / 275.5 (5x / 171x, reference timed on another content form) | 789.7 / 877.2 (7x / 11x, reference timed on another content form) | 138.0 / 157.0 (5x / 8x, reference timed on another content form) |
| Kimi K3 | 6.4 / 36.4 | 29.0 / 116.4 | 396.0 / 2047.3 | 22.6 / 347.9 | 285.1 / 501.2 | 16.7 / 45.1 |

| conversation | families | render: geometric mean of Transformers / SMG | render + encode |
|---|---|---|---|
| one-turn | 9 | 7.8x | 17.0x |
| 10-turns | 9 | 6.3x | 48.6x |
| 100-turns-multilingual | 9 | 2.7x | 47.0x |
| long-document | 10 | 7.8x | 169.1x |
| tools-8-agent-12-steps | 9 | 5.1x | 21.8x |
| tools-8-one-turn | 10 | 5.8x | 22.7x |

No figure:

- BERT base, smg: The model has no chat template. One must be configured for the model; a request cannot supply it.
- BERT base, transformers: ValueError('Cannot use chat template functions because tokenizer.chat_template is not set and no template argument was passed! For information about writing tem
- DeepSeek V3.2, transformers: ValueError('Cannot use chat template functions because tokenizer.chat_template is not set and no template argument was passed! For information about writing tem
- Gemma 3, smg: Failed to render template: invalid operation: Conversation roles must alternate user/assistant/user/assistant/... (in chat:19)
- Gemma 3, transformers: TemplateError('Conversation roles must alternate user/assistant/user/assistant/...')
- Kimi K3, transformers: Please pass the argument `trust_remote_code=True` to allow custom code to be run.
- Llama 2 (byte fallback), smg: The model has no chat template. One must be configured for the model; a request cannot supply it.
- Llama 2 (byte fallback), transformers: ValueError('Cannot use chat template functions because tokenizer.chat_template is not set and no template argument was passed! For information about writing tem
- T5 small, smg: The model has no chat template. One must be configured for the model; a request cannot supply it.
- T5 small, transformers: ValueError('Cannot use chat template functions because tokenizer.chat_template is not set and no template argument was passed! For information about writing tem
