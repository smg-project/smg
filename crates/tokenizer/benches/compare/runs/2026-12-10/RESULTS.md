# Comparative tokenizer benchmark: this run
Written by `report.py` from the raw lines of `run.py run` and `ext.py`; README.md says what a cell measures.

## Encode, cold (SMG ns per token; in brackets the margin in % vs fastokens / gigatoken / tokenizers / v1 / tiktoken-rs)
| family | vocabulary | 256 | 2k | 32k | 128k | 500k | 1m |
|---|---|---|---|---|---|---|---|
| DeepSeek V4.1 | byte-level BPE | 153.9 (-43 / +17 / +1550 / -0 / -) | 96.9 (-18 / +79 / +2164 / +5 / -) | 85.7 (-37 / +25 / +2466 / +24 / -) | 66.2 (-26 / +61 / +2918 / +64 / -) | 50.3 (-27 / +12 / +4487 / +160 / -) | 33.5 (-12 / +54 / +6032 / +201 / -) |
| DeepSeek V3.2 | byte-level BPE | 140.1 (-34 / +21 / +1240 / +38 / -) | 134.6 (-52 / +2 / +1628 / -6 / -) | 58.3 (-17 / +68 / +3188 / +59 / -) | 75.4 (-9 / +49 / +3342 / +100 / -) | 44.3 (+15 / +38 / +5089 / +150 / -) | 30.1 (+9 / +85 / +6951 / +256 / -) |
| Llama 3.2 | byte-level BPE | 121.2 (-41 / -29 / +1545 / +56 / -) | 94.6 (-40 / -12 / +2067 / +17 / -) | 86.7 (-50 / -4 / +2892 / +49 / -) | 68.3 (-27 / +4 / +2748 / +30 / -) | 49.5 (-21 / -12 / +3540 / +91 / -) | 40.1 (-32 / -18 / +5098 / +153 / -) |
| Llama 4 | byte-level BPE | 132.9 (-44 / -11 / +978 / +44 / -) | 163.0 (-51 / -22 / +1213 / -21 / -) | 97.3 (-6 / +10 / +2654 / +53 / -) | 63.9 (-6 / +67 / +3612 / +140 / -) | 44.1 (+7 / +53 / +5053 / +227 / -) | 34.0 (+43 / +56 / +5625 / +247 / -) |
| gpt-oss | byte-level BPE | 153.1 (-36 / -30 / +1251 / -7 / +189) | 146.4 (-23 / -8 / +1138 / +2 / +129) | 88.9 (-5 / +36 / +3287 / +82 / +232) | 57.5 (+8 / +82 / +3681 / +151 / +441) | 52.0 (-20 / +1 / +3673 / +122 / +489) | 33.4 (+55 / +25 / +5783 / +366 / +986) |
| Qwen 3.6 | byte-level BPE | 164.3 (-40 / -39 / +1209 / +109 / -) | 113.3 (-22 / -12 / +1611 / +257 / -) | 80.9 (-6 / +27 / +3289 / +287 / -) | 75.8 (-28 / +60 / +3306 / +274 / -) | 62.2 (+3 / +21 / +4043 / +448 / -) | 53.4 (+7 / -3 / +4464 / +524 / -) |
| GLM-5.3 | byte-level BPE | 110.7 (-22 / -1 / +1078 / +4 / -) | 85.0 (-20 / +10 / +1294 / -9 / -) | 60.0 (-30 / +44 / +3511 / +28 / -) | 48.4 (+1 / +16 / +3844 / +71 / -) | 32.8 (-20 / +25 / +4873 / +148 / -) | 28.8 (-6 / +40 / +5353 / +182 / -) |
| MiniMax M3 | byte-level BPE | 105.6 (-22 / -14 / +2787 / +38 / -) | 91.8 (-41 / +13 / +1968 / +49 / -) | 80.0 (-5 / +12 / +2709 / +63 / -) | 63.7 (+8 / +38 / +3091 / +266 / -) | 42.2 (+13 / +47 / +5461 / +232 / -) | 36.9 (+17 / +27 / +5264 / +360 / -) |
| MiMo V2.6 | byte-level BPE | 126.4 (-18 / -24 / +1499 / +24 / -) | 83.7 (-29 / +3 / +1993 / +62 / -) | 50.4 (+20 / +98 / +4130 / +239 / -) | 53.4 (-11 / +25 / +4238 / +131 / -) | 39.7 (+32 / +8 / +5323 / +223 / -) | 32.1 (+14 / +10 / +6417 / +295 / -) |
| Mistral (tekken) | byte-level BPE (tekken.json) | 138.4 (+792 / -19 / +966 / - / -) | 97.6 (+767 / -12 / +1869 / - / -) | 78.5 (+761 / +4 / +2062 / - / -) | 48.8 (+1451 / +49 / +3265 / - / -) | 36.4 (+1806 / +49 / +4282 / - / -) | 41.3 (+1759 / +6 / +3655 / - / -) |
| Gemma 3 | byte-fallback BPE | 271.7 (+86 / +24 / +381 / +84 / -) | 135.6 (+149 / +111 / +596 / +126 / -) | 77.7 (+211 / +67 / +1399 / +418 / -) | 77.8 (+278 / +38 / +1478 / +360 / -) | 60.9 (+265 / +54 / +1869 / +437 / -) | 40.8 (+324 / +54 / +3569 / +694 / -) |
| Gemma 4 | byte-fallback BPE | 242.1 (+77 / +36 / +504 / +62 / -) | 119.9 (+159 / +68 / +604 / +191 / -) | 72.8 (+204 / +111 / +1495 / +405 / -) | 71.9 (+187 / +32 / +1829 / +496 / -) | 48.9 (+376 / +51 / +2989 / +819 / -) | 40.2 (+328 / +49 / +3941 / +1374 / -) |
| Llama 2 (byte fallback) | byte-fallback BPE | 72.4 (+341 / +1024 / +1333 / +259 / -) | 52.5 (+149 / +340 / +1529 / +394 / -) | 21.3 (+411 / +454 / +3681 / +745 / -) | 25.4 (+264 / +224 / +4201 / +1014 / -) | 20.4 (+258 / +221 / +7451 / +1732 / -) | 17.6 (+439 / +265 / +8896 / +2106 / -) |
| Kimi K3 | tiktoken file | 126.8 (+219 / -38 / - / - / +354) | 95.4 (+142 / +1 / - / - / +384) | 64.0 (+331 / +31 / - / - / +468) | 66.5 (+264 / -8 / - / - / +387) | 45.8 (+367 / +4 / - / - / +533) | 29.9 (+790 / +9 / - / - / +1264) |
| BERT base | WordPiece | 106.8 (+1079 / - / +858 / - / -) | 157.6 (+545 / - / +828 / - / -) | 130.7 (+942 / - / +844 / - / -) | 149.6 (+990 / - / +867 / - / -) | 114.1 (+1635 / - / +1344 / - / -) | 111.8 (+1752 / - / +1347 / - / -) |
| T5 small | Unigram | 407.8 (+503 / - / +332 / - / -) | 375.5 (+424 / - / +211 / - / -) | 359.8 (+356 / - / +433 / - / -) | 320.1 (+464 / - / +426 / - / -) | 247.0 (+737 / - / +637 / - / -) | 283.7 (+708 / - / +554 / - / -) |

## Encode, warm (SMG ns per token; in brackets the margin in % vs fastokens / gigatoken / tokenizers / v1 / tiktoken-rs)
| family | vocabulary | 256 | 2k | 32k | 128k | 500k | 1m |
|---|---|---|---|---|---|---|---|
| DeepSeek V4.1 | byte-level BPE | 10.6 (+87 / +140 / +12081 / +39 / -) | 8.9 (+0 / +42 / +13484 / +154 / -) | 14.7 (+86 / +155 / +9687 / +683 / -) | 24.5 (+7 / +80 / +7920 / +301 / -) | 24.5 (-29 / +72 / +8388 / +343 / -) | 27.4 (-24 / +36 / +7382 / +350 / -) |
| DeepSeek V3.2 | byte-level BPE | 10.7 (-11 / +23 / +17693 / +42 / -) | 16.5 (-2 / -20 / +11458 / +34 / -) | 20.8 (+26 / +22 / +7908 / +418 / -) | 23.6 (+28 / +89 / +9888 / +475 / -) | 17.1 (+79 / +127 / +12689 / +760 / -) | 26.9 (-16 / +7 / +8345 / +370 / -) |
| Llama 3.2 | byte-level BPE | 17.5 (-58 / -47 / +6540 / -36 / -) | 15.9 (-55 / -54 / +7816 / -41 / -) | 24.1 (-4 / +2 / +6662 / +469 / -) | 24.7 (-29 / -15 / +7049 / +419 / -) | 17.3 (-6 / +9 / +11371 / +456 / -) | 25.3 (-32 / -19 / +6677 / +347 / -) |
| Llama 4 | byte-level BPE | 18.3 (-15 / -45 / +6073 / +5 / -) | 9.0 (-19 / +64 / +14007 / +66 / -) | 25.0 (-34 / -27 / +7884 / +377 / -) | 23.7 (+81 / +23 / +8598 / +546 / -) | 31.8 (+36 / -38 / +5410 / +289 / -) | 21.0 (+48 / +5 / +8832 / +673 / -) |
| gpt-oss | byte-level BPE | 10.8 (+26 / -10 / +16186 / +160 / +2064) | 13.3 (-42 / -41 / +13468 / +53 / +2014) | 15.5 (-1 / +11 / +14347 / +703 / +2633) | 26.3 (+1 / -33 / +7577 / +303 / +1028) | 16.4 (+147 / +82 / +10107 / +648 / +1987) | 18.4 (+141 / +11 / +10280 / +615 / +1731) |
| Qwen 3.6 | byte-level BPE | 9.5 (+48 / -5 / +14371 / +1293 / -) | 15.3 (-41 / -44 / +6887 / +867 / -) | 18.2 (+28 / +27 / +9057 / +1120 / -) | 32.6 (+92 / -14 / +6415 / +1249 / -) | 34.9 (+5 / -22 / +6571 / +1114 / -) | 34.5 (+12 / -11 / +6634 / +811 / -) |
| GLM-5.3 | byte-level BPE | 9.9 (-20 / -2 / +11227 / +135 / -) | 9.1 (+77 / +6 / +13255 / +36 / -) | 14.3 (-7 / +10 / +11959 / +466 / -) | 21.1 (-28 / -17 / +7740 / +286 / -) | 21.9 (-13 / +25 / +7908 / +292 / -) | 16.9 (+2 / +26 / +9104 / +366 / -) |
| MiniMax M3 | byte-level BPE | 11.4 (-26 / -17 / +11259 / +249 / -) | 10.0 (+3 / -9 / +10941 / +168 / -) | 25.4 (-16 / -13 / +5609 / +272 / -) | 33.2 (+42 / -9 / +6150 / +419 / -) | 21.2 (+75 / +54 / +9503 / +535 / -) | 24.8 (+67 / +20 / +7695 / +499 / -) |
| MiMo V2.6 | byte-level BPE | 9.9 (-12 / -2 / +19479 / +41 / -) | 8.7 (+100 / +4 / +14704 / +44 / -) | 25.1 (-18 / +45 / +6632 / +448 / -) | 20.6 (+66 / +19 / +8624 / +504 / -) | 31.7 (+3 / +21 / +5896 / +275 / -) | 24.9 (+64 / +54 / +7291 / +398 / -) |
| Mistral (tekken) | byte-level BPE (tekken.json) | 10.1 (+5993 / -11 / +10744 / - / -) | 8.5 (+5971 / +66 / +14872 / - / -) | 13.5 (+4748 / +11 / +11203 / - / -) | 15.5 (+4185 / +11 / +9796 / - / -) | 22.3 (+3297 / -16 / +7054 / - / -) | 22.1 (+3462 / +5 / +7646 / - / -) |
| Gemma 3 | byte-fallback BPE | 11.0 (+880 / +70 / +6998 / +276 / -) | 9.4 (+1199 / +160 / +4593 / +312 / -) | 14.0 (+551 / +148 / +5546 / +2037 / -) | 26.2 (+298 / +59 / +3682 / +1322 / -) | 18.9 (+580 / +82 / +5843 / +1489 / -) | 17.5 (+777 / +180 / +6898 / +1651 / -) |
| Gemma 4 | byte-fallback BPE | 7.6 (+673 / +2 / +11269 / +28 / -) | 6.8 (+581 / +6 / +13319 / +31 / -) | 8.6 (+584 / +74 / +13394 / +5 / -) | 14.9 (+323 / +18 / +9824 / +3130 / -) | 12.4 (+541 / +76 / +15602 / +4421 / -) | 12.0 (+717 / +75 / +13949 / +4134 / -) |
| Llama 2 (byte fallback) | byte-fallback BPE | 7.5 (+422 / +167 / +9918 / -16 / -) | 6.9 (+542 / +374 / +10838 / -7 / -) | 16.4 (+283 / +166 / +4660 / -59 / -) | 8.6 (+580 / +294 / +9921 / +3222 / -) | 14.8 (+340 / +278 / +8598 / -49 / -) | 9.8 (+676 / +371 / +15504 / -18 / -) |
| Kimi K3 | tiktoken file | 10.8 (+1397 / +92 / - / - / +2506) | 18.1 (+422 / -46 / - / - / +976) | 15.4 (+1720 / +65 / - / - / +2258) | 15.9 (+1234 / +23 / - / - / +1718) | 16.6 (+1204 / +20 / - / - / +1652) | 25.6 (+1003 / -10 / - / - / +1040) |
| BERT base | WordPiece | 42.7 (+3042 / - / +2471 / - / -) | 34.6 (+3017 / - / +3531 / - / -) | 107.5 (+1136 / - / +1214 / - / -) | 158.3 (+866 / - / +898 / - / -) | 114.2 (+1732 / - / +1243 / - / -) | 120.1 (+1638 / - / +1294 / - / -) |
| T5 small | Unigram | 238.4 (+372 / - / +312 / - / -) | 330.3 (+235 / - / +335 / - / -) | 390.6 (+400 / - / +303 / - / -) | 249.4 (+520 / - / +519 / - / -) | 276.9 (+688 / - / +571 / - / -) | 339.8 (+596 / - / +450 / - / -) |

## Encode, cold, 2k class: every implementation (ns per token)
| family | SMG | fastokens | gigatoken | tokenizers | v1 | tiktoken-rs |
|---|---|---|---|---|---|---|
| DeepSeek V4.1 | 96.9 | 79.8 | 173.2 | 2193.1 | 102.1 | - |
| DeepSeek V3.2 | 134.6 | 64.4 | 136.7 | 2326.2 | 127.0 | - |
| Llama 3.2 | 94.6 | 56.5 | 83.0 | 2048.8 | 110.6 | - |
| Llama 4 | 163.0 | 79.7 | 127.1 | 2140.9 | 128.9 | - |
| gpt-oss | 146.4 | 113.4 | 134.5 | 1812.3 | 149.4 | 335.8 |
| Qwen 3.6 | 113.3 | 88.9 | 99.5 | 1939.2 | 404.6 | - |
| GLM-5.3 | 85.0 | 68.1 | 93.6 | 1185.3 | 77.7 | - |
| MiniMax M3 | 91.8 | 54.1 | 104.0 | 1897.7 | 136.9 | - |
| MiMo V2.6 | 83.7 | 59.3 | 86.1 | 1752.6 | 135.9 | - |
| Mistral (tekken) | 97.6 | 846.2 | 86.4 | 1921.9 | - | - |
| Gemma 3 | 135.6 | 337.7 | 286.2 | 943.8 | 306.9 | - |
| Gemma 4 | 119.9 | 310.6 | 201.3 | 843.9 | 349.0 | - |
| Llama 2 (byte fallback) | 52.5 | 130.8 | 230.9 | 855.5 | 259.6 | - |
| Kimi K3 | 95.4 | 231.0 | 96.1 | - | - | 461.1 |
| BERT base | 157.6 | 1017.4 | - | 1462.8 | - | - |
| T5 small | 375.5 | 1965.9 | - | 1167.1 | - | - |

## Encode, cold, 128k class: every implementation (ns per token)
| family | SMG | fastokens | gigatoken | tokenizers | v1 | tiktoken-rs |
|---|---|---|---|---|---|---|
| DeepSeek V4.1 | 66.2 | 48.8 | 106.9 | 1999.2 | 108.7 | - |
| DeepSeek V3.2 | 75.4 | 68.5 | 112.5 | 2595.0 | 150.5 | - |
| Llama 3.2 | 68.3 | 50.1 | 70.8 | 1946.0 | 88.6 | - |
| Llama 4 | 63.9 | 59.9 | 106.6 | 2371.3 | 153.5 | - |
| gpt-oss | 57.5 | 62.0 | 104.7 | 2173.4 | 144.3 | 310.8 |
| Qwen 3.6 | 75.8 | 54.7 | 121.2 | 2580.3 | 283.4 | - |
| GLM-5.3 | 48.4 | 48.9 | 56.3 | 1908.0 | 82.7 | - |
| MiniMax M3 | 63.7 | 69.0 | 88.0 | 2033.1 | 233.1 | - |
| MiMo V2.6 | 53.4 | 47.4 | 66.9 | 2317.2 | 123.3 | - |
| Mistral (tekken) | 48.8 | 756.5 | 72.5 | 1641.6 | - | - |
| Gemma 3 | 77.8 | 294.2 | 107.5 | 1227.9 | 357.9 | - |
| Gemma 4 | 71.9 | 206.7 | 94.7 | 1387.7 | 428.8 | - |
| Llama 2 (byte fallback) | 25.4 | 92.4 | 82.1 | 1090.6 | 282.5 | - |
| Kimi K3 | 66.5 | 242.0 | 61.4 | - | - | 323.5 |
| BERT base | 149.6 | 1631.3 | - | 1446.9 | - | - |
| T5 small | 320.1 | 1804.0 | - | 1682.6 | - | - |

## Encode, warm, 2k class: every implementation (ns per token)
| family | SMG | fastokens | gigatoken | tokenizers | v1 | tiktoken-rs |
|---|---|---|---|---|---|---|
| DeepSeek V4.1 | 8.9 | 9.0 | 12.7 | 1214.6 | 22.7 | - |
| DeepSeek V3.2 | 16.5 | 16.1 | 13.2 | 1909.7 | 22.2 | - |
| Llama 3.2 | 15.9 | 7.2 | 7.4 | 1256.5 | 9.3 | - |
| Llama 4 | 9.0 | 7.3 | 14.7 | 1267.8 | 14.9 | - |
| gpt-oss | 13.3 | 7.8 | 7.8 | 1800.4 | 20.2 | 280.5 |
| Qwen 3.6 | 15.3 | 9.1 | 8.6 | 1069.9 | 148.1 | - |
| GLM-5.3 | 9.1 | 16.2 | 9.7 | 1221.2 | 12.4 | - |
| MiniMax M3 | 10.0 | 10.3 | 9.1 | 1106.7 | 26.9 | - |
| MiMo V2.6 | 8.7 | 17.4 | 9.0 | 1288.3 | 12.5 | - |
| Mistral (tekken) | 8.5 | 518.6 | 14.2 | 1278.9 | - | - |
| Gemma 3 | 9.4 | 122.5 | 24.6 | 442.6 | 38.8 | - |
| Gemma 4 | 6.8 | 46.5 | 7.3 | 916.8 | 8.9 | - |
| Llama 2 (byte fallback) | 6.9 | 44.5 | 32.9 | 759.3 | 6.4 | - |
| Kimi K3 | 18.1 | 94.6 | 9.8 | - | - | 195.0 |
| BERT base | 34.6 | 1077.6 | - | 1255.3 | - | - |
| T5 small | 330.3 | 1105.0 | - | 1435.5 | - | - |

## Encode, warm, 128k class: every implementation (ns per token)
| family | SMG | fastokens | gigatoken | tokenizers | v1 | tiktoken-rs |
|---|---|---|---|---|---|---|
| DeepSeek V4.1 | 24.5 | 26.1 | 44.1 | 1962.2 | 98.2 | - |
| DeepSeek V3.2 | 23.6 | 30.3 | 44.8 | 2360.6 | 135.9 | - |
| Llama 3.2 | 24.7 | 17.6 | 21.1 | 1767.6 | 128.3 | - |
| Llama 4 | 23.7 | 42.9 | 29.1 | 2060.7 | 153.1 | - |
| gpt-oss | 26.3 | 26.6 | 17.7 | 2016.2 | 105.8 | 296.2 |
| Qwen 3.6 | 32.6 | 62.7 | 28.1 | 2126.8 | 440.5 | - |
| GLM-5.3 | 21.1 | 15.1 | 17.5 | 1653.3 | 81.3 | - |
| MiniMax M3 | 33.2 | 46.9 | 30.3 | 2072.1 | 172.0 | - |
| MiMo V2.6 | 20.6 | 34.3 | 24.6 | 1799.7 | 124.6 | - |
| Mistral (tekken) | 15.5 | 663.2 | 17.2 | 1531.5 | - | - |
| Gemma 3 | 26.2 | 104.4 | 41.6 | 990.6 | 372.4 | - |
| Gemma 4 | 14.9 | 62.9 | 17.6 | 1475.5 | 480.2 | - |
| Llama 2 (byte fallback) | 8.6 | 58.2 | 33.8 | 857.7 | 284.3 | - |
| Kimi K3 | 15.9 | 212.0 | 19.5 | - | - | 288.9 |
| BERT base | 158.3 | 1529.0 | - | 1578.7 | - | - |
| T5 small | 249.4 | 1546.9 | - | 1543.6 | - | - |

## Encode: SMG against each reference over all cells
| mode | reference | cells | SMG ahead by more than 20 % | inside the band | SMG behind by more than the band | geometric mean of reference time / SMG time | margin range, % |
|---|---|---|---|---|---|---|---|
| cold | fastokens | 96 | 46 | 25 | 25 | 1.89x | -52 .. +1806 |
| cold | gigatoken | 84 | 47 | 31 | 6 | 1.32x | -39 .. +1024 |
| cold | tokenizers | 90 | 90 | 0 | 0 | 22.83x | +211 .. +8896 |
| cold | v1 | 72 | 63 | 8 | 1 | 2.64x | -21 .. +2106 |
| cold | tiktoken-rs | 12 | 12 | 0 | 0 | 5.21x | +129 .. +1264 |
| cold | **SMG fastest of all columns** | 96 | 52 |  |  |  |  |
| warm | fastokens | 96 | 63 | 22 | 11 | 2.93x | -58 .. +5993 |
| warm | gigatoken | 84 | 39 | 35 | 10 | 1.25x | -54 .. +374 |
| warm | tokenizers | 90 | 90 | 0 | 0 | 67.72x | +303 .. +19479 |
| warm | v1 | 72 | 63 | 5 | 4 | 4.14x | -59 .. +4421 |
| warm | tiktoken-rs | 12 | 12 | 0 | 0 | 18.17x | +976 .. +2633 |
| warm | **SMG fastest of all columns** | 96 | 53 |  |  |  |  |

## Encode: how firm the figures are
A column whose own encoder declined the file, so another crate did the work: BERT base (fastokens), T5 small (fastokens). These cells stay in the tables above and are left out of the group means below.
| mode | cells | SMG ahead of the fastest other implementation by more than 20 % | inside the band | SMG behind it by more than the band | cells with the same fastest column in every round | a column's slowest round / fastest round on a cell: median / 90th percentile |
|---|---|---|---|---|---|---|
| cold | 96 | 36 | 33 | 27 | 66 of 96 | 1.34x / 1.61x |
| warm | 96 | 41 | 39 | 16 | 48 of 96 | 1.48x / 1.92x |

Geometric mean of reference time / SMG time by vocabulary group:
| group | reference | cells per mode | cold | warm |
|---|---|---|---|---|
| byte-level BPE | fastokens | 54 | 0.83x | 1.08x |
| byte-level BPE | gigatoken | 54 | 1.17x | 1.07x |
| byte-level BPE | tokenizers | 54 | 30.29x | 92.64x |
| byte-level BPE | v1 | 54 | 2.03x | 4.02x |
| byte-level BPE | tiktoken-rs | 6 | 4.43x | 19.44x |
| other vocabularies | fastokens | 30 | 4.54x | 10.86x |
| other vocabularies | gigatoken | 30 | 1.65x | 1.68x |
| other vocabularies | tokenizers | 36 | 14.93x | 42.32x |
| other vocabularies | v1 | 18 | 5.80x | 4.53x |
| other vocabularies | tiktoken-rs | 6 | 6.12x | 16.98x |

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
| DeepSeek V4.1 | 178.0 | 1392.0 | - | 960.0 | - |
| DeepSeek V3.2 | 173.0 | 1177.0 | - | 1168.0 | - |
| Llama 3.2 | 213.0 | 771.0 | - | 1206.0 | - |
| Llama 4 | 203.0 | 903.0 | - | 968.0 | - |
| gpt-oss | 204.0 | 888.0 | - | 1518.0 | 324.0 |
| Qwen 3.6 | 165.0 | 553.0 | - | 1245.0 | - |
| GLM-5.3 | 173.0 | 525.0 | - | 1456.0 | - |
| MiniMax M3 | 144.0 | 754.0 | - | 1063.0 | - |
| MiMo V2.6 | 165.0 | 492.0 | - | 939.0 | - |
| Mistral (tekken) | 209.0 | 1415.0 | - | 1335.0 | - |
| Gemma 3 | 385.0 | 1584.0 | - | 2120.0 | - |
| Gemma 4 | 388.0 | 809.0 | - | 2235.0 | - |
| Llama 2 (byte fallback) | 585.0 | 1351.0 | - | 1857.0 | - |
| Kimi K3 | 129.0 | 524.0 | - | - | 227.0 |
| BERT base | 527.0 | 3182.0 | - | 2896.0 | - |
| T5 small | 392.0 | 789.0 | - | 741.0 | - |

## 64 streams: step p50 (ns): SMG and every reference
| family | SMG | fastokens | gigatoken | tokenizers | tiktoken-rs |
|---|---|---|---|---|---|
| DeepSeek V4.1 | 80.0 | 405.0 | - | 726.0 | - |
| DeepSeek V3.2 | 61.0 | 290.0 | - | 841.0 | - |
| Llama 3.2 | 73.0 | 406.0 | - | 711.0 | - |
| Llama 4 | 60.0 | 445.0 | - | 699.0 | - |
| gpt-oss | 77.0 | 295.0 | - | 1052.0 | 111.0 |
| Qwen 3.6 | 47.0 | 276.0 | - | 735.0 | - |
| GLM-5.3 | 76.0 | 285.0 | - | 1087.0 | - |
| MiniMax M3 | 49.0 | 305.0 | - | 690.0 | - |
| MiMo V2.6 | 59.0 | 293.0 | - | 671.0 | - |
| Mistral (tekken) | 76.0 | 454.0 | - | 1026.0 | - |
| Gemma 3 | 58.0 | 1201.0 | - | 1657.0 | - |
| Gemma 4 | 58.0 | 683.0 | - | 1394.0 | - |
| Llama 2 (byte fallback) | 88.0 | 1016.0 | - | 1281.0 | - |
| Kimi K3 | 55.0 | 272.0 | - | - | 95.0 |
| BERT base | 79.0 | 3587.0 | - | 3459.0 | - |
| T5 small | 68.0 | 508.0 | - | 510.0 | - |

## 64 streams: step p99 (ns): SMG and every reference
| family | SMG | fastokens | gigatoken | tokenizers | tiktoken-rs |
|---|---|---|---|---|---|
| DeepSeek V4.1 | 396.0 | 1073.0 | - | 2002.0 | - |
| DeepSeek V3.2 | 366.0 | 960.0 | - | 1713.0 | - |
| Llama 3.2 | 285.0 | 1390.0 | - | 1568.0 | - |
| Llama 4 | 310.0 | 1613.0 | - | 3509.0 | - |
| gpt-oss | 394.0 | 1466.0 | - | 4091.0 | 465.0 |
| Qwen 3.6 | 181.0 | 722.0 | - | 1614.0 | - |
| GLM-5.3 | 334.0 | 1003.0 | - | 2256.0 | - |
| MiniMax M3 | 191.0 | 1002.0 | - | 1197.0 | - |
| MiMo V2.6 | 284.0 | 1294.0 | - | 1478.0 | - |
| Mistral (tekken) | 302.0 | 959.0 | - | 1720.0 | - |
| Gemma 3 | 259.0 | 2365.0 | - | 3120.0 | - |
| Gemma 4 | 244.0 | 1623.0 | - | 2850.0 | - |
| Llama 2 (byte fallback) | 378.0 | 2422.0 | - | 4553.0 | - |
| Kimi K3 | 249.0 | 653.0 | - | - | 241.0 |
| BERT base | 346.0 | 8156.0 | - | 8250.0 | - |
| T5 small | 325.0 | 1325.0 | - | 1351.0 | - |

## batch call (Mtok/s): SMG and every reference
| family | SMG | fastokens | gigatoken | tokenizers | tiktoken-rs |
|---|---|---|---|---|---|
| DeepSeek V4.1 | 52.2 | - | 22.6 | 0.6 | - |
| DeepSeek V3.2 | 50.8 | - | 27.9 | 0.6 | - |
| Llama 3.2 | 34.2 | - | 39.2 | 0.6 | - |
| Llama 4 | 30.0 | - | 35.5 | 0.5 | - |
| gpt-oss | 30.7 | - | 35.2 | 0.6 | - |
| Qwen 3.6 | 30.7 | - | 18.7 | 0.5 | - |
| GLM-5.3 | 55.4 | - | 35.0 | 0.8 | - |
| MiniMax M3 | 34.2 | - | 22.9 | 0.6 | - |
| MiMo V2.6 | 36.4 | - | 21.4 | 0.6 | - |
| Mistral (tekken) | 48.5 | - | 35.3 | 0.8 | - |
| Gemma 3 | 47.7 | - | 4.1 | 1.2 | - |
| Gemma 4 | 59.5 | - | 4.7 | 1.1 | - |
| Llama 2 (byte fallback) | 72.0 | - | 9.0 | 1.9 | - |
| Kimi K3 | 51.7 | - | 38.1 | - | - |
| BERT base | 6.3 | - | - | 0.7 | - |
| T5 small | 3.1 | - | - | 0.7 | - |

## batch loop (Mtok/s): SMG and every reference
| family | SMG | fastokens | gigatoken | tokenizers | tiktoken-rs |
|---|---|---|---|---|---|
| DeepSeek V4.1 | 38.1 | 31.7 | 29.8 | 0.6 | - |
| DeepSeek V3.2 | 51.7 | 27.4 | 31.7 | 0.6 | - |
| Llama 3.2 | 33.6 | 40.1 | 26.8 | 0.6 | - |
| Llama 4 | 43.1 | 37.0 | 34.3 | 0.5 | - |
| gpt-oss | 48.8 | 34.7 | 25.2 | 0.5 | 2.0 |
| Qwen 3.6 | 29.4 | 29.3 | 18.2 | 0.5 | - |
| GLM-5.3 | 58.3 | 48.5 | 38.9 | 0.7 | - |
| MiniMax M3 | 39.3 | 30.4 | 26.7 | 0.6 | - |
| MiMo V2.6 | 38.6 | 31.4 | 19.8 | 0.6 | - |
| Mistral (tekken) | 46.6 | 1.4 | 33.7 | 0.7 | - |
| Gemma 3 | 56.5 | 5.7 | 22.3 | 1.1 | - |
| Gemma 4 | 58.2 | 9.7 | 33.0 | 1.2 | - |
| Llama 2 (byte fallback) | 105.8 | 21.0 | 26.2 | 2.1 | - |
| Kimi K3 | 51.5 | 4.0 | 44.7 | - | 2.8 |
| BERT base | 5.5 | 0.7 | - | 0.8 | - |
| T5 small | 2.5 | 0.6 | - | 0.7 | - |

## first delta of one stream (ns): SMG and every reference
| family | SMG | fastokens | gigatoken | tokenizers | tiktoken-rs |
|---|---|---|---|---|---|
| DeepSeek V4.1 | 84.0 | 265.0 | - | 740.0 | - |
| DeepSeek V3.2 | 83.0 | 417.0 | - | 647.0 | - |
| Llama 3.2 | 82.0 | 434.0 | - | 652.0 | - |
| Llama 4 | 67.0 | 426.0 | - | 889.0 | - |
| gpt-oss | 54.0 | 412.0 | - | 649.0 | 121.0 |
| Qwen 3.6 | 81.0 | 426.0 | - | 647.0 | - |
| GLM-5.3 | 83.0 | 267.0 | - | 647.0 | - |
| MiniMax M3 | 55.0 | 266.0 | - | 644.0 | - |
| MiMo V2.6 | 68.0 | 267.0 | - | 897.0 | - |
| Mistral (tekken) | 55.0 | 423.0 | - | 648.0 | - |
| Gemma 3 | 224.0 | 580.0 | - | 820.0 | - |
| Gemma 4 | 334.0 | 571.0 | - | 1247.0 | - |
| Llama 2 (byte fallback) | 303.0 | 1775.0 | - | 3989.0 | - |
| Kimi K3 | 79.0 | 237.0 | - | - | 133.0 |
| BERT base | 302.0 | 1389.0 | - | 2337.0 | - |
| T5 small | 533.0 | 682.0 | - | 1029.0 | - |

## full decode, 2048 ids (ns/token): SMG and every reference
| family | SMG | fastokens | gigatoken | tokenizers | tiktoken-rs |
|---|---|---|---|---|---|
| DeepSeek V4.1 | 9.2 | 26.2 | - | 207.5 | - |
| DeepSeek V3.2 | 5.3 | 33.8 | - | 167.5 | - |
| Llama 3.2 | 7.8 | 22.9 | - | 126.8 | - |
| Llama 4 | 8.8 | 37.5 | - | 224.5 | - |
| gpt-oss | 5.4 | 40.5 | - | 146.9 | 6.6 |
| Qwen 3.6 | 5.9 | 37.4 | - | 161.9 | - |
| GLM-5.3 | 4.8 | 24.4 | - | 140.7 | - |
| MiniMax M3 | 8.2 | 22.2 | - | 132.4 | - |
| MiMo V2.6 | 4.6 | 23.9 | - | 221.4 | - |
| Mistral (tekken) | 5.0 | 13.8 | - | 123.6 | - |
| Gemma 3 | 11.2 | 128.3 | - | 280.3 | - |
| Gemma 4 | 11.0 | 198.9 | - | 532.2 | - |
| Llama 2 (byte fallback) | 8.6 | 133.8 | - | 472.5 | - |
| Kimi K3 | 5.5 | 8.1 | - | - | 10.8 |
| BERT base | 7.4 | 755.0 | - | 793.8 | - |
| T5 small | 12.6 | 133.9 | - | 127.7 | - |

## full decode, 32768 ids (ns/token): SMG and every reference
| family | SMG | fastokens | gigatoken | tokenizers | tiktoken-rs |
|---|---|---|---|---|---|
| DeepSeek V4.1 | 10.3 | 55.2 | - | 230.5 | - |
| DeepSeek V3.2 | 9.0 | 62.2 | - | 178.9 | - |
| Llama 3.2 | 11.3 | 42.5 | - | 165.2 | - |
| Llama 4 | 7.3 | 42.2 | - | 269.3 | - |
| gpt-oss | 7.1 | 61.2 | - | 173.9 | 23.2 |
| Qwen 3.6 | 10.9 | 39.4 | - | 198.0 | - |
| GLM-5.3 | 7.1 | 53.9 | - | 230.1 | - |
| MiniMax M3 | 8.6 | 39.2 | - | 202.9 | - |
| MiMo V2.6 | 8.2 | 36.7 | - | 231.9 | - |
| Mistral (tekken) | 11.8 | - | - | 160.8 | - |
| Gemma 3 | 20.9 | 161.2 | - | 375.9 | - |
| Gemma 4 | 14.8 | 161.1 | - | 385.7 | - |
| Llama 2 (byte fallback) | 11.8 | 208.3 | - | 445.0 | - |
| Kimi K3 | 15.0 | 20.8 | - | - | 28.6 |
| BERT base | 16.1 | 763.9 | - | 1142.5 | - |
| T5 small | 16.8 | 270.6 | - | 222.8 | - |

## incremental decode, 2048 ids (ns/token): SMG and every reference
| family | SMG | fastokens | gigatoken | tokenizers | tiktoken-rs |
|---|---|---|---|---|---|
| DeepSeek V4.1 | 128.1 | 377.5 | - | 1159.5 | - |
| DeepSeek V3.2 | 112.5 | 385.4 | - | 860.6 | - |
| Llama 3.2 | 127.0 | 553.5 | - | 789.2 | - |
| Llama 4 | 122.8 | 556.4 | - | 1207.9 | - |
| gpt-oss | 99.3 | 437.2 | - | 822.5 | 200.4 |
| Qwen 3.6 | 112.6 | 494.1 | - | 791.7 | - |
| GLM-5.3 | 128.4 | 362.0 | - | 813.7 | - |
| MiniMax M3 | 123.4 | 354.7 | - | 795.1 | - |
| MiMo V2.6 | 98.7 | 344.3 | - | 1256.0 | - |
| Mistral (tekken) | 99.8 | 777.5 | - | 780.7 | - |
| Gemma 3 | 140.9 | 798.3 | - | 1272.9 | - |
| Gemma 4 | 142.2 | 766.3 | - | 1299.0 | - |
| Llama 2 (byte fallback) | 123.4 | 1264.5 | - | 2527.0 | - |
| Kimi K3 | 104.3 | 329.1 | - | - | 213.5 |
| BERT base | 129.7 | 2698.9 | - | 3190.0 | - |
| T5 small | 151.9 | 575.2 | - | 609.7 | - |

## incremental decode, 32768 ids (ns/token): SMG and every reference
| family | SMG | fastokens | gigatoken | tokenizers | tiktoken-rs |
|---|---|---|---|---|---|
| DeepSeek V4.1 | 122.4 | 556.5 | - | 1188.6 | - |
| DeepSeek V3.2 | 104.0 | 603.5 | - | 870.9 | - |
| Llama 3.2 | 123.0 | 466.7 | - | 1027.5 | - |
| Llama 4 | 106.8 | 487.1 | - | 1290.2 | - |
| gpt-oss | 135.9 | 500.1 | - | 878.3 | 195.8 |
| Qwen 3.6 | 142.8 | 359.2 | - | 1389.1 | - |
| GLM-5.3 | 121.0 | 368.3 | - | 1185.5 | - |
| MiniMax M3 | 104.3 | 378.6 | - | 896.6 | - |
| MiMo V2.6 | 110.1 | 453.1 | - | 868.4 | - |
| Mistral (tekken) | 144.0 | - | - | 1258.2 | - |
| Gemma 3 | 163.1 | 894.4 | - | 1482.3 | - |
| Gemma 4 | 120.2 | 867.2 | - | 1800.4 | - |
| Llama 2 (byte fallback) | 168.2 | 1678.8 | - | 2542.1 | - |
| Kimi K3 | 124.0 | 347.6 | - | - | 223.0 |
| BERT base | 144.7 | 3852.2 | - | 3729.0 | - |
| T5 small | 155.2 | 629.2 | - | 694.9 | - |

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
| Llama 4 | 7.6 / 9.0 (6x / 17x) | 35.1 / 61.2 (5x / 96x, text differs) | 815.6 / 1715.9 (3x / 56x, text differs) | 37.1 / 300.6 (17x / 229x) | 236.3 / 333.2 (4x / 32x) | 43.2 / 60.9 (4x / 36x) |
| gpt-oss | 10.5 / 12.5 (7x / 20x) | 22.3 / 46.8 (11x / 80x) | 510.7 / 1318.3 (4x / 71x) | 38.5 / 297.0 (20x / 193x) | 309.0 / 374.6 (5x / 19x) | 108.7 / 124.4 (7x / 14x) |
| Qwen 3.6 | 20.5 / 21.5 (6x / 11x) | 71.8 / 96.5 (6x / 41x) | 1138.7 / 2154.1 (2x / 34x) | 86.3 / 328.3 (5x / 148x) | 307.0 / 391.0 (5x / 22x) | 70.7 / 83.9 (6x / 33x) |
| GLM-5.3 | 16.3 / 17.3 (5x / 11x) | 51.8 / 75.0 (6x / 53x) | 927.3 / 1735.1 (3x / 50x) | 43.3 / 289.0 (16x / 176x) | 584.6 / 678.8 (6x / 14x) | 120.3 / 134.9 (4x / 12x) |
| MiniMax M3 | 20.5 / 25.3 (5x / 20x) | 63.8 / 95.2 (4x / 41x) | 1231.7 / 2630.4 (2x / 37x) | 73.5 / 465.8 (6x / 136x) | 465.2 / 621.2 (3x / 14x) | 112.0 / 147.3 (3x / 19x) |
| MiMo V2.6 | 13.7 / 14.5 | 60.1 / 84.6 (3x / 39x) | 1143.6 / 2146.8 (1x / 37x) | 53.4 / 314.3 (6x / 166x) | 336.1 / 425.3 (3x / 17x) | 58.2 / 70.9 (4x / 23x) |
| Mistral (tekken) | 32.7 / 33.3 (7x / 10x) | 231.3 / 248.8 (4x / 17x) | 2449.5 / 2986.2 (4x / 35x) | 275.9 / 384.1 (3x / 142x) | 727.5 / 802.1 (3x / 10x) | 91.3 / 92.6 (4x / 16x) |
| Gemma 3 | 9.5 / 11.4 (5x / 10x) | 57.7 / 91.6 (3x / 35x) | 1105.9 / 1874.4 (1x / 32x) | 38.3 / 276.1 (6x / 145x) | - | 24.4 / 25.5 (4x / 6x) |
| Gemma 4 | 35.3 / 37.3 (4x / 6x, text differs) | 205.3 / 249.1 (7x / 23x, text differs) | 3881.7 / 4252.1 (7x / 22x, text differs) | 66.9 / 275.5 (5x / 171x, text differs) | 789.7 / 877.2 (7x / 11x, text differs) | 138.0 / 157.0 (5x / 8x, text differs) |
| Kimi K3 | 6.4 / 36.4 | 29.0 / 116.4 | 396.0 / 2047.3 | 22.6 / 347.9 | 285.1 / 501.2 | 16.7 / 45.1 |

| conversation | families | render: geometric mean of Transformers / SMG | render + encode |
|---|---|---|---|
| one-turn | 10 | 7.3x | 15.5x |
| 10-turns | 11 | 6.2x | 48.2x |
| 100-turns-multilingual | 11 | 2.9x | 44.5x |
| long-document | 11 | 7.6x | 169.3x |
| tools-8-agent-12-steps | 10 | 5.3x | 20.4x |
| tools-8-one-turn | 11 | 5.7x | 20.5x |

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
