# Routing dataset report (taxonomy v2)

Pool rows: 8609; gold rows: 340.

Sources: ag_news 4400, sms_ham 295, sms_spam 533, teacher:qwen3:8b 3381

Excluded: casual_duplicates_gold 4, duplicate 247, duplicates_gold 17, teacher_disagrees 541, teacher_spam 9

Casual forms added to train and val (counts below are distinct requests; rows written: intent 3704/412, label 8448/940, difficulty 2160/240).

## intent

| value | train | val | test (gold) |
|---|---|---|---|
| chat | 157 | 18 | 55 |
| qa | 360 | 40 | 63 |
| support | 360 | 40 | 52 |
| reasoning | 360 | 40 | 67 |
| generation | 360 | 40 | 59 |
| classification | 256 | 28 | 44 |

## label

| value | train | val | test (gold) |
|---|---|---|---|
| world | 360 | 40 | 14 |
| sports | 360 | 40 | 13 |
| business | 360 | 40 | 14 |
| sci-tech | 360 | 40 | 14 |
| product | 360 | 40 | 49 |
| arithmetic | 249 | 28 | 12 |
| algebra | 112 | 12 | 9 |
| geometry | 131 | 15 | 8 |
| probability | 126 | 14 | 8 |
| logic | 174 | 19 | 8 |
| code | 72 | 8 | 11 |
| planning | 143 | 16 | 9 |
| summarise | 197 | 22 | 12 |
| draft | 129 | 14 | 18 |
| rewrite | 205 | 23 | 11 |
| translate | 168 | 19 | 12 |
| none | 360 | 40 | 108 |
| spam | 360 | 40 | 10 |

## difficulty

| value | train | val | test (gold) |
|---|---|---|---|
| simple | 360 | 40 | 161 |
| moderate | 360 | 40 | 117 |
| complex | 360 | 40 | 62 |
