# Step 0 text measurements (training pool = train_full, round-1 normalized text)

- ZWNJ: 27,802 of 446,896 tokens (6.22%), 4,448 of 21,052 types (21.13%), 28.49% of utterances.
- Variant groups (ZWNJ-anchored, >= 2 of zwnj/joined/space): 800 (3 spellings: 103); tokens covered 40,561 = 9.08% of 446,896; word occurrences not in the group's majority spelling: 4,814.

| # | key (ZWNJ removed) | zwnj | joined | space | total |
|---|---|---|---|---|---|
| 1 | <bdi>آن‌ها</bdi> | 48 | 1518 | 2 | 1568 |
| 2 | <bdi>می‌کند</bdi> | 1072 | 27 | 318 | 1417 |
| 3 | <bdi>به‌من</bdi> | 11 | 6 | 821 | 838 |
| 4 | <bdi>می‌شود</bdi> | 667 | 27 | 103 | 797 |
| 5 | <bdi>این‌جا</bdi> | 3 | 680 | 5 | 688 |
| 6 | <bdi>می‌خواهم</bdi> | 53 | 2 | 629 | 684 |
| 7 | <bdi>می‌توانم</bdi> | 77 | 0 | 515 | 592 |
| 8 | <bdi>می‌کرد</bdi> | 547 | 5 | 15 | 567 |
| 9 | <bdi>می‌توانید</bdi> | 9 | 20 | 521 | 550 |
| 10 | <bdi>آن‌را</bdi> | 8 | 39 | 461 | 508 |
| 11 | <bdi>می‌کنند</bdi> | 363 | 7 | 96 | 466 |
| 12 | <bdi>می‌کنم</bdi> | 115 | 5 | 301 | 421 |
| 13 | <bdi>که‌به</bdi> | 3 | 0 | 370 | 373 |
| 14 | <bdi>است‌که</bdi> | 2 | 0 | 348 | 350 |
| 15 | <bdi>به‌خاطر</bdi> | 14 | 0 | 321 | 335 |
| 16 | <bdi>همه‌ی</bdi> | 318 | 0 | 3 | 321 |
| 17 | <bdi>می‌دهد</bdi> | 241 | 14 | 60 | 315 |
| 18 | <bdi>کرده‌است</bdi> | 3 | 0 | 270 | 273 |
| 19 | <bdi>می‌کردند</bdi> | 257 | 3 | 3 | 263 |
| 20 | <bdi>می‌کنید</bdi> | 69 | 0 | 167 | 236 |
| 21 | <bdi>حرف‌های</bdi> | 197 | 0 | 12 | 209 |
| 22 | <bdi>می‌تواند</bdi> | 156 | 1 | 48 | 205 |
| 23 | <bdi>به‌طور</bdi> | 12 | 0 | 180 | 192 |
| 24 | <bdi>خانه‌ی</bdi> | 184 | 0 | 2 | 186 |
| 25 | <bdi>می‌کنی</bdi> | 47 | 2 | 136 | 185 |
| 26 | <bdi>می‌رود</bdi> | 88 | 10 | 80 | 178 |
| 27 | <bdi>به‌هم</bdi> | 14 | 0 | 159 | 173 |
| 28 | <bdi>آن‌جا</bdi> | 2 | 166 | 4 | 172 |
| 29 | <bdi>می‌زند</bdi> | 140 | 4 | 23 | 167 |
| 30 | <bdi>به‌عنوان</bdi> | 3 | 0 | 157 | 160 |

## D6 light canonicalizer (measurement only)

| | LM vocab | dev OOV % | test OOV % |
|---|---|---|---|
| round-1 text | 21,052 | 7.82 | 10.38 |
| canonicalized | 20,964 | 7.99 | 10.56 |

LM lines changed: 7,920; dev lines changed: 1,385.
