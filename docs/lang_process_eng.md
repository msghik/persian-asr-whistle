# Persian/Farsi


>Author: Lukuan,Dong (330293721@qq.com)

## 1. Text Normalization and Lexicon Generation

### (1) Text Normalization

#### Number Normalization Rules

| Number/Combination | Normalized Text |
| ------- | ------------------- |
| ۰       | صفر                 |
| ۰۰      | صفر صفر             |
| ۰۰۰     | صفر صفر صفر         |
| ۰۰۰۰    | صفر صفر صفر صفر     |
| ۰۰۰تا   | صفر صفر صفر تا      |
| ۰۱      | صفر یک              |
| ۰۳      | صفر سه              |
| ۱       | یک                  |
| ۱۰      | ده                  |
| ۱۰۰     | صد                  |
| ۱۰۰۰    | هزار                |
| ۱۰۰۰۰   | ده هزار             |
| ۱۰هزار  | ده هزار             |
| ۱۱      | یازده               |
| ۱۱۰     | یکصد و ده           |
| ۱۱۰۰    | یک هزار و صد        |
| ۱۱۱     | یکصد و یازده        |
| ۱۲      | دوازده              |
| ۱۲۰۰    | یک هزار و دویست     |
| ۱۲دهزار | دوازده هزار         |
| ۱۲هزار  | دوازده هزار         |
| ۱۳      | سیزده               |
| ۱۳۰     | یکصد و سی           |
| ۱۳۳     | یکصد و سی و سه      |
| ۱و      | یک و                |
| ۲       | دو                  |
| ۲۰      | بیست                |
| ۲۰۰     | دویست               |
| ۲۰۰۰    | دو هزار             |
| ۲۰۰۳    | دو هزار و سه        |
| ۲۰۱     | دویست و یک          |
| ۲۰۱۰    | دو هزار و ده        |
| ۲۰۱۲    | دو هزار و دوازده    |
| ۲۰۱۳    | دو هزار و سیزده     |
| ۲۰۲     | دویست و دو          |
| ۲۰۲۰    | دو هزار و بیست      |
| ۲۰۲۱    | دو هزار و بیست و یک |
| ۲۰۲۲    | دو هزار و بیست و دو |
| ۲۰۳۰    | دو هزار و سی        |
| ۲۰هزار  | بیست هزار           |
| ۲۱      | بیست و یک           |
| ۲۱۰     | دویست و ده          |
| ۲۲۰     | دویست و بیست        |
| ۲۲۰۰    | دو هزار و دویست     |
| ۲۳      | بیست و سه           |
| ۳       | سه                  |
| ۳۰      | سی                  |
| ۳۰۰     | سیصد                |
| ۳۱      | سی و یک             |
| ۳۳      | سی و سه             |
| ۹۷      | نود و هفت           |
| ۹۹      | نود و نه            |

#### Symbol Normalization Rules

| Symbol/Character | Treatment |
| ---------------- | ------------------ |
| ‎ (U+200E, LRM) | Replace with a space |
| ‫ (U+202B, RLE) | Replace with a space |
| ‮ (U+202E, RLO) | Replace with a space |
| ️ (U+FE0F, VS16) | Replace with a space |
| ‌ (U+200C, ZWNJ) | Remove |
| ‍ (U+200D, ZWJ) | Remove |
|  (U+200B, ZWSP) | Remove |
| « » | Remove |
| ؛ | Remove |
| ، | Remove |
| ؟ | Remove |
| ٪ | Remove |
| ٬ | Remove |
| ً ٌ َ ُ ِ ّ ٔ | Remove (Arabic short-vowel marks and diacritics) |
| ـ (Kashida) | Replace with a space |
| ' (apostrophe) | Remove |
| - (hyphen) | Remove |
| 😉 | Remove |
| ♥ | Remove |
| Extra whitespace | Normalize to a single space |
| Leading/trailing whitespace | Remove |

### (2) Lexicon Generation

Generate the initial pronunciation lexicon for this language using a vocabulary derived from the normalized text and the G2P tool [Phonetisaurus](https://github.com/AdolfVonKleist/Phonetisaurus).


## 2. Phoneme Review

Check each phoneme and pronunciation diacritic in the G2P-generated lexicon against the following resources:

* [Google Translate](https://translate.google.com/?hl=zh-cn&sl=de&tl=zh-CN&op=translate) provides word pronunciations for checking transcriptions.

* [Wiki IPA](https://en.wikipedia.org/wiki/Voiceless_labiodental_affricate) provides pronunciations for basic IPA symbols, but does not show how diacritics affect them.

* [youtube@GlossikaPhonics](https://www.youtube.com/@GlossikaPhonics) provides examples of pronunciations with diacritics.

* [Phoible](https://phoible.org/inventories) (PHOnetics Information Base and Lexicon) compiles phoneme inventories for thousands of languages worldwide. It is used mainly to check whether phonemes in the generated lexicon appear in an inventory for this language.

* [ChatGPT](https://chatgpt.com/) provides explanations of IPA concepts for reference.

Using G2P transcriptions, basic IPA pronunciations, word transcriptions, and phoneme occurrences in Phoible, merge similar IPA sounds, remove diacritics with little effect on pronunciation, and correct erroneous IPA transcriptions where possible.

| IPA symbol | word | g2p_labeling | note |
| ------ | ----- | ------ | ----- |
| `aː` | آووکادو | ʔ `aː` u k ɒ d o | Among Phoible inventories for this language, some list only `a`, while others list only `ɒː`. |
| `b` | دغلبازی | d ɣ l `b` ɒ z j | |
| `d` | بافریاد | b ɒ f ɾ j ɒ `d` | |
| `e` | آذرمه | ʔ ɒ `e` j `e` ɾ m h | |
| `f` | میفروشید | m j `f` ɾ o ʃ j d | |
| `g` | برگردی | b ɾ `g` ɾ d j | |
| `h` | اعادهی | ɒ ʔ ɒ d `h` j | |
| `j` | کامیاب | k ɒ m `j` ɒ b | |
| `k` | مارکت | m ɒ ɾ `k` t | |
| `l` | والیبال | o ɒ `l` j b ɒ `l` | |
| `m` | خمير | x `m` j ɾ | |
| `n` | بغلیمون | b ɣ l j m o `n` | The transcription is incorrect and omits many vowels. Based on GPT's suggestion, it should be corrected to `b æ ɣ æ l i m u n`. |
| `o` | بومیهای | b `o` m j h ɒ j | |
| `p` | پخشکننده | `p` x ʃ k n d h | Several Phoible inventories for this language list aspirated `p` as `pʰ`. Following Phoible, change `p` to `pʰ` in the lexicon. |
| `r` | میگذرونن | m j g ð `r` u n | The transcription is incorrect and omits many vowels. Based on GPT's suggestion, it should be corrected to `m i ɡ æ z r u n u n`. |
| `s` | صريب | `s` ɾ j b | |
| `t` | کرپتوکارانسی | k ɾ p `t` o k ɒ ɾ ɒ n s j | Persian transcription of a loanword from the English word `cryptocurrency`. |
| `u` | آووکادو | ʔ aː `u` k ɒ d o | |
| `x` | خواد | `x` o ɒ d | The phoneme `x` was found only in Phoible's `Inventory Persian (UZ 2205)` for this language. |
| `z` | ارزش | ɒ ɾ `z` ʃ | |
| `ð` | میگذرونن | m j g `ð` r u n | The phoneme `ð` was not found in any Phoible inventory for this language. The transcription is incorrect and omits many vowels. Based on GPT's suggestion, it should be corrected to `m i ɡ æ z r u n u n`. |
| `ðˤ` | ظبظش | z b `ðˤ` ʃ | Misspelled word with no meaning; consider removing it from the lexicon. |
| `ɒ` | رواج | ɾ o `ɒ` d z | |
| `ɣ` | اتفاقی | ɒ t f ɒ `ɣ` j | |
| `ɾ` | فرخنده | f `ɾ` x n d h | Phoible lists `ɾ` as an allophone of `r` for this language. Consider mapping it to `r`. |
| `ʃ` | درکش | d ɾ k `ʃ` | |
| `ʒ` | پژوهشش | p `ʒ` o h ʃ | |
| `ʔ` | آیندۀ | `ʔ` ɒ j n d j e | |


## 3. Phoneme Corrections

Correct the pronunciation lexicon based on the review in step 2.

| Original Symbol | Processed Symbol    | Note            |
| --------------- | ------------------- | --------------- |
| ː | (removed) | Remove the diacritic |
| b ɣ l j m o n | b æ ɣ æ l i m u n | Correct an erroneous word transcription |
| p | pʰ | Aspirate the stop (diacritic change) |
| m j g ð r u n | m i ɡ æ z r u n u n | Correct an erroneous word transcription |
| ɾ | r | Phoible lists `ɾ` as an allophone of `r`; map it to `r` for consistency with Phoible. |
| g | ɡ | Standardize phoneme encoding |

## 4. Phone Set (27)

Generate the phone set for this language from the corrected pronunciation lexicon.

| IPA symbol | Word |G2P labeling result | Note|
|----| ----| ----|----|
| `a` | آووکادو | ʔ `a` u k ɒ d o | |
| `b` | هباک | h `b` ɒ k | |
| `d` | جفری | `d` z f r j | |
| `e` | سرمایهگذاریه | s r m ɒ j h ɡ `e` j `e` ɒ r j h | |
| `f` | نصفش | n s `f` ʃ | |
| `h` | تحلیلگرای | t `h` l j l ɡ r ɒ j | |
| `i` | بغلیمون | b æ ɣ æ l `i` m u n | |
| `j` | پلیکانها | pʰ l `j` k ɒ n h ɒ | |
| `k` | ورزشکارها | o r z ʃ `k` ɒ r h ɒ | |
| `l` | مالتدار | m ɒ `l` t d ɒ r | |
| `m` | میخواسته | `m` j x o ɒ s t h | |
| `n` | میپلکیدند | m j pʰ l k j d `n` d | |
| `o` | دومیشم | d `o` m j ʃ m | |
| `pʰ` | پیشانهاش | `pʰ` j ʃ ɒ n h ɒ ʃ | |
| `r` | واینستاگرام | o ɒ j n s t ɒ ɡ `r` ɒ m | |
| `s` | بیحس | b j h `s` | |
| `t` | دیکتاتوری | d j k `t` ɒ `t` o r j | |
| `u` | آووکادو | ʔ a `u` k ɒ d o | |
| `x` | شکستخورده | ʃ k s t `x` o r d h | |
| `z` | امیرنظام | ɒ m j r n `z` ɒ m | |
| `æ` | بغلیمون | b `æ` ɣ `æ` l i m u n | |
| `ɒ` | باشی | b `ɒ` ʃ j | |
| `ɡ` | دومینگو | d o m j n `ɡ` o | |
| `ɣ` | قابوس | `ɣ` ɒ b o s | |
| `ʃ` | پرفروشترین | pʰ r f r o `ʃ` t r j n | |
| `ʒ` | اوژن | ɒ o `ʒ` n | |
| `ʔ` | عبورت | `ʔ` b o r t | |

## Additional Notes by ozj

https://www.baidu.com/s?ie=utf-8&f=8&rsv_bp=1&rsv_idx=2&tn=68018901_16_pg&wd=%E6%B3%A2%E6%96%AF%E8%AF%AD&rsv_spt=1&oq=toB%2520to%2526lt%253B%2520%25E4%25BB%2580%25E4%25B9%2588%25E6%2584%258F%25E6%2580%259D&rsv_pq=af430f970011f73f&rsv_t=86f7DKB5pMZTPlQVmUybugBnZ%2BuPcUeDfbkITAn5AAO7Iy5LA5k%2FGkdOWzY7y0KJMB1BJhM&rqlang=cn&rsv_enter=1&rsv_dl=tb_enter&rsv_btype=t&inputT=2067833&rsv_sug2=0&rsv_sug3=93&rsv_sug4=2067833

![Persian alphabet](波斯语字母表.jpg)
