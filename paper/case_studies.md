# Appendix A.4: Qualitative Case Studies

> 所有数字已对照原始 JSONL 验证，rank 和 query 文本完全一致。每个例子来自不同用户。每个数据集 4 个 intent 各一个 case。

---

## Beauty (catalog ~44k)

### Case 1: Personalized (IQ=**2**, MQ-RL=111, Single=7,513)

| Arm | Generated Query (缩写) | Rank |
|---|---|---|
| **Intent-Q** | Hair Treatment Oil \| Organic \| Fractionated Coconut Oil or Jojoba Oil \| 100% Pure \| **Brand: Handcraft Blends or Cliganic** | **2** |
| MQ-RL (best) | Hair Treatment Oils \| Handcraft Blends \| Handcraft Fractionated Coconut Oil - 100% Pure & Natural Premium Grade | 111 |
| Single | Hair serum for dry hair with moisturizing and repairing properties | 7,513 |

**Intent-Q 全 4 条 lane:**
| Lane | Rank | Query (缩写) |
|---|---|---|
| **personalized** | **2** | Hair Treatment Oil \| Organic \| Fractionated Coconut Oil or Jojoba Oil \| 100% Pure \| Brand: Handcraft Blends or Cliganic |
| brand_loyalty | 302 | Face and body oil made with olive oil and other natural ingredients, brand Ancient Greek Remedy |
| trending | 1,666 | Serum with hyaluronic acid and plant-derived ingredients for dry skin and hair... |
| complementary | 3,661 | Body Lotion \| Olay \| Olay Collagen, B3 Firming and Hydrating Body Lotion... |

**MQ-RL 全 4 条:**
| Query | Rank | Content |
|---|---|---|
| f0 (best) | 111 | Hair Treatment Oils \| Handcraft Blends \| Handcraft Fractionated Coconut Oil - 100% Pure & Natural Premium Grade |
| f2 | 190 | Serums \| Ancient Greek Remedy \| Organic Face and Body Oil for Dry skin and Hair Care... |
| f1 | 11,724 | Face Moisturizers \| Olay \| Olay Collagen, B3 firming and hydrating body lotion 2pk |
| f3 | 38,383 | Hair Accessories \| ShariRose \| ShariRose Pink Lace Headband for Women... |

**Single (rank 7,513):** Hair serum for dry hair with moisturizing and repairing properties

**分析:** 用户历史是 hair oil + body wash。IQ Personalized lane 精确命名产品类型 + 两个历史品牌 (Handcraft Blends, Cliganic)，rank 2。MQ-RL 最好的一条复制了单个历史商品 (Handcraft 椰子油)，rank 111；其余三条跑偏到面霜、精油、发带。Single 抽象成了 "hair serum for dry hair" 丢掉所有品牌信息，rank 7,513。

---

### Case 2: Complementary (IQ=**4**, MQ-RL=7,464, Single=6,903)

| Arm | Generated Query (缩写) | Rank |
|---|---|---|
| **Intent-Q** | Mascara \| **Maybelline** \| Lash Sensational Washable, Lengthening and Volumizing, Waterproof, Long-Wear Formula | **4** |
| MQ-RL (best) | Serums \| Soapbox \| Soapbox Argan Oil Smoothing Serum, Anti-Frizz Serum For All Hair Types | 7,464 |
| Single | Hair Extensions Hair Wigs Extension Kit for Women Lightweight Natural Look | 6,903 |

**Intent-Q 全 4 条 lane:**
| Lane | Rank | Query (缩写) |
|---|---|---|
| **complementary** | **4** | Mascara \| Maybelline New York \| Lash Sensational Washable, Lengthening and Volumizing, Waterproof |
| personalized | 7 | Mascara with lengthening and volumizing formula, brand Maybelline New York |
| brand_loyalty | 7 | Mascara with lengthening and volumizing formula, long-wear performance, brand: Maybelline New York |
| trending | 6,558 | Nail Polish, vegan and cruelty-free, long-wear formula with hydrating ingredients... |

**MQ-RL 全 4 条:**
| Query | Rank | Content |
|---|---|---|
| f3 (best) | 7,464 | Serums \| Soapbox \| Soapbox Argan Oil Smoothing Serum, Anti-Frizz Serum For All Hair Types... |
| f1 | 7,525 | Hair Extensions \| Angels Beauty \| Hair Tinsel Kit 12 Colors 48 Inch 4800 Strands |
| f0 | 9,138 | Lip Gloss \| NYX Professional Makeup \| NYX PROFESSIONAL MAKEUP Butter Gloss... |
| f2 | 17,488 | Face Moisturizers \| Simple \| Simple Water Boost Skin Quench, Sleeping Cream, 1.7 Ounce |

**Single (rank 6,903):** Hair Extensions Hair Wigs Extension Kit for Women Lightweight Natural Look Silk Hair Extensions

**分析:** 用户最近买了眼影、唇彩、睫毛膏。IQ 的 complementary/personalized/brand_loyalty 三条 lane 都指向了 Maybelline 睫毛膏 (rank 4/7/7)，说明模型对这个用户的判断很一致。MQ-RL 四条 query 全部指向不相关品类 (argan serum, hair tinsel, lip gloss, sleeping cream)，最好 7,464。Single 幻觉出 "Hair Extensions"，rank 6,903。

---

### Case 3: Trending (IQ=**4**, MQ-RL=36, Single=518)

| Arm | Generated Query (缩写) | Rank |
|---|---|---|
| **Intent-Q** | False Lashes \| **Magnetic** \| 30-Count Set, Lightweight, Natural-Looking, Removable, Hypoallergenic | **4** |
| MQ-RL (best) | False Lashes \| Luxillia \| Magnetic Eyelashes with Eyeliner | 36 |
| Single | False Lashes Kit with adhesive, soft and natural lashes, suitable for daily wear | 518 |

**Intent-Q 全 4 条 lane:**
| Lane | Rank | Query (缩写) |
|---|---|---|
| **trending** | **4** | False Lashes \| Magnetic False Lashes \| 30-Count Set, Lightweight, Natural-Looking, Removable, Hypoallergenic |
| complementary | 46 | False Lashes \| Luxillia \| Luxillia Magnetic False Lashes with Eyeliner, Most Natural Looking Magnet |
| personalized | 39,619 | Shampoos \| NOTHING BUT \| Tea Tree Oil Clarifying Shampoo - Hair and Scalp Deep Cleaning |
| brand_loyalty | 40,835 | Shampoos \| NOTHING BUT \| Tea Tree Oil Clarifying Shampoo with Natural Ingredients for Oily Scalp |

**MQ-RL 全 4 条:**
| Query | Rank | Content |
|---|---|---|
| f1 (best) | 36 | False Lashes \| Luxillia \| Magnetic Eyelashes with Eyeliner |
| f2 | 12,305 | Hair Extensions \| ZeroStage \| Hair Mister Spray Bottle 360 fine mist |
| f3 | 19,316 | Nail Polish \| Nothing But \| Beard Derma Roller 540 titanium 25mm |
| f0 | 38,383 | Shampoos \| NOTHING BUT \| Tea Tree Oil Clarifying Shampoo |

**Single (rank 518):** False Lashes Kit with adhesive, soft and natural lashes, suitable for daily wear

**分析:** 用户历史是洗发水 (NOTHING BUT Tea Tree Oil)，target 是一套磁性假睫毛。IQ Trending lane 跳出洗发水品类，精确描述了 magnetic false lashes 的产品属性 (30-count, lightweight, hypoallergenic)，rank 4。Complementary lane 也到了假睫毛但指向了不同品牌 Luxillia (rank 46)。MQ-RL 最好的一条也到了 Luxillia 假睫毛 (rank 36)，但其余三条陷在洗发水和不相关品类。Single 找到了正确品类但描述太泛 ("soft and natural lashes")，rank 518。

---

### Case 4: Brand Loyalty (IQ=**2**, MQ-RL=3,390, Single=1,753)

| Arm | Generated Query (缩写) | Rank |
|---|---|---|
| **Intent-Q** | Eau de Parfum \| **Swiss Arabian** \| Shaghaf Oud, Long Lasting, featuring **oud notes**, premium fragrance | **2** |
| MQ-RL (best) | Eau de Toilette \| Jesus del Pozo \| Jesus Del Pozo Halloween Man X Edt Spray | 3,390 |
| Single | Eau de Toilette Men Hair Conditioner Serum with Fresh Woodnote and Spice Fragrance | 1,753 |

**Intent-Q 全 4 条 lane:**
| Lane | Rank | Query (缩写) |
|---|---|---|
| personalized | **2** | Eau de Parfum \| Swiss Arabian \| Shaghaf Oud, Long Lasting, featuring oud notes, premium natural ingredients |
| trending | **2** | Eau de Parfum \| Swiss Arabian \| Shaghaf Oud, Long Lasting |
| **brand_loyalty** | **2** | Eau de Parfum \| Swiss Arabian \| Shaghaf Oud, featuring oud notes, premium fragrance concentration |
| complementary | 1,849 | Eau de Toilette \| Jesus del Pozo \| Jesus Del Pozo Halloween Man X Edt Spray... |

**MQ-RL 全 4 条:**
| Query | Rank | Content |
|---|---|---|
| f0 (best) | 3,390 | Eau de Toilette \| Jesus del Pozo \| Jesus Del Pozo Halloween Man X Edt Spray |
| f3 | 15,512 | Deodorant \| Dude \| DUDE Body Powder Variety Pack |
| f2 | 22,744 | Face Moisturizers \| Brand \| Trending recent weekly trending |
| f1 | 36,560 | Beard Conditioners \| Duke Cannon Supply Co \| Duke Cannon Great American Beard Balm 1.1oz |

**Single (rank 1,753):** Eau de Toilette Men Hair Conditioner Serum with Fresh Woodnote and Spice Fragrance, lightweight, moisturizing, for daily use, brand with trusted skincare scent lineup

**分析:** 用户之前买过 Swiss Arabian 香水。IQ 的 personalized/trending/brand_loyalty 三条 lane 都锁定了 Swiss Arabian + oud note，全部 rank 2，只有 complementary lane 指向了历史里另一品牌 Jesus del Pozo (rank 1,849)。MQ-RL 最好的 query 也是 Jesus del Pozo (rank 3,390)；其余三条更离谱 (体粉、面霜、beard balm)。Single 生成了 "Eau de Toilette Men" 不带任何品牌，rank 1,753。

---

## MIND (impression pool 47~152 articles)

### Case 5: Personalized (IQ=**1**, MQ-RL=4, Single=69) — pool=80

| Arm | Generated Query (缩写) | Rank |
|---|---|---|
| **Intent-Q** | A report on **MLB's offseason free agent movements**, focusing on top free agents and the Washington Nationals' **Stephen Strasburg** ... | **1** |
| MQ-RL (best) | A high-profile sports story about the **Houston Astros' cheating scandal**, including allegations of sign-stealing ... | 4 |
| Single | Following a surge of interest in **impeachment-related developments**, a new report confirms that instructions for the inquiry came directly from President Trump ... | 69 |

**Intent-Q 全 4 条 lane:**
| Lane | Rank | Query (缩写) |
|---|---|---|
| **personalized** | **1** | A report on MLB's offseason free agent movements, focusing on Stephen Strasburg... |
| exploratory | 2 | A report on MLB's offseason moves and free agent predictions, focusing on Anthony Rendon and the Washington Nationals... |
| zeitgeist | 62 | A new impeachment hearing is underway in the U.S. House, with Adam Schiff and Devin Nunes... |
| trending | 64 | Three school workers have been charged in the death of a special needs student following a restraint incident... |

**MQ-RL 全 4 条:**
| Query | Rank | Content |
|---|---|---|
| f1 (best) | 4 | Houston Astros' cheating scandal, allegations of sign-stealing, testimony from Mike Fiers and Yu Darvish... |
| f3 | 46 | Meghan McCain and Donald Trump Jr. confrontation on "The View"... |
| f0 | 62 | U.S. government's impeachment inquiry, testimony from Alexander Vindman... |
| f2 | 74 | A personal health transformation narrative, woman who lost 75 pounds... |

**Single (rank 69):** Following a surge of interest in impeachment-related developments...

**分析:** 读者点击历史有棒球新闻。IQ 的 personalized 和 exploratory 两条 lane 都抓到了棒球话题 (rank 1 和 2)，zeitgeist/trending 转向了其他新闻周期。MQ-RL 最好的 query 是 sports-adjacent (Astros 偷暗号丑闻, rank 4) 但不匹配具体兴趣。Single 完全坍塌到 session 主流话题 (impeachment)，rank 69。

---

### Case 6: Trending (IQ=**1**, MQ-RL=17, Single=60) — pool=141

| Arm | Generated Query (缩写) | Rank |
|---|---|---|
| **Intent-Q** | **Dwayne Johnson** announces the 2021 release date for **'Black Adam'**, a major DC Universe movie ... | **1** |
| MQ-RL (best) | A recent news report about a **family tragedy in Mexico** involving the killing of American citizens ... | 17 |
| Single | A family of American Mormons has been devastated by the **murder of nine members in northern Mexico** ... | 60 |

**Intent-Q 全 4 条 lane:**
| Lane | Rank | Query (缩写) |
|---|---|---|
| **trending** | **1** | Dwayne Johnson announces 'Black Adam' 2021 release date, DC Universe movie... |
| zeitgeist | 11 | A surge of stories centered on Saugus High School, following a local incident... |
| exploratory | 45 | Funeral preparations for nine American family members killed in Mexico... |
| personalized | 61 | Mourners arriving in northern Mexico for funerals of nine American family members... |

**MQ-RL 全 4 条:**
| Query | Rank | Content |
|---|---|---|
| f2 (best) | 17 | Family tragedy in Mexico involving the killing of American citizens... |
| f0 | 19 | Celebrity controversy, public figure making offensive remarks on a talk show... |
| f1 | 21 | Transgender woman who has made significant historical contributions... |
| f3 | 96 | Major live television event, live performance of "The Little Mermaid"... |

**Single (rank 60):** A family of American Mormons has been devastated by the murder of nine members in northern Mexico...

**分析:** target 是 Black Adam 上映日期公告。IQ Trending lane 识别娱乐趋势，rank 1；zeitgeist lane 也到了 rank 11。MQ-RL 四条 query 没有一条抓到娱乐趋势，最好的是 Mexico family tragedy (rank 17)。Single 也坍塌到 Mexico tragedy，rank 60。

---

### Case 7: Zeitgeist (IQ=**1**, MQ-RL=18, Single=42) — pool=121

| Arm | Generated Query (缩写) | Rank |
|---|---|---|
| **Intent-Q** | A new surge of stories centered on the **Houston Astros**, tied to the FBI and recent allegations of **sign-stealing** during the 2017 season ... | **1** |
| MQ-RL (best) | A detailed dyno test of the **2020 Chevrolet Corvette** revealing its actual horsepower output ... | 18 |
| Single | A **2020 Chevrolet Corvette** was recently dyno-tested and found to produce significantly more power than previously reported ... | 42 |

**Intent-Q 全 4 条 lane:**
| Lane | Rank | Query (缩写) |
|---|---|---|
| **zeitgeist** | **1** | Houston Astros, FBI and recent allegations of sign-stealing during the 2017 season... |
| trending | 28 | Stephen Curry has publicly criticized Michael Jordan for being a 'hater'... |
| personalized | 53 | Record-breaking five-million-yen snow crab auction in Tottori Prefecture, Japan... |
| exploratory | 83 | Record-breaking snow crab auction in Tottori, Japan, extreme pricing in Japanese seafood... |

**MQ-RL 全 4 条:**
| Query | Rank | Content |
|---|---|---|
| f0 (best) | 18 | Dyno test of the 2020 Chevrolet Corvette revealing actual horsepower output... |
| f3 | 60 | Recent wildfire in California's wine country, broken high-voltage power line... |
| f1 | 66 | U.S. military academy cadet found dead in West Point... |
| f2 | 115 | John Krasinski and Emily Blunt, 9-year marriage, parenting... |

**Single (rank 42):** A 2020 Chevrolet Corvette was recently dyno-tested and found to produce significantly more power than previously reported...

**分析:** target 是 Astros 偷暗号调查的 breaking story。IQ Zeitgeist lane 直接抓到了这个新闻周期信号，rank 1；trending lane 也是体育相关 (Curry vs Jordan, rank 28)。MQ-RL 和 Single 都锁在了用户的汽车兴趣上 (Corvette dyno test)，完全错过了体育新闻周期。

---

### Case 8: Exploratory (IQ=**2**, MQ-RL=25, Single=22) — pool=47

| Arm | Generated Query (缩写) | Rank |
|---|---|---|
| **Intent-Q** | A state trooper in Kalamazoo stops a driver operating a **banana-themed 1993 Ford F-150**, choosing a $20 fine instead of a ticket ... | **2** |
| MQ-RL (best) | A story about a **Utah death-row inmate** who killed his brother's wife and toddler, featured in a best-selling book ... | 25 |
| Single | A **college gymnast died** in a training accident in Connecticut after suffering a spinal cord injury ... | 22 |

**Intent-Q 全 4 条 lane:**
| Lane | Rank | Query (缩写) |
|---|---|---|
| **exploratory** | **2** | State trooper in Kalamazoo, banana-themed 1993 Ford F-150, $20 fine... |
| trending | 13 | College gymnast from Milford, Connecticut, died after a training accident... |
| personalized | 14 | Recent NFL game, Seattle Seahawks defeat San Francisco 49ers in overtime... |
| zeitgeist | 46 | Russell Wilson leads Seahawks to dramatic overtime victory over 49ers... |

**MQ-RL 全 4 条:**
| Query | Rank | Content |
|---|---|---|
| f3 (best) | 25 | Utah death-row inmate who killed his brother's wife and toddler... |
| f2 | 26 | 20-year-old college gymnast from Milford, Connecticut, died after training accident... |
| f1 | 42 | Los Angeles Rams' $134 million contract extension for Jared Goff... |
| f0 | 44 | Seattle Seahawks' overtime victory over San Francisco 49ers... |

**Single (rank 22):** A college gymnast died in a training accident in Connecticut after suffering a spinal cord injury...

**分析:** target 是一篇 quirky 的香蕉卡车新闻。IQ Exploratory lane 专门捕捉读者习惯之外的内容，rank 2。其余三条 IQ lane 都在 session 引力场内 (NFL, gymnast)。MQ-RL 四条 query 全部指向严肃话题 (death row, gymnast death, NFL)，最好 25。Single 也是 gymnast death，rank 22。这个例子里 MQ-RL 和 Single 差距不大 (25 vs 22)，但 IQ 的 exploratory lane 能跳出 session 引力场。

---

## 核心 takeaway

Named intent labels 把每条 lane 导向不同的检索目标：
- **Intent-Q** 的每条 lane 各有职责 (个性化复购 / 补货 / 品牌忠诚 / 趋势 / 时代精神 / 探索)，query 精确匹配 intent 语义
- **MQ-RL** 四条无标签 query 漂移到重叠区域，通常复制历史商品或跟踪 session 主流话题
- **Single** 坍塌到历史中最 salient 的单一信号上，丢掉所有细粒度 intent 信息

特别值得注意的模式：
1. IQ 的多条 lane 经常协同指向同一目标 (Case 2: 三条 lane 都指 Maybelline；Case 4: 三条 lane 都指 Swiss Arabian)
2. Trending/Zeitgeist lane 能跳出用户历史的品类锁定 (Case 3: 从洗发水跳到指甲油；Case 7: 从汽车跳到体育新闻)
3. Exploratory lane 能发现 session 引力场之外的 quirky 内容 (Case 8: 香蕉卡车)

这解释了为什么 aggregate number 上 Intent-Q 显著优于 MQ-RL：不是路径数量的问题，而是 intent 结构引导的问题 (RQ3)。
