<a name="top"></a>

![Business Cases · Data Science Field Notes](cover.svg)

# 商業問題拆解與決策練習

**第一次讀**　先說出你想問客戶的三個問題，再開「資料」。寫下算式與建議後，才開「解析」。全程用英文說結論，用中文檢查推理。題目、數據與對話均為教學改編，金額以 $ 表示。

**試讀版　·　105 分鐘**　含口說、列式與訂正。複習時先收合解析，試著用 45 秒說完「建議、數字、風險、下一步」。

| 順序 | 練習 | 時間 |
|:--|:--|--:|
| 01 | [開場與拆題](#start) · [方法速查](#tools) | 35 分 |
| 02 | [A 據點整併](#a) · [B 預算分配](#b) | 2 × 35 分 |

<a name="start"></a>

## 01　開場與拆題　／　20 min

> A retailer’s online sales are down 12%. The CEO wants a recommendation system. What would you do?

先給自己一分鐘。假設只能問三題，你會怎麼用答案改變接下來的分析？

### 第一步　確認要做的決策

| 你需要知道 | 英文問法 | 如何使用答案 |
|---|---|---|
| 決策與目標 | What decision will the CEO make based on this work? | 若決定是否投資推薦系統，需估增量毛利及建置成本。 |
| 定義與比較基準 | Is that a year-over-year drop in net sales, after returns? | 排除季節、退貨口徑和追蹤變動。 |
| 集中在哪裡 | How much of the decline comes from new versus returning customers? | 依損失金額排優先順序。 |
| 可改變的條件 | What can we change this quarter, and what’s off limits? | 確認能否動價格、流量或結帳流程。 |

**示範對話**　練習在拿到新資訊後，改變下一題。

> **You**　Could I check what changed most, traffic, conversion, or order value?
>
> **Client**　Traffic and order value were flat. Mobile conversion dropped after a release.
>
> **You**　I’d focus on mobile first. Did customers stop adding items to their carts, or did they drop off during checkout?
>
> **Client**　Add-to-cart rates were stable. Payment failures doubled.
>
> **You**　I’d check payment errors by app version and payment provider before investing in recommendations. Can we compare affected users with those still on the previous version?

舊版使用者可能有不同裝置或更新習慣。版本比較適合找線索。若能安全分批修補，再用受控測試估計修補效果。

### 第二步　建立 Issue Tree

**MECE** 的實用檢查是同一筆損失會不會算兩次，有沒有一部分無法歸類。用恆等式拆數字，再用假設找原因。原因可能互相影響。

- **淨營收** ＝ 工作階段數 × 每次工作階段訂單數 × 每單淨收入。
  - 流量：依互斥的來源分類，保留來源不明。
  - 訂單率：檢查商品頁、加購、結帳、付款各步驟。若每次最多一單且步驟依序必經，可將條件轉換率相乘。
  - 客單：件數、價格、折扣與退款。
- **營業利益** ＝ 淨營收 − 變動成本 − 固定成本。營收增加時，先檢查是否靠補貼換來。
- **優先順序**　先抓能解釋最大金額、可快速驗證且可採取行動的分支。

**動手做 · 5 min**　去年 10 萬次造訪、訂單率 5%、每單 $40。今年造訪增至 11 萬、訂單率 4%、每單仍為 $40。拆出流量與轉換的金額影響，再用英文說下一步。

<details>
<summary>核對算式與英文回答</summary>

去年 $200,000，今年 $176,000，減少 $24,000。先固定舊轉換率，新增流量帶來 $20,000。再用今年流量計算轉換損失，110,000 × (4% − 5%) × 40 = −$44,000。兩項合計 −$24,000。更換替換順序會改變交互作用的歸屬，記得說明順序。

> Higher traffic offset part of the loss. Conversion cost us $44,000 at current traffic levels, so I’d start by locating the biggest drop in the checkout funnel.

</details>

<a name="tools"></a>

## 方法速查　／　15 min

| 客戶問法 | 第一個分析 | 需要回答的追問 |
|---|---|---|
| Why did it fall? | 分解指標、分群、核對事件定義 | Which segment explains most of the loss? |
| What will happen? | 建立簡單基準，再做時間外驗證 | What do we know when we make the prediction? |
| What happens if we intervene? | 隨機試驗或有可辯護假設的準實驗 | What would have happened without the change? |
| Where should we spend? | 估反應曲線，再做限制式最佳化 | What is the next dollar worth? |

### 先把技術方案講成一個決策

> Every Monday, the team can call 500 subscribers. I’d rank eligible customers by the expected incremental profit from calling them and test the policy against current practice.

1. **時間軸**　每個週一每位合格訂戶一列。只用週一前 30 天已到達的紀錄，標籤為未來 30 天是否取消。排除已取消者。訓練資料的標籤必須在驗證起點前完整可得。
2. **Baseline**　先與目前的名單規則比較。若先做風險預測，用 Logistic Regression，再看 LightGBM 是否能在後續月份改善前 500 名的表現。
3. **指標**　Precision@500 看前 500 人有多少真的會流失。Recall@500 看涵蓋所有流失者的比例。若要把機率乘上成本，檢查預測 20% 的群體是否約有 20% 發生事件。
4. **行動效果**　高風險客戶可能無論如何都會離開。隨機分派是否致電，以未致電流失率減去致電流失率估計挽留效果。依可用樣本量決定是否細分族群。
5. **上線**　先局部試行，監控資料缺漏、名單規模、客訴和淨收益。若收益下滑，與既有規則對照並保留回退能力。

**練習 · 5 min**　假設隨機試驗的結果可推廣。A 群未致電與致電流失率為 40% 和 39%，B 群為 15% 和 10%。成功挽留一人值 $100，每通成本 $2。兩群各有 500 人，只能打 500 通。

<details>
<summary>應打給誰？如果主管只看風險分數，怎麼說服他？</summary>

A 每人期望淨值 0.01 × 100 − 2 = −$1。B 每人 0.05 × 100 − 2 = $3。選 B，500 人期望淨收益 $1,500。若估計不穩定，先看各群樣本數與效果區間，保留隨機對照。

> Group A is more likely to leave, but calling barely changes that outcome. Group B gives us an estimated three dollars per call after costs.

</details>

[回到課表](#top) · [進入案例 A](#a)

<a name="a"></a>

## A　整併據點後，顧客會去哪裡？　／　35 min

> A retailer operates stores, warehouses and an online channel. Competition is squeezing margins. Which locations would you close, and how would you protect customer loyalty?

**0–5 min**　先問三題。**5–15 min**　列出關店相對於維持現狀的損益。**15–25 min**　處理倉庫、CLV 和反例。**25–35 min**　說服營運主管並重答一次。

<details>
<summary>第一輪 · 客戶資料與澄清示範</summary>

> **You**　Are we maximizing first-year savings or long-term profit?  
> **Client**　First-year profit matters. At least 95% of orders must still arrive within two days.
>
> **You**　If a store closes, how much demand moves to another channel?  
> **Client**　We have estimates from two comparable closures. Treat them as uncertain.
>
> **You**　Which costs actually disappear within a year?  
> **Client**　Use the avoidable costs below. Headquarters costs stay fixed.

數字以 **千元／首年** 計。移轉比例指能在其他通路保留的原貢獻毛利比例。新增履約費另扣。最多關一店。

| 項目 | 北店 | 南店 |
|---|---:|---:|
| 可省固定費 | 420 | 330 |
| 原貢獻毛利 | 600 | 400 |
| 轉移保留率 | 70% | 45% |
| 新增履約費 | 60 | 40 |
| 一次性關店費 | 80 | 30 |
| 關店後兩日到貨率 | 96% | 97% |

**先算再展開**　哪家值得關？若北店只留住 50%，答案會變嗎？保留所有門市也是選項。

</details>

<details>
<summary>第二輪 · 損益、臨界值與反例</summary>

**首年增益** ＝ 可省固定費 − 原貢獻毛利 × (1 − 保留率) − 新增履約費 − 關店費。

- 北店　420 − 600 × 30% − 60 − 80 = **100 千元**。
- 南店　330 − 400 × 55% − 40 − 30 = **40 千元**。
- 北店只留 50% 時，增益為 −20 千元，改選南店。北店保留率超過 **53⅓%** 才優於維持現狀，超過 **60%** 才優於關南店。兩個門檻回答不同問題。

> **Client**　Why can’t we just close the store with the lowest accounting profit?
>
> **You**　Some allocated costs will stay with the company. I’d compare the costs we can actually avoid with the margin we lose across all channels.

**如何估轉移率？**　串接歷史會員交易、替代店距離、線上訂單與過去停業事件。找停業前趨勢相近且未承接移轉的區域，比較前後總毛利變動。先檢查平行趨勢、同期促銷與跨區外溢。只看停業後仍下單的會員會漏掉流失者。

</details>

<details>
<summary>第三輪 · 倉庫限制、CLV 與 45 秒結論</summary>

> What changes if we close a warehouse instead? How would you convince the operations team?

北店關閉後，若再關一座倉，剩餘每日容量 9,000 單，尖峰 10,500 單，模擬兩日到貨率 92%。即使能再省錢，方案仍不符合限制。先模擬各郵遞區號到倉庫的路徑、運輸費、尖峰容量和交期，再評估備援運力。關倉和關店會互相影響，不能直接相加兩案節省額。

**CLV**　每期預期貢獻毛利乘以該期仍活躍的機率，折現後加總。若第 2 年每位活躍顧客貢獻 $120，關店讓第 2 年活躍率從 80% 降至 70%，折現率 10%，今天每人損失 120 × 0.10 ÷ 1.1² ≈ **$9.92**。不要重複扣已計入首年的損失。

**落地**　先在租約到期前做可逆的取貨點替代試行，追蹤跨通路毛利、客訴、留存與交期。試行無法完全複製永久關店，應列出估計範圍。

> I’d test the North closure first. It could add $100,000 in year one while keeping two-day delivery at 96%. The decision hinges on demand transfer. Below 60%, South becomes the better choice. I’d validate that assumption with a local pilot and keep the warehouse open for now.

</details>

[回課表](#top)　·　[下一題 B](#b)

<a name="b"></a>

## B　把預算分給 1,000 家零售商　／　35 min

> A brand has a fixed promotional budget and 1,000 retail partners. How should it allocate funding, and how would you estimate the effect of a price cut?

**0–5 min**　釐清誰出資與誰獲利。**5–15 min**　手算價格彈性。**15–25 min**　寫決策變數、目標函數與限制式。**25–35 min**　算配置、解釋風險。

<details>
<summary>第一輪 · 先問目標，再算降價是否划算</summary>

> Whose profit are we optimizing, the brand’s or the retailer’s? Is the budget a cap or a spending requirement? Can each partner choose more than one offer?

客戶希望最大化品牌的增量貢獻，預算是上限。每店只能選一個方案，也可以不促銷。先看直營試點，售價從 $100 降至 $90，週銷量從 100 增至 120，單位變動成本 $60。假設沒有其他費用。

**請先回答**　以原值作分母，價格彈性多少？營收與貢獻毛利各變多少？降價後至少要賣幾件才不虧掉原有毛利？

</details>

<details>
<summary>第二輪 · Price elasticity 與因果辨識</summary>

| 指標 | 計算 | 解讀 |
|---|---|---|
| 價格彈性 | 20% ÷ (−10%) = **−2** | 用起始值計算的區間近似。若用中點法，結果約 −1.73。 |
| 營收 | 10,800 − 10,000 = **+800** | 銷量增幅抵過價格下降。 |
| 貢獻毛利 | 30 × 120 − 40 × 100 = **−400** | 原本就會買的人也拿到折扣。 |
| 打平銷量 | 4,000 ÷ 30 = 133.33 | 整數至少 **134 件**。 |

> How would you estimate elasticity if discounts are usually offered when demand is weak?

促銷時機與需求相關，直接比前後可能偏誤。優先在相似商圈分層隨機分配價格，避開跨店套利並記錄缺貨。只有歷史資料時，可用 log(Q) 對 log(P) 迴歸，控制門市、商品、週別和促銷曝光。係數可描述條件彈性，因果解讀還需要可信的外生價格變化。零銷量不能直接取對數。

</details>

<details>
<summary>第三輪 · 配置練習，先自己寫出模型</summary>

縮成三家店。每格為「預算支出 / 已扣補貼的增量貢獻」，單位千元。總額上限 30，每店也可選 0 / 0。

| 店 | 基本方案 | 加強方案 |
|---|---:|---:|
| A | 10 / 9 | 20 / 12 |
| B | 10 / 8 | 20 / 15 |
| C | 10 / 4 | 20 / 6 |

先算最佳組合。若合約規定 C 至少拿到 10，答案如何變化？若預算突然多 10，新增價值多少？

</details>

<details>
<summary>第四輪 · 最佳解、限制式與英文結論</summary>

- **Decision variable**　xᵢⱼ ∈ {0,1} 表示店 i 是否選方案 j，包含不投放。
- **Objective**　最大化 Σᵢ Σⱼ gᵢⱼ xᵢⱼ。g 是相較不促銷的增量貢獻，已扣補貼，不再扣一次。
- **Constraints**　每店 Σⱼ xᵢⱼ = 1，總支出 Σᵢ Σⱼ cᵢⱼ xᵢⱼ ≤ 30。可加入區域最低分配、庫存、履約容量與品牌規定。
- **假設**　各店收益可相加。若鄰店互搶客人，改以商圈估聯合收益，或加入相鄰門市同時投放的懲罰。

本題每一階段都花 10，邊際收益依序為 A (9, 3)、B (8, 7)、C (4, 2)。每店邊際遞減，所以可依序挑 9、8、7。選 **A 基本 + B 加強 = 24**。若強制納入 C，三店基本共 **21**。原情境預算增至 40 時加 C 基本，總額 **28**，額外價值 **4**。

**放大到 1,000 家**　各方案成本不等或有跨店限制時，按 ROI 排名可能錯過最佳組合。用混合整數規劃，與平均分配、現行策略對照。在留出商圈做實驗，追蹤增量毛利及促銷後銷量回落。

> I’d fund the basic offer at A and the larger one at B. That generates an estimated $24,000 in incremental contribution. Requiring coverage at C costs us $3,000 in this example. I’d show the client that trade-off and validate the estimates in a regional pilot.

</details>

[回課表](#top)　·　[重練 A](#a)

