<a name="top"></a>

![Business Cases · Data Science Field Notes](cover.svg)

# 商業問題拆解與決策練習

**01　引導練習**　 /　 [02　限時半模考](mock.md)　 /　 [03　歷屆案例](cases.md)　 /　 [複習卡](review.md)

第一次做，先用英文問客戶三個問題，再列一個算式，最後用 45 秒說出建議。每題都可以展開核對。金額以美元計算，K 代表千。時間包含思考、口說、手算與訂正。

| 階段 | 今天要完成的事 | 分鐘 |
|:--|:--|--:|
| 01　跟著做 | [拆題](#start) · [預測與行動](#tools) · [資源配置](#allocation) · [模型判斷](#error) | 55 |
| 02　獨立做 | [五題半模考](mock.md) · 每題 8 分鐘作答、2 分鐘訂正 | 50 |
| 03　歷屆案例 | [A–B 台灣](cases.md#a) · [C–E 成長與營運](cases.md#c) · [F–G 預測](cases.md#f) · [H–J 短題](cases.md#h) | 185 |
| 04　隔天回想 | [閉卷複習與錯題索引](review.md) | 另計 15 |

**3 小時**　做完 01、02 和 A、B，留 5 分鐘重講最卡的題目。  
**4 小時**　再做 C、D、E 和 F。  
**4 小時 50 分**　完整走完 01–03。隔天重做答不順的題目。

> **作答紙**　Decision ___ / Three questions ___ / Breakdown ___ / Evidence ___ / Recommendation ___ / What would change my mind? ___

---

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

## 02　方法速查　／　15 min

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

<a name="allocation"></a>

## 03　資源配置　／　10 min

> Two teams share five analyst-days this week. Which projects would you approve?

**先問一句**　Can we deliver part of a project and still capture some value?

客戶說每案需全做完才有收益，三個案子互不影響。下表已扣人力成本。

| Project | 天數 | 預期淨收益 | 每天收益 |
|---|---:|---:|---:|
| P　定價監測 | 3 | $900 | $300 |
| Q　缺貨提醒 | 2 | $580 | $290 |
| R　退款核對 | 4 | $1,240 | $310 |

1. Which projects would you choose? Would ranking by value per day work?
2. What changes if R becomes mandatory?
3. What’s the most you would pay for one extra day without the mandatory requirement?

<details>
<summary>提示 · 如何從商業語言寫成數學式</summary>

每案只需回答「做或不做」。用 0 或 1 表示選擇，把可用天數寫成不等式。先排除不可行組合，再比收益。多一天的價值等於兩次最佳解的差額。

</details>

<details>
<summary>解析 · 先列可行組合，再談演算法</summary>

**變數**　p、q、r ∈ {0,1}。最大化 900p + 580q + 1,240r，限制 3p + 2q + 4r ≤ 5。

- 五天內只能選單案、P + Q 或全不做。P + Q 收益 **$1,480**，比先選每日價值最高的 R 多 $240。
- 若 r = 1，只剩一天，收益 $1,240。合規要求的機會成本是 $240。
- 六天能做 R + Q，收益 $1,820。多一天最多值得額外支付 **$340**，假設其他收益與成本不變。剛好支付 $340 時無差異。

> I’d approve P and Q. The highest daily return leaves a day we can’t use. A sixth day would change the mix and add $340 before any extra staffing fee.

</details>

<a name="error"></a>

## 04　模型判斷　／　10 min

> A quality team can inspect 100 products a day. A missed defect costs $80. Each inspection costs $5 and catches every defect. Which policy should we use?

同一天有 1,000 件商品，其中 40 件有瑕疵。政策 A 挑 100 件、找到 30 件瑕疵。政策 B 挑 50 件、找到 26 件。完整真值來自事後全面稽核。

**先算**　兩者的 Precision、Recall 和總成本。若漏掉一件只損失 $40，選擇會變嗎？

<details>
<summary>提示 · 把 Actual 放在列，Predicted 放在欄</summary>

對政策 A 而言，預測陽性就是送檢。真正有瑕疵且送檢為 TP，真正有瑕疵且沒送檢為 FN。檢查成本要算所有送檢商品。

</details>

<details>
<summary>解析 · 找到決策翻轉的成本門檻</summary>

| A 的實際狀態 | Predicted + 送檢 | Predicted − 放行 |
|---|---:|---:|
| Actual + 瑕疵 | TP 30 | FN 10 |
| Actual − 正常 | FP 70 | TN 890 |

| 政策 | Precision | Recall | 漏損 $80 時總成本 | 漏損 $40 時總成本 |
|---|---:|---:|---:|---:|
| A | 30 / 100 = 30% | 30 / 40 = 75% | 500 + 800 = **1,300** | 500 + 400 = 900 |
| B | 26 / 50 = 52% | 26 / 40 = 65% | 250 + 1,120 = 1,370 | 250 + 560 = **810** |

A 多花 $250 換少漏 4 件。每件漏損超過 **$62.50** 才值得。只有這兩個方案的資料，無法判定送檢 70 件是否更好。

> Policy A saves $70 a day at today’s loss rate. I’d revisit that choice if the cost of a missed defect drops below $62.50.

**常見追問**　固定同一組分數，降低門檻時 TP、FP 不減，FN、TN 不增。Recall 不降，Precision 方向不保證。ROC-AUC 由整體排序決定，單改決策門檻不改變它。

</details>

---

**現在收起答案。**　[進入 02 · 五題限時半模考 →](mock.md)　 /　[回到課表](#top)
