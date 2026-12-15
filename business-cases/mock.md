# 02　限時半模考　／　50 min

[01　引導練習](README.md)　 /　 **02　限時半模考**　 /　 [03　歷屆案例](cases.md)　 /　 [複習卡](review.md)

這五題是原創練習。每題 **20 分**，前 8 分鐘英文作答，後 2 分鐘對答案。想測連續應答，就先做完五題再訂正。解法可不同，依推理給分。

| 作答紙 | Q1 | Q2 | Q3 | Q4 | Q5 | Total |
|---|---|---|---|---|---|---|
| 初次 | /20 | /20 | /20 | /20 | /20 | /100 |
| 重做 | /20 | /20 | /20 | /20 | /20 | /100 |

<a name="q1"></a>

## Q1　What changed in the sales funnel?

> A retailer’s conversion rate fell. The mobile team wants to roll back its most recent release. What would you check before agreeing?

| Device | Prior visits | Prior orders | Current visits | Current orders |
|---|---:|---:|---:|---:|
| Desktop | 8,000 | 480 | 4,000 | 240 |
| Mobile | 2,000 | 40 | 6,000 | 120 |

1. Ask two clarifying questions. Quantify the overall decline.
2. Separate the traffic mix effect from within-device changes.
3. Would you roll back? What could still be hidden?

<details>
<summary>Q1　解答與配分</summary>

**4 分**　各 2 分。Are orders and visits tracked consistently in both periods? Which users were actually exposed to the release?

**6 分**　前期 520 / 10,000 = 5.2%，本期 360 / 10,000 = 3.6%，下降 1.6 個百分點，相對降幅約 30.8%。兩期率和百分點各 2 分。

**6 分**　桌機均 6%，手機均 2%。用本期流量占比套上前期裝置轉換率，40% × 6% + 60% × 2% = 3.6%。組成變動解釋全部觀察降幅。兩個裝置率、重加權、解讀各 2 分。

**4 分**　暫不回滾。手機平均值仍可能掩蓋版本、通路或新舊客差異，檢查實際曝光與同時期對照。決策與驗證各 2 分。

> The shift toward mobile explains the full aggregate decline. Before rolling back, I’d compare exposed and unexposed users within comparable mobile segments.

</details>

<a name="q2"></a>

## Q2　Should we launch free returns?

> Customers were randomly assigned to two groups of 10,000 each. Control generated 800 orders and treatment generated 920. Each order contributes $30 before the new policy. Free returns cost an extra $3 per treatment order. Assume at most one order per customer.

1. Calculate absolute lift, relative lift and incremental profit.
2. What is the break-even cost per treatment order?
3. Would you launch now? Identify an uncertainty and one guardrail.

<details>
<summary>Q2　解答與配分</summary>

**4 分**　8% → 9.2%，絕對增加 1.2 個百分點，相對提升 15%。各 2 分。

**6 分**　增量 120 單 × $30 = $3,600，成本 920 × $3 = $2,760，淨增 **$840**，每位分派至實驗組的顧客增益 $0.084。三個金額各 2 分。只對新增訂單收成本會高估利潤。

**4 分**　$3,600 / 920 ≈ **$3.91**。分母與結果各 2 分。

**6 分**　用每位隨機分派顧客的貢獻衡量。簡化為每人購買獲利 $27 或 $30，未買為 0。平均差標準誤約 √[(27² × .092 × .908 + 30² × .08 × .92) / 10,000] = $0.113。95% 常態近似區間約 [−$0.14, $0.31]。等退貨期成熟，依事先設定的樣本與決策規則評估，另看退貨率、處理時間。風險、護欄、決策各 2 分，不要求手算區間。

> Conversion rose, but the estimated net gain is only 8.4 cents per customer. I’d wait for returns to mature and check the profit interval before expanding.

</details>

<a name="q3"></a>

## Q3　Can we trust the 0.96 AUC?

> A model scores invoices at issue time to predict whether they will remain unpaid 30 days later. Features include invoice amount, customer history, collection calls in the following week and the final payment status. A random split yields an AUC of 0.96. The team can follow up on 200 invoices a day.

1. Identify leakage and specify a valid snapshot.
2. Propose a split for an October test period and a baseline.
3. Choose an offline metric and explain how to measure business value.

<details>
<summary>Q3　解答與配分</summary>

**6 分**　未來七天催收電話與最終付款狀態各扣除一欄，各 2 分。歷史統計以發票開立時已知的結果為限，2 分。

**6 分**　例如 7 月底前訓練、8 月驗證、9 月等待標籤成熟，10 月最後測試。模擬 8 月初訓練時還要再排除 7 月尚未滿 30 天的發票。10 月底開立的發票必須等到 11 月滿期後才評分。時間順序、標籤成熟、對照現有帳齡或歷史逾期率規則各 2 分。

**8 分**　每天算 Precision@200，衡量能接觸到多少逾期帳款。若金額差異大，加入可追回金額。將可比較客戶隨機分派至新舊策略，兩組維持等比例容量，衡量固定期限內增量回款扣聯絡成本。同客戶多張發票避免跨組。容量、金額、實驗、淨值各 2 分。

> I wouldn’t use the reported AUC. Two features arrive after scoring. I’d rebuild the snapshots and test whether the new contact list recovers more cash at the same staffing level.

</details>

<a name="q4"></a>

## Q4　Which staffing plan survives peak demand?

> A basic shift costs $100 and handles 40 tickets. A specialist shift costs $160 and handles 70. We need capacity for 180 tickets and at least one specialist. At most two specialists are available. Shifts are indivisible.

1. Write the optimization problem and solve it.
2. What changes at 190 tickets?
3. What assumption could make your solution operationally unsafe?

<details>
<summary>Q4　解答與配分</summary>

**8 分**　令 b、s 為非負整數。最小化 100b + 160s，限制 40b + 70s ≥ 180，1 ≤ s ≤ 2。變數、目標、需求、專員限制各 2 分。

**6 分**　固定 s = 1，需 b = 3，容量 190，成本 $460。固定 s = 2，需 b = 1，容量 180，成本 **$420**。各方案及選擇各 2 分。

**4 分**　190 件時，兩位專員要加兩個基本班，$520。改選一專員三基本班 **$460**。各 2 分。

**2 分**　日總量忽略時段尖峰及排隊時間。可改用每小時到件分布與服務時限做壓力測試。

> Two specialists are cheapest for 180 tickets. With ten more tickets, I’d switch to one specialist and three basic shifts. I’d verify hourly coverage before scheduling.

</details>

<a name="q5"></a>

## Q5　Pitch a recommendation in 45 seconds

> A pilot cut handling time from 10 to 8 minutes across 12,000 monthly tickets. Labor costs $24 per hour. The software costs $6,000 per month. Only half of the saved hours can reduce paid labor. Repeat contacts rose from 5% to 7%.

1. Estimate monthly cash impact and the break-even share of saved hours.
2. What information about repeat contacts is missing?
3. The client says, “Time is down 20%. Why wait?” Respond in plain English.

<details>
<summary>Q5　解答與配分</summary>

**6 分**　節省 24,000 分鐘即 400 小時。可減少付薪 200 小時，省 $4,800。扣月費後 **−$1,200／月**。時間、可省現金、淨值各 2 分。

**4 分**　若不計額外重工，打平需要 6,000 / (400 × 24) = **62.5%** 的省時可兌現。算式與解讀各 2 分。

**4 分**　確認重複聯絡的分母、觀察天數、案件難度與總件數是否已包含重工。若 12,000 是原始案件且每宗重聯增加一次處理，才可估額外 240 次。避免重複扣款。兩個有效檢查各 2 分。

**6 分**　明確建議、量化理由、改變決策的條件各 2 分。

> I’d hold off on a full rollout. We save 400 hours a month, but only half reduce payroll. That leaves a $1,200 monthly gap before any extra repeat contacts. I’d renegotiate the fee and test whether service quality recovers.

</details>

---

**複盤**　每題把失分標成「漏問、列式、假設、口說」其中一項。重做分數最低的一題，再進入 [03　歷屆案例 →](cases.md)。
