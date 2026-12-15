# 04　隔天閉卷複習　／　15 min

[01　引導練習](README.md)　 /　 [02　限時半模考](mock.md)　 /　 [03　歷屆案例](cases.md)　 /　 **複習卡**

**前 10 分鐘**　每題限時 60 秒。每題能說出決策、依據各得 1 分。全部答完再開答案。  
**最後 5 分鐘**　挑兩題失分最多的題目，依序重講「我建議什麼、依據、可能改變決策的條件、下一步」。

| # | Say it aloud |
|---|---|
| 01 | A store saves $300K but puts $500K of margin at risk. What transfer rate breaks even if there are no other costs? |
| 02 | A price cut raised revenue. What else must be true for contribution to rise? |
| 03 | A market grew new users by 20%. Conversion fell from 6% to 5%. What happened to new paying users? |
| 04 | Visits fell 10%. Revenue per visit rose 10%. Is revenue flat? |
| 05 | CTR rose and orders fell. Which metric should govern a launch? |
| 06 | Underestimation costs twice as much per minute as overestimation. What forecast quantile would you consider? |
| 07 | An extra 20 alerts prevent one failure worth $4,000. What is the most we should spend per additional alert? |
| 08 | Why might engagement fall if each cohort is stable? |
| 09 | Why might a 2% fraud risk deserve priority over a 10% risk? |
| 10 | Two cranes handle 80 tonnes per hour each. The conveyor handles 130. How long for 650 tonnes? |

<details>
<summary>01–05　核對答案與錯題回看</summary>

1. 300 − 500 × (1 − r) = 0，所以 **40%**。再跟其他備選方案比。[A 據點](cases.md#a)
2. 新單位貢獻 × 新銷量要超過舊總貢獻，另扣未計入的新增促銷費。注意原本就會買的顧客也拿到折扣。[B 預算](cases.md#b)
3. 1.2 × 5% / 6% = 1，新增付費人數**持平**。確認觀察窗相同。[C 成長](cases.md#c)
4. 0.9 × 1.1 = .99，**下降 1%**。兩個百分比的基數不同。[D 營收](cases.md#d)
5. 若靠成交獲利，優先比較每位分派使用者的淨貢獻及其不確定性，同時觀察退款率。[E 排序](cases.md#e)

</details>

<details>
<summary>06–10　核對答案與錯題回看</summary>

6. 每分鐘損失固定且沒有其他罰款時，用 2 / (2 + 1) ≈ **第 67 百分位**，降低低估風險。[F 配送](cases.md#f)
7. $4,000 / 20 = **$200**。若只「預測到」而未確定能防止，還要乘上防止機率。[G 設備](cases.md#g)
8. 較低活躍族群占比上升。用固定權重重算，並檢查每群觀察期。[H 訂閱](cases.md#h)
9. 比較機率 × 損失 × 可防止比例 − 審查與摩擦成本。其他條件相同，2% 那筆的損失若超過另一筆五倍就優先。[I 支付](cases.md#i)
10. 650 / min(160, 130) = **5 小時**。輸送帶限制吞吐量。[J 港口](cases.md#j)

</details>

## 卡住時怎麼接話

| 情況 | 可以直接說的英文 |
|---|---|
| 需要時間 | Could I take a moment to organize my thoughts? |
| 缺一筆關鍵資料 | Do we know how much of that cost actually goes away? |
| 對方沒有數據 | I’ll use a range and show where the decision changes. |
| 被挑戰假設 | That would change my recommendation. Let me recalculate the break-even point. |
| 遇到模型追問 | I’d compare it with the current rule using the same data window and operating budget. |
| 收尾 | I’d start with ___. We expect ___, provided ___. I’d verify that by ___. |

**二刷**　[漏掉分群](mock.md#q1)　／　[忽略成本](mock.md#q2)　／　[資料洩漏](mock.md#q3)　／　[沒列限制式](mock.md#q4)　／　[英文結論太長](mock.md#q5)
