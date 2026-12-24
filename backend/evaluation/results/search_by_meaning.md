# Search by meaning only (baseline)

420 development contracts, 5498 checks where the clause exists, 11320 marks. Plain RAG reads the top 5.

| Results read | At least one mark found | Share of all marks found |
|---|---|---|
| 1 | 32.6% | 27.8% |
| 3 | 55.9% | 49.9% |
| 5 | 67.8% | 61.6% |
| 10 | 81.6% | 75.7% |
| 20 | 91.1% | 86.6% |

9% of the contracts have 5 chunks or fewer, so search cannot miss in them.

At least one mark found, by clause type, hardest first:

| Clause type | Contracts | Top 5 | Top 20 |
|---|---|---|---|
| Exclusivity | 150 | 18% | 67% |
| Post-Termination Services | 149 | 41% | 79% |
| Most Favored Nation | 26 | 46% | 81% |
| Volume Restriction | 65 | 48% | 78% |
| Effective Date | 314 | 48% | 86% |
| Covenant Not To Sue | 83 | 48% | 90% |
| Irrevocable Or Perpetual License | 62 | 52% | 81% |
| Non-Disparagement | 31 | 52% | 74% |
| Third Party Beneficiary | 25 | 52% | 80% |
| Change Of Control | 101 | 53% | 85% |
| Minimum Commitment | 134 | 55% | 82% |
| Parties | 419 | 56% | 93% |
| Liquidated Damages | 50 | 58% | 92% |
| Non-Compete | 94 | 59% | 87% |
| Rofr/Rofo/Rofn | 72 | 60% | 81% |
| Revenue/Profit Sharing | 135 | 61% | 87% |
| Affiliate License-Licensor | 21 | 62% | 86% |
| Competitive Restriction Exception | 56 | 62% | 80% |
| Document Name | 420 | 64% | 92% |
| No-Solicit Of Customers | 28 | 64% | 82% |
| License Grant | 208 | 66% | 94% |
| Termination For Convenience | 159 | 67% | 96% |
| Unlimited/All-You-Can-Eat-License | 12 | 67% | 75% |
| Affiliate License-Licensee | 49 | 67% | 92% |
| Audit Rights | 167 | 68% | 93% |
| Non-Transferable License | 113 | 68% | 92% |
| No-Solicit Of Employees | 50 | 70% | 98% |
| Ip Ownership Assignment | 103 | 72% | 95% |
| Cap On Liability | 221 | 72% | 93% |
| Warranty Duration | 64 | 73% | 86% |
| Agreement Date | 391 | 76% | 95% |
| Price Restrictions | 13 | 77% | 85% |
| Governing Law | 359 | 84% | 96% |
| Anti-Assignment | 305 | 85% | 97% |
| Expiration Date | 346 | 86% | 97% |
| Joint Ip Ownership | 34 | 88% | 97% |
| Insurance | 142 | 94% | 98% |
| Notice Period To Terminate Renewal | 90 | 98% | 100% |
| Renewal Term | 147 | 98% | 100% |
| Uncapped Liability | 81 | 99% | 100% |
| Source Code Escrow | 9 | 100% | 100% |
