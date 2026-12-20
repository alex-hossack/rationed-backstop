# Deviations and clarifications log

Registered plan: OSF Secondary Data Preregistration, submitted December 18, 2026 (PREREGISTRATION.md, version 2).
Each entry below is dated and was recorded before the analysis it concerns was run on outcome data.

## D1. H5 events: count, dating and cap size (December 19, 2026)

**What was examined.** Only operation-level cap sizes (max_par_amt_redeemed) by date and bucket, from the Fiscal Data operations table. Treasury announcements were read only to date the changes. No prices, residuals, offers or accepted amounts were examined.

**Cap changes found** (nominal liquidity support, 7-30 year buckets, June 2024 to December 2026):

```
bucket       last op at old cap  first op at new cap  old cap  new cap  announcement
7Y to 10Y    2024-07-24          2024-09-10           $2bn     $4bn     2024-07-31 (Aug 2024 quarterly refunding statement and tentative buyback schedule)
10Y to 20Y   2026-08-11          2026-09-10           $2bn     $6bn     2026-08-19 (press release SB0607)
20Y to 30Y   2026-08-18          2026-09-24           $2bn     $6bn     2026-08-19 (press release SB0607)
```

- No cap change was first used after November 30, 2026; operations through December 8, 2026 kept the same caps. The question of counting post-window changes therefore does not arise.

**Decisions:**

1. **Count:** there are 3 events, on 2 announcement dates. This is fewer than the registered minimum of 4, so H5 is reported descriptively only, as registered: each event's placebo p-value, a scatter of the change in gap against dq, and no regression. H5 (g1) drops out of the Holm family, so the family is H1, H3, H6a, H6b and H6c.

2. **Dating:** each event is dated by the announcement that set the change, as registered. The July 31, 2024 refunding statement announced "up to $4 billion per operation in nominal coupon securities", but the published tentative schedule kept the 10-20 year sector at $2bn (August 28, 2024 operation). The 7-10 year change is therefore dated July 31, 2024, and the 10-20 and 20-30 year sectors are treated as unchanged on that date.

3. **Cap size on August 19, 2026:** SB0607 announced that caps would rise "by at least double", to "at least $4 billion"; operations then ran at $6bn.
   - Primary: dq uses the cap known on the announcement day ($4bn).
   - Robustness: dq uses the realized $6bn.
   - The days the $6bn size was first published in preliminary announcements are not treated as separate events.

4. **Control sectors** (nearest nominal sector whose cap did not change on that date):
   - 7-10 year event: the 10-20 year sector.
   - 10-20 and 20-30 year events: the 7-10 year sector.
   - For the 20-30 year event, the 7-10 year sector is used rather than 10-20 because 10-20 also changed.

5. **Prior operations for dq:** the 7-10 year sector had only one operation before July 31, 2024. Its dq uses that single operation's offers, which is fewer than the registered four.

## D2. Amount outstanding for H3 (December 19, 2026)

The registered H3 regressor "par accepted as a share of amount outstanding" needs each security's amount outstanding, which the registered sources do not give directly. It is approximated by the sum of offering amounts across the original auction and all reopenings, from Fiscal Data auctions data, less par bought back in earlier operations. This ignores stripping and SOMA holdings.

## D3. Placebo exclusion dates (December 19, 2026)

Placebo days exclude ±10 business days around every cap-change announcement and every quarterly refunding statement. The refunding statement dates used are listed in analysis.py (REFUNDING_DATES) and were checked against Treasury press releases before running.
