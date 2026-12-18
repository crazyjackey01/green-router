# Check of the three conversion constants (3 Dec 2026)

The constants live in `config.COEF` and are used by `energy.py`. I checked each against public sources by web search. **Update, 3 Dec:** on your decision the WUE in `config.py` was changed from 0.84 to 0.36 (LBNL U.S. average for 2023). The table below shows what was found before the change.

| Constant | Value in code | Note in code | Finding |
|---|---|---|---|
| PUE | 1.15 | AWS 2024 public average | **Confirmed.** AWS reports a global PUE of 1.15 (its pages attribute it to 2024; some coverage dates the same figure to 2023). The 2025 figure is 1.14. |
| Grid emission factor | 0.4173 kg CO2eq/kWh | 2023 published value | **Confirmed.** Korea's national electricity emission factor for 2023 is 0.4173 tCO2eq/MWh, published in December 2025 by the national greenhouse gas statistics committee. It replaced the 2020–2022 average of 0.4541 (8.1% lower). The primary government notice was not in the search results; the figure comes from news coverage of the announcement, so cite the ministry press release in the submission. |
| WUE | 0.84 L/kWh | "industry average" | **Not confirmed.** I found no source giving 0.84 as an industry average. The only match was a secondary blog attributing 0.84 to Google for 2024, without a primary citation. Better-supported figures: 0.36 L/kWh (Lawrence Berkeley National Laboratory estimate of the U.S. average for 2023), 0.15 L/kWh (AWS, 2024), 1.8 L/kWh (typical for evaporative-cooled facilities). |

## What the WUE finding changes

- Every **percentage** in the results is unaffected. Water is a fixed multiple of electricity, so the saving rate is the same whatever the WUE.
- The **absolute** water figures scale with it. With 0.36 instead of 0.84, every millilitre figure becomes 43% of what is reported now (for example 39.5 mL per 100 questions for the gpt-4o baseline becomes 16.9 mL).
- WUE counts on-site cooling water only, not the water used to generate the electricity.

## What to do

Either find and cite the source the 0.84 came from, or switch to a cited value such as 0.36 (U.S. average, LBNL) and state it. It is one number in `config.py` (`COEF["wue_l_per_kwh"]`); `energy.py` does not need to change. Both constants also apply one country's or one company's figure to every model, which the report already lists as a limitation.

## Sources

- AWS data centers and PUE: https://aws.amazon.com/sustainability/data-centers/
- 2025 AWS summary: https://sustainability.aboutamazon.com/2025-aws-summary.pdf
- DCD on AWS's 1.15: https://datacenterdynamics.com/en/news/aws-global-data-centers-achieved-pue-of-115-in-2023
- Korea 2023 electricity emission factor (news): https://www.kukinews.com/article/view/kuk202512180131
- Korea policy briefing: https://www.korea.kr/news/policyNewsView.do?newsId=156650514
- Stanford paper citing the LBNL U.S. average WUE: https://ojs.stanford.edu/ojs/index.php/surj/article/download/4407/1933
- Vertiv on WUE and the LBNL projection: https://www.vertiv.com/en-asia/about/news-and-insights/articles/educational-articles/optimizing-water-usage-effectiveness-for-data-centers/
- Blog attributing 0.84 to Google (unverified): https://sustainableatlas.org/post/green-it-sustainable-data-centers-kpis-by-sector-with-ranges-2427
