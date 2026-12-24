# Plan amendment 3: two more public datasets

- **Fixed on 24 December 2026, before any person-level file named below was downloaded or opened.** The commit that adds this file, `code/viec5.py` and `code/thu_viec5.py` to the public repository shows the time.
- It adds to the registered plan (osf.io/95ys8), which is not changed. The registered primary outcome stays the Ho Chi Minh City result. Everything below will be reported as added after registration and after the Ho Chi Minh City results were known.

## 1. Why

The registered analysis covers one product, one update and 280 people with TB, most of whom were tested because a radiologist had judged the film suggestive of TB. We therefore looked for every public dataset that gives, for the same films, person-level scores from two versions of the same product and a bacteriological test result. We searched DataCite and GitHub on 24 December 2026 and used our literature searches of 22 and 24 December 2026. We found two besides Ho Chi Minh City.

| | Dhaka, Bangladesh | Lima, Peru |
|---|---|---|
| Publication | Qin et al. 2022, doi:10.1371/journal.pdig.0000067 | Biewer et al. 2024, doi:10.1371/journal.pgph.0002031 |
| People | Visitors of three TB screening centres, 15 or older, all with symptoms. Everyone was asked for sputum whatever the film showed | Hospital inpatients with cough or a TB risk factor (triage cohort) |
| Published size | 12,890 films: 4,308 Xpert-positive and 8,582 sampled Xpert-negative | 387 with a culture result, 65 positive; 398 with an Xpert result, 69 positive |
| Updates | CAD4TB 6 to 7; qXR 2 to 3 | qXR 3 to 4 |
| Reference standard | Xpert MTB/RIF | Culture (main), Xpert MTB/RIF (secondary) |
| Files | `D6.csv`, `D7.csv`, `Q2.csv`, `Q3.csv`, folder `2.0 Version Comparison/Data Input`, github.com/ZZQin/MachineBGD, commit 8c5d4ecd (MIT License) | Harvard Dataverse, doi:10.7910/DVN/EOWYEQ (CC0) |

If the Lima file cannot be obtained, we will say so and report Dhaka alone.

## 2. What was known when this was written

- All published totals of both studies, including the thresholds and totals in section 4, and the original authors' published R code for Dhaka.
- The names of the three columns and the size of each Dhaka file.
- From a public note by another researcher (Zenodo 10.5281/zenodo.23584850): each Dhaka file has 12,890 rows but 11,741 different identifiers; 1,088 identifiers occur more than once, in 2,237 rows.
- Our own results for Ho Chi Minh City.

Not known: any person's score or test result in these datasets, and any comparison between versions person by person.

## 3. Linking versions and counting people

**Dhaka.** The authors' code writes the four files from one table, so their rows should correspond. We first check that identifier and Xpert result are the same, row by row, in all four files.

- If they are, versions are linked by row.
- If not, versions are linked only for identifiers that occur exactly once in every file. No other linking will be tried.

The registered plan counts each person once. The repeated identifiers cannot be resolved, so the **main analysis uses only identifiers with one row**. A sensitivity analysis uses all 12,890 rows.

We will use only these four files. Other files in that repository hold more personal details than we need, so we will not open them, and there will be no subgroup analysis for Dhaka.

**Lima.** One row per patient. If a patient has several rows, we stop and find out why before counting.

## 4. Check before counting

A person is flagged if the score is **equal to or above** the threshold, as in the Dhaka authors' code. Before any two versions are compared, the published numbers below must be reproduced on all published rows.

| Dataset, version | Threshold: sensitivity (specificity) |
|---|---|
| Dhaka, CAD4TB 6 | **62: 89.9% (61.4%)**; 64: 88.3% (64.1%); 69: 80.9% (70.6%) |
| Dhaka, CAD4TB 7 | **50: 89.9% (72.8%)**; 58: 88.2% (76.0%); 44: 91.5% (69.9%) |
| Dhaka, qXR 2 | **61: 90.3% (66.8%)**; 67: 88.2% (70.2%) |
| Dhaka, qXR 3 | **60: 90.0% (74.2%)**; 65: 88.4% (76.6%); 51: 92.3% (70.0%) |
| Lima, qXR 3, culture | **0.5: 59 of 65**; 0.675: 59 of 65 |
| Lima, qXR 4, culture | **0.5: 59 of 65**; 0.7: 59 of 65 |
| Lima, qXR 3 and 4, Xpert | 0.5: 64 of 69 each; 0.6: 62 of 69 each |

Every published sensitivity must match (for Dhaka to 0.1 percentage points, and with 4,308 Xpert-positive rows). If not, we try "above the threshold" and then scores rounded to whole numbers, in this order. If none of the three matches, we stop. Differences in specificity or AUC are reported but do not stop the analysis, because lost cases are counted only among people with TB. Scores between 0 and 1 in the Dhaka files are multiplied by 100.

## 5. What is counted

Definitions are those of the registered plan. A lost case is a person with TB flagged by the older version and not by the newer one; a gained case is the reverse.

**Main result for each update:** lost cases divided by people with TB flagged by the older version, with a Clopper-Pearson 95% CI, at the thresholds in **bold** above. The original authors chose them; for Dhaka they aim at 90% sensitivity, and for Lima they are the manufacturer's threshold, at which both versions detected 59 of 65.

Secondary, for each update:

1. Bootstrap by person (10,000 samples, seed 20261224) that keeps the older threshold and selects the newer one again in each sample: the highest threshold at which the newer version detects at least as many people with TB as the older one.
2. **Same number of tests:** the newer version's threshold is the lowest at which it flags no more people than the older version. For Dhaka, Xpert-negative rows are weighted so that 19% of people have TB, the prevalence used by the original authors.
3. **Threshold unchanged:** the newer version is read at the older version's threshold; exact McNemar test for the difference in detection.
4. **Low scores:** lost cases in the lowest fifth of older-version scores, among people with TB flagged by the older version, and in the other four fifths. The same split will be added for Ho Chi Minh City.
5. The number of lost cases expected if both versions missed people independently.
6. Lima only: the same counts at thresholds 0.675 and 0.7, and with Xpert as the reference standard.

**A yardstick, descriptive only (Dhaka):** the same count when switching from one product to the other instead of updating it: CAD4TB 6 and qXR 2, CAD4TB 7 and qXR 3, in both directions, at the thresholds in bold. It shows whether an update changes detected people as much as a change of product would.

## 6. How the results will be read

- We will report every update listed here, whatever the result.
- We will write that lost cases were also found in another update only if the lower limit of the 95% CI of the main result is above 1%, the margin that the registered plan used.
- No pooled estimate and no test between updates: the two Dhaka updates concern the same people, and products, thresholds and populations differ.
- The Dhaka films were sampled by test result, so shares among people with TB can be read directly, but numbers of tests hold only for the assumed 19%.
- The software is described neutrally and only from published data. We will not say that a version is unsafe or that it meets the WHO target.
