| Method | Detected by original model only, n | Detected by updated model only, n | Proportion missed by updated model*, % (95% CI) | Sensitivity, % (95% CI) | Specificity, % | AUC | Difference in proportion missed, proposed method minus comparator, percentage points (95% CI) | p value |
|---|---|---|---|---|---|---|---|---|
| **1,696 of 2,708 people (62.6%) classified as positive, as with the original model at its own threshold (primary analysis)** | | | | | | | | |
| Original model | – | – | – | 80.7 | 39.5 | 0.642 | – | – |
| Retraining with a new random seed alone | 11.0 | 14.4 | 4.9 (3.0–6.9) | 81.9 (77.9–85.7) | 39.6 | 0.659 | – | – |
| Full retraining | 17.8 | 34.6 | 7.9 (5.0–11.3) | 86.7 (82.9–90.2) | 40.1 | 0.737 | 0.4 (−3.5 to 4.2) | >0.999† |
| LoRA | 29.6 | 41.8 | 13.1 (9.3–17.1) | 85.1 (81.1–88.7) | 40.0 | 0.724 | −4.9 (−9.3 to −0.5) | 0.095† |
| Learning without Forgetting | 8.2 | 22.4 | 3.6 (1.6–6.0) | 85.8 (81.9–89.5) | 40.0 | 0.736 | 4.6 (1.2–8.3) | 0.035† |
| Focal Distillation | 3.6 | 11.4 | 1.6 (0.5–3.0) | 83.5 (79.2–87.4) | 39.8 | 0.688 | 6.6 (3.2–10.4) | <0.001 |
| Separate branch | 17.6 | 30.8 | 7.8 (4.6–11.2) | 85.4 (81.4–89.3) | 40.0 | 0.717 | 0.4 (−3.4 to 4.4) | >0.999† |
| Selected experts (proposed method) | 18.6 | 34.4 | 8.2 (4.9–11.8) | 86.4 (82.4–90.1) | 40.1 | 0.708 | – | – |
| Randomly selected experts (control) | 18.6 | 30.0 | 8.2 (5.9–10.7) | 84.8 (81.4–87.9) | 39.9 | 0.697 | 0.0 (−2.6 to 2.7) | >0.999 |
| **1,568 of 2,708 people (57.9%) classified as positive, as with the older INSIGHT CXR version (secondary analysis)** | | | | | | | | |
| Original model | – | – | – | 75.4 | 44.1 | 0.642 | – | – |
| Retraining with a new random seed alone | 10.6 | 21.2 | 5.0 (3.2–7.1) | 79.1 (74.9–83.1) | 44.5 | 0.659 | – | – |
| Full retraining | 21.2 | 43.8 | 10.0 (6.6–14.0) | 83.4 (79.3–87.3) | 45.0 | 0.737 | −0.2 (−4.4 to 4.0) | >0.999† |
| LoRA | 30.6 | 52.2 | 14.5 (10.4–18.8) | 83.1 (79.0–86.9) | 45.0 | 0.724 | −4.6 (−9.3 to 0.0) | 0.159† |
| Learning without Forgetting | 8.8 | 32.2 | 4.2 (2.0–6.7) | 83.7 (79.6–87.6) | 45.1 | 0.736 | 5.7 (2.0–9.6) | 0.010† |
| Focal Distillation | 2.2 | 16.4 | 1.0 (0.1–2.4) | 80.4 (75.9–84.8) | 44.7 | 0.688 | 8.8 (5.0–13.0) | <0.001 |
| Separate branch | 19.8 | 39.0 | 9.4 (5.8–13.3) | 82.2 (77.8–86.4) | 44.9 | 0.717 | 0.5 (−3.3 to 4.3) | >0.999† |
| Selected experts (proposed method) | 20.8 | 39.0 | 9.9 (6.1–14.0) | 81.9 (77.4–86.1) | 44.9 | 0.708 | – | – |
| Randomly selected experts (control) | 19.8 | 35.4 | 9.4 (6.8–12.1) | 80.9 (77.1–84.5) | 44.8 | 0.697 | 0.5 (−2.3 to 3.4) | 0.786 |

AUC: area under the receiver operating characteristic curve; CI: confidence interval; LoRA: low-rank adaptation. Values are means over five random seeds. *Detected by original model only divided by detected by original model. †Holm-adjusted for the four secondary comparisons. AUCs were calculated from the pooled scores of all test folds, which underestimates the AUC of some methods, mainly LoRA; AUCs within folds are shown in Table S11.
