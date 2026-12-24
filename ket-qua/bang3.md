**A. Primary analysis, number of tests set by the original model at its own threshold: 1,696 of 2,708 people, or 626 per 1,000**

| Method | Lost, n | Gained, n | Lost per 100* (95% CI) | Sensitivity, % (95% CI) | Specificity, % | AUC | Proposed minus this method, lost per 100* (95% CI) | p |
|---|---|---|---|---|---|---|---|---|
| Original model, not updated | 0 | 0 | 0 | 80.7 | 39.5 | 0.642 | | |
| Retraining at the source site, new random seed only | 11.0 | 14.4 | 4.9 (3.0 to 6.9) | 81.9 (77.9 to 85.7) | 39.6 | 0.659 |  |  |
| Full retraining | 17.8 | 34.6 | 7.9 (5.0 to 11.3) | 86.7 (82.9 to 90.2) | 40.1 | 0.737 | 0.4 (-3.5 to 4.2) | >0.999† |
| LoRA | 29.6 | 41.8 | 13.1 (9.3 to 17.1) | 85.1 (81.1 to 88.7) | 40.0 | 0.724 | -4.9 (-9.3 to -0.5) | 0.095† |
| Learning without Forgetting | 8.2 | 22.4 | 3.6 (1.6 to 6.0) | 85.8 (81.9 to 89.5) | 40.0 | 0.736 | 4.6 (1.2 to 8.3) | 0.035† |
| Focal Distillation | 3.6 | 11.4 | 1.6 (0.5 to 3.0) | 83.5 (79.2 to 87.4) | 39.8 | 0.688 | 6.6 (3.2 to 10.4) | <0.001 |
| One branch per site | 17.6 | 30.8 | 7.8 (4.6 to 11.2) | 85.4 (81.4 to 89.3) | 40.0 | 0.717 | 0.4 (-3.4 to 4.4) | >0.999† |
| Selected experts (proposed) | 18.6 | 34.4 | 8.2 (4.9 to 11.8) | 86.4 (82.4 to 90.1) | 40.1 | 0.708 |  |  |
| Random experts (control) | 18.6 | 30.0 | 8.2 (5.9 to 10.7) | 84.8 (81.4 to 87.9) | 39.9 | 0.697 | 0.0 (-2.6 to 2.7) | >0.999 |

**B. Planned secondary analysis, same proportion tested as with the older commercial version: 1,568 of 2,708 people, or 579 per 1,000**

| Method | Lost, n | Gained, n | Lost per 100* (95% CI) | Sensitivity, % (95% CI) | Specificity, % | AUC | Proposed minus this method, lost per 100* (95% CI) | p |
|---|---|---|---|---|---|---|---|---|
| Original model, not updated | 0 | 0 | 0 | 75.4 | 44.1 | 0.642 | | |
| Retraining at the source site, new random seed only | 10.6 | 21.2 | 5.0 (3.2 to 7.1) | 79.1 (74.9 to 83.1) | 44.5 | 0.659 |  |  |
| Full retraining | 21.2 | 43.8 | 10.0 (6.6 to 14.0) | 83.4 (79.3 to 87.3) | 45.0 | 0.737 | -0.2 (-4.4 to 4.0) | >0.999† |
| LoRA | 30.6 | 52.2 | 14.5 (10.4 to 18.8) | 83.1 (79.0 to 86.9) | 45.0 | 0.724 | -4.6 (-9.3 to 0.0) | 0.159† |
| Learning without Forgetting | 8.8 | 32.2 | 4.2 (2.0 to 6.7) | 83.7 (79.6 to 87.6) | 45.1 | 0.736 | 5.7 (2.0 to 9.6) | 0.010† |
| Focal Distillation | 2.2 | 16.4 | 1.0 (0.1 to 2.4) | 80.4 (75.9 to 84.8) | 44.7 | 0.688 | 8.8 (5.0 to 13.0) | <0.001 |
| One branch per site | 19.8 | 39.0 | 9.4 (5.8 to 13.3) | 82.2 (77.8 to 86.4) | 44.9 | 0.717 | 0.5 (-3.3 to 4.3) | >0.999† |
| Selected experts (proposed) | 20.8 | 39.0 | 9.9 (6.1 to 14.0) | 81.9 (77.4 to 86.1) | 44.9 | 0.708 |  |  |
| Random experts (control) | 19.8 | 35.4 | 9.4 (6.8 to 12.1) | 80.9 (77.1 to 84.5) | 44.8 | 0.697 | 0.5 (-2.3 to 3.4) | 0.786 |

*Per 100 people with TB detected by the original model. Within each panel, every row uses the same number of tests. Values are means over five random seeds. CI: confidence interval from 10,000 bootstrap samples of people. †Holm-adjusted for the four secondary comparisons. AUC was calculated from the scores of all test folds together, which gives values that are too low for some methods, mainly LoRA; Table S11 shows AUCs within folds.
