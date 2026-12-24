# Code and results: tuberculosis cases missed after updates of chest X-ray AI software

This repository reproduces the counts, tables and figures of the manuscript *Tuberculosis cases missed after updates of chest X-ray artificial intelligence software: a retrospective diagnostic accuracy study*. Code comments and most file names are in Vietnamese; the tables below explain them. The analysis plan is registered at https://osf.io/95ys8; the registered file is included here.

## Plans

| File | Content |
|---|---|
| `ke-hoach-phan-tich.md` | Registered analysis plan, in Vietnamese. Fixed on 22 December 2026 before the person-level data were opened |
| `phu-luc-viec-3-4.md` | Technical details of the open-model experiments, in Vietnamese. Fixed on 22 December 2026 before any image was downloaded |
| `ke-hoach-bo-sung-3.md` | Amendment 3, in English: two more public datasets. Fixed on 24 December 2026 before their person-level files were downloaded |

## Data (not included)

| Data | Source |
|---|---|
| Scores and test results of 2,708 people, and their X-ray files | https://doi.org/10.5061/dryad.5tb2rbpcv |
| Scores of four software versions and Xpert results, Dhaka: files `D6.csv`, `D7.csv`, `Q2.csv`, `Q3.csv` in the folder `2.0 Version Comparison/Data Input`, commit 8c5d4ecd | https://github.com/ZZQin/MachineBGD |
| TBX11K | https://mmcheng.net/tb/ |
| Shenzhen and Montgomery sets | https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/ |
| RAD-DINO encoder, revision 110cbc18 | https://huggingface.co/microsoft/rad-dino |

Put the Dryad CSV file in `du-lieu/` and the four Dhaka files in `du-lieu/dhaka/`. Please do not use the other tables of the Dhaka repository for this purpose: they hold more personal details than are needed. Each source has its own terms of use. The National Library of Medicine asks users not to pass on the Montgomery and Shenzhen images and to cite the two papers named in the readme files of these sets.

## Part 1: commercial software (NumPy; Matplotlib for figures)

```
python code/thu_viec2.py                      # tests on synthetic data
python -I code/viec2.py "du-lieu/Lunit_Versions_-_Dryad_Data_Set.csv" code/cot.json ket-qua            # Ho Chi Minh City
python -I code/thu_viec5.py                   # tests on synthetic data
python -I code/viec5.py dhaka du-lieu/dhaka ket-qua                                                     # Dhaka
python -I code/viec5.py hcm "du-lieu/Lunit_Versions_-_Dryad_Data_Set.csv" code/cot.json ket-qua         # Ho Chi Minh City, people missed by older-version score
python -I code/bang_hinh.py                   # Table 1, Table S2, Figure 1
python -I code/bang_hinh5.py                  # Table 2, Figures 2 and 3
python -I code/viec6.py                       # exploratory: refer people positive with either version (Table S12)
```

## Part 2: open model (PyTorch, Transformers, pydicom, Pillow, Requests)

```
python code/viec3/thu.py anh                  # tests on synthetic data; also: nhiet, moe, chay, p, tham_do, lan_luot, ro_ri, lora
python code/viec3/tai_dryad.py --khoa <file with your Dryad API key>     # download, check and resize the X-ray files
python code/viec3/dac_trung.py --ra nguon.npz --nlm <folder> --tbx <TBX11K folder>          # features, source data (GPU)
python code/viec3/dac_trung.py --ra hcm.npz --hcm du-lieu/anh-hcm --csv <CSV>               # features, Ho Chi Minh City (GPU)
python code/viec3/chay.py --dac-trung nguon.npz hcm.npz --csv <CSV> --goc goc.pt --ra ket-qua/viec34                          # main analysis
python code/viec3/chay.py --dac-trung nguon.npz hcm.npz --csv <CSV> --goc goc.pt --ra ket-qua/viec34-lan-luot --lan-luot      # one X-ray system at a time
PY=python code/viec3/chay_lora.sh <working folder>                       # LoRA (GPU), resumable; see the note on temperature
cp <working folder>/lora.npz ket-qua/viec34-lora.npz
python code/viec3/chay.py --ra ket-qua/viec34 --gop ket-qua/viec34-lora.npz     # add LoRA; also recalculates all results from the saved scores, without training
python code/viec3/noi_cu.py --dac-trung nguon.npz hcm.npz --goc goc.pt --ra ket-qua/viec34-noi-cu.json
python code/viec3/tham_do.py ket-qua/viec34                              # exploratory analyses (Tables S9 to S11)
python code/kiem_doc_lap.py                   # independent recount from the saved scores
python -I code/bang_hinh4.py                  # Table 3 and Figure 4
```

| File | Purpose |
|---|---|
| `code/viec2.py` | People with TB detected by only one version in Ho Chi Minh City |
| `code/viec5.py` | People with TB detected by only one version in Dhaka; first checks that the published accuracy is reproduced |
| `code/viec3/anh.py` | Image processing shared by all datasets |
| `code/viec3/dac_trung.py` | Labels of each dataset and feature extraction |
| `code/viec3/moe.py` | Classifier with six experts and the updating methods |
| `code/viec3/chay.py` | Cross-validation, choice of settings, scoring and bootstrap |
| `code/viec3/lora.py` | LoRA updates |
| `code/kiem_doc_lap.py` | Independent recount |
| `ket-qua/viec2.json`, `viec5-dhaka.json`, `viec5-hcm.json`, `viec5-do-nhay-bang.json`, `viec6-song-song.json` | Results for the commercial software |
| `ket-qua/viec34.json`, `viec34-lan-luot.json` | Results for the open model |
| `ket-qua/viec34.npz`, `viec34-lora.npz`, `viec34-lan-luot.npz` | Score of every person from every model and seed |

Temperature: the scripts were written for a shared machine. They pause when its hottest sensor reaches 68 °C and continue below 64 °C, which does not change any result. Many workstations run hotter than that; there, raise `MUC` and `TRAN` in `code/viec3/anh.py` and set `MUC_NHIET` to a file with the two limits, for example `85 80`.

In the plans, code and result files, people with TB detected by the older version only are called "lost" (`mat`, `bi_mat`), and those detected by the newer version only are called "gained" (`them`, `duoc_them`). The manuscript describes them as missed by the newer version and detected by the newer version only. The number lost per 100 people detected by the older version is the proportion missed (%) in the manuscript. Other names: `ca_hai_bao` is detected by both, `ca_hai_sot` is missed by both, `nguong` is threshold, `do_nhay` is sensitivity, `ktc` is the 95% confidence interval, `chinh` is the primary and `phu` the secondary number of tests. Methods: `chi_doi_seed` new random seed only, `toan_bo` full retraining, `lwf` Learning without Forgetting, `fd` Focal Distillation, `nhanh` separate branch, `cua_ta` selected experts (proposed method), `ngau_nhien` randomly selected experts (control), `lora` LoRA.

## Versions

Part 1: Python 3.14, NumPy 2.3.5 and 2.5.5, Matplotlib 3.11.2. Part 2: Python 3.12, PyTorch 2.16.0, Transformers 5.27.1, pydicom 3.0.2, Pillow 13.0.0, NumPy 2.5.5, on an MSI EdgeXpert computer (NVIDIA GB10).

This is research code. It is not a medical device and must not be used for diagnosis.

## Author and license

Bảo Nguyễn (https://orcid.org/0009-0001-0897-303X). The code was written with the help of Claude (Anthropic).

The code and result files are released under the MIT License (see `LICENSE`). The datasets and RAD-DINO are not part of this repository and keep their own terms. To cite this work, please cite the manuscript named above; its full reference will be added here once it is published.
