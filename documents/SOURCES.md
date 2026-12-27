# Sources of the sample files

| File | Source | Licence |
| --- | --- | --- |
| `heart.csv` | A widely shared copy of the Cleveland data from the [UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease) (Janosi, Steinbrunn, Pfisterer, Detrano) | CC BY 4.0 |
| `who-hypertension-guideline-2021.pdf` | [Guideline for the pharmacological treatment of hypertension in adults](https://www.who.int/publications/i/item/9789240033986). Geneva: World Health Organization; 2021 | [CC BY-NC-SA 3.0 IGO](https://creativecommons.org/licenses/by-nc-sa/3.0/igo) |
| `nhlbi-cholesterol-guide-2024.pdf` | [Your Guide to Lowering Your Cholesterol With TLC](https://www.nhlbi.nih.gov/resources/your-guide-lowering-your-cholesterol-tlc-therapeutic-lifestyle-changes). National Heart, Lung, and Blood Institute; NIH Publication No. 24-HL-5235 | US government publication |

The PDFs are unmodified. Neither organisation endorses this project.

## `heart.columns.json`

The CSV has no documentation of its own, and its codes differ from the ones UCI documents. `scripts/verify_heart_columns.py` matches every row to the original UCI file and checks the meanings in `heart.columns.json`.

The important result: **`target` is reversed**. All 302 distinct patients match, and every `target = 1` row is a patient *without* heart disease.
