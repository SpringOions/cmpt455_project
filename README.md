# CMPT 455 Final Project: Predicting Collision Casualty Levels at Canadian Intersections

Team: Angelica Charvensym (Person 1), Belinda Zhu (Person 2)

## Topic and motivation

Traffic collisions happen frequently in every major city, contributing to 1.35 million deaths annually worldwide (Babaoglu & Babaoglu, 2021). Data mining can help identify potentially dangerous intersection designs and highlight important safety priorities at intersections. Previous studies by Babaoglu & Babaoglu (2021), and Emu et al. (2022), mainly focus on fatalities, but only a small percentage of crashes result in fatalities. Instead, this study aims to investigate the relationship of intersection characteristics, traffic controls and environmental conditions with the number of casualties during traffic accidents.

**Target:** `Casualty_Class`, the number of injured plus killed people per collision, grouped into 1, 2 and 3+ casualties.
**Study population:** intersection collisions (NCDB road configuration codes 02, 03, 09), 2017 to 2019.

## Dataset

National Collision Database (NCDB), Transport Canada:
https://open.canada.ca/data/en/dataset/1eb9eba7-71d1-4b30-9fb1-30cbdab7e63a

Data dictionary (code meanings):
https://open.canada.ca/data/dataset/1eb9eba7-71d1-4b30-9fb1-30cbdab7e63a/resource/21eb7966-38da-4814-a80e-521bce6c4c27/download/data_dictionary.pdf

**The dataset is not included in this repository or in the submission ZIP.** Notebook 01 downloads the yearly NCDB files directly from the link above, so an internet connection is needed when it runs. No manual download is required.

## Repository structure

```
notebooks/
  01_data_pipeline.ipynb               Aggregation, EDA and preprocessing (shared data for 02 and 03)
  02_person1_kmeans_iforest_dt.ipynb   Person 1: K-Means, Isolation Forest, RFE, Decision Tree, tuning
  03_person2_kmodes_lof_lr_rf.ipynb    Person 2: K-Modes, LOF, Logistic Regression, Random Forest, tuning
  person1_results.json                 Results exported by notebook 02 (includes the RFE column list used by 03)
  pipeline_data/preprocessing_config.json  Shared preprocessing settings exported by notebook 01
archive/                               Earlier versions from Parts 2 and 3 (2019-only). Not used for the final results.
README.md
```

All notebooks are saved with their outputs, so results can be read without running anything.

## How to run (Google Colab)

Run the notebooks **in order**. Each notebook runs in its own Colab session, so notebooks 02 and 03 load the files produced by notebook 01.

### 1. `01_data_pipeline.ipynb`
1. Open the notebook in Colab (File > Upload notebook).
2. Runtime > Run all. Missing packages are installed automatically.
3. The notebook downloads NCDB 2017 to 2019, aggregates person-level records to one row per collision, runs the EDA, and preprocesses the data (cleaning, stratified 80/20 split, one-hot encoding, scaling).
4. At the end, `ncdb_full_pipeline_outputs.zip` downloads automatically. **Keep this file**: notebooks 02 and 03 need it.

Expected run time: several minutes, mostly for downloading the NCDB files.

### 2. `02_person1_kmeans_iforest_dt.ipynb`
1. Open the notebook in Colab and click Runtime > Run all.
2. When asked, upload `ncdb_full_pipeline_outputs.zip`.
3. At the end, `person1_results.json` downloads automatically. Notebook 03 uses it for the RFE comparison.

Expected run time: about 5 minutes on a standard CPU runtime.

### 3. `03_person2_kmodes_lof_lr_rf.ipynb`
1. Open the notebook in Colab.
2. **Select a GPU runtime:** Runtime > Change runtime type > Hardware accelerator > GPU, then reconnect.
3. In the Files sidebar, upload `ncdb_full_pipeline_outputs.zip` and `person1_results.json` to `/content`.
4. Runtime > Run all. Missing packages (kmodes, xgboost) are installed automatically.
5. A results ZIP is linked at the end of the notebook.

**Random Forest backend:** on a GPU runtime, the Random Forest is XGBoost in random-forest mode (one boosting round of parallel trees, CUDA) with balanced sample weights. This is the version used for the results in the report. On a CPU-only runtime the notebook falls back to scikit-learn's `RandomForestClassifier`, which still runs but gives different numbers from the report. The first code cell prints which backend is used.

## Reproducibility

- All three notebooks use the **same train/test split** created in notebook 01 (112,004 training and 28,002 test collisions, `random_state = 42`). Notebooks 02 and 03 never re-split the data.
- Everything learned from data (encoding, scaling, rare-category merging, feature selection, tuning) is fitted on the training set only. The test set is used only for final evaluation.
- Columns derived from the target (`Total_Injuries`, `Total_Fatalities`, `Total_Casualties`, `Fatal_Collision`, `C_SEV`) are excluded from the model inputs; notebook 01 checks this automatically.
- Run times can vary slightly between runs and machines.

## Requirements

Python 3 with numpy, pandas, scipy, scikit-learn, matplotlib, seaborn and openpyxl (notebooks 01 and 02), plus kmodes and xgboost (notebook 03). The notebooks install any missing package themselves; on Google Colab no manual setup is needed.

## References

- Babaoglu, L., & Babaoglu, C. (2021). Prediction of fatalities in vehicle collisions in Canada. *Promet – Traffic & Transportation, 33*(5), 661–669. https://doi.org/10.7307/ptt.v33i5.3782
- Emu, M., Kamal, F. B., Choudhury, S., & Rahman, Q. A. (2022). Fatality prediction for motor vehicle collisions: Mining big data using deep learning and ensemble methods. *IEEE Open Journal of Intelligent Transportation Systems, 3*, 199–209. https://doi.org/10.1109/OJITS.2022.3160404
- Transport Canada. National Collision Database [Data set]. Government of Canada. https://open.canada.ca/data/en/dataset/1eb9eba7-71d1-4b30-9fb1-30cbdab7e63a
