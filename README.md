
# Evaluating Reliability and Equity in Machine Learning for Uncontrolled Hypertension Identification

## Research question

Among adults who report a prior hypertension diagnosis, how well can machine learning identify current uncontrolled blood pressure using health and demographic information available without a blood pressure reading? How does detection vary across patient groups and in a later NHANES cycle?

## Data

This project uses two public releases of the CDC’s National Health and Nutrition Examination Survey (NHANES).
- 2017–March 2020. Used for training and model selection. The study included 2,980 eligible adults. CDC data release
- August 2021–August 2023. Used for later-cycle evaluation. The study included 2,241 eligible adults. CDC data release
The study includes adults aged 18 or older who report a prior hypertension diagnosis and have usable systolic and diastolic measurements. Blood pressure is classified as uncontrolled if mean systolic blood pressure is at least 130 mm Hg or mean diastolic blood pressure is at least 80 mm Hg. The readings are used only to define the outcome.

## Setup and run

Use Python 3.11 or 3.12. In VS Code, open the folder containing workload.py, run.py, and requirements.txt. Open a PowerShell terminal and run these two commands.

python -m pip install -r requirements.txt
python -u workload.py

The script downloads missing CDC XPT files to the data folder and saves the results in workload_results. If your data folder is one level above the script folder, use this command to reuse it.

python -u workload.py --data-dir ..\data --output-dir workload_results

## Methods

The run.py script loads the CDC files, joins records by participant ID (SEQN), and builds the study cohorts. The preprocessing pipeline learns how to fill missing values and encode categorical variables from the training portion of each fold. The workload script also checks for participant overlap between the two cycles.

The workload.py script compares XGBoost and histogram gradient boosting with a logistic regression baseline. It evaluates each boosted model with and without race and ethnicity as inputs, and with and without waist circumference. Race and ethnicity are used for subgroup evaluation in every model.

Model settings are selected using five stratified folds from the earlier NHANES cycle. At each workload of 20%, 30%, and 50%, the selection score gives equal weight to overall sensitivity and the lowest sensitivity across race and ethnicity groups. The scores are averaged across the three workloads. The selected models are then refitted on the full earlier cohort.

For the later cycle, each model ranks participants by score and selects the same number of people for hypothetical blood pressure checks. The evaluation counts how many uncontrolled cases were detected, how many were missed, and how many selected participants had controlled blood pressure. Subgroup sensitivity is reported for groups with at least 20 uncontrolled cases.

## Preliminary results

At the 30% workload, each model selected 672 of the 2,241 participants in the later cycle. In my local run, histogram gradient boosting with waist circumference and race and ethnicity as inputs identified 454 of the 1,306 uncontrolled cases. Logistic regression identified 424 with the same number of checks. Histogram gradient boosting found 30 additional cases and still missed 852. XGBoost with waist circumference and without race and ethnicity as inputs identified 441 cases.

These exploratory results describe the unweighted study sample under hypothetical screening capacity limits.

## Outputs
- earlier_cross_validation.csv — Model settings tested and selected on the earlier cycle.
- later_workload.csv — Checks, detected cases, missed cases, and false alerts at each workload.
- later_subgroups.csv — Detection results by subgroup in the later cycle.
- waist_missingness.csv — Missing waist circumference measurements by cycle.
- workload_curves.csv — Values used to create the workload figure.
- workload.png — Overall detection and the lowest sensitivity across race and ethnicity groups at different workloads.

## Code demo

The demo shows workload.py running in VS Code. It covers CDC data loading, preprocessing, model training, and evaluation on the later NHANES cycle. It also shows the generated workload.png figure and explains the results at the 30% workload.
