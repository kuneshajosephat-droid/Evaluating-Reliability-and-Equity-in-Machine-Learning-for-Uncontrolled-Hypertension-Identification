# Evaluating Reliability and Equity in Machine Learning for Uncontrolled Hypertension Identification
This project compares six statistical and machine-learning models for identifying uncontrolled hypertension among adults with a previous diagnosis, using NHANES health and demographic data without blood-pressure readings as predictors.

Models were developed using 2,980 participants from NHANES 2017-March 2020 and evaluated on a separate August 2021-August 2023 cohort of 2,241 participants.

# Models
Logistic Regression
Random Forest
XGBoost
LightGBM
TabNet
TabPFN
Predictors
The primary predictors are age, BMI, income-to-poverty ratio, sex, race/ethnicity, diabetes, smoking, insurance status, antihypertensive medication use, and usual source of care.

Two secondary analyses examine:

Adding waist circumference.
Removing race/ethnicity.
Study design
The study included adults aged 18 years or older who completed the NHANES examination and reported a previous hypertension diagnosis (BPQ020 = 1).

Uncontrolled hypertension was defined as mean systolic blood pressure ≥130 mmHg or mean diastolic blood pressure ≥80 mmHg, calculated from up to three valid readings. Participants without valid systolic or diastolic measurements were excluded.

The development cohort was split by participant identifier (SEQN) into 2,235 training and 745 validation participants, with no overlap.

Preprocessing was fitted on training data only. Hyperparameters were selected using validation AUROC, and operating thresholds were selected using Youden's J statistic.

The primary models used thresholds selected during initial development. Modified predictor sets received separate validation-selected thresholds. All thresholds were fixed before evaluation on the later NHANES cohort.

# Evaluation
Performance was assessed using:

AUROC
AUPRC
Brier score
Sensitivity
Specificity
Calibration intercept and slope
Calibration curves

Development robustness was evaluated across five fixed random seeds. Test uncertainty was estimated using 2,000 participant-level bootstrap resamples.

Models were compared with Logistic Regression using paired bootstrap tests and Holm-adjusted p-values.

Additional analyses included subgroup performance across age, sex, race/ethnicity, insurance, and medication-use groups, false-negative errors, and secondary predictor analyses.

Subgroup performance was reported with bootstrap 95% confidence intervals. Formal between-group significance tests were not performed.

# Main findings
TabPFN achieved the highest observed test AUROC (0.595) and AUPRC (0.663), and the lowest Brier score (0.237).

Its improvements over Logistic Regression were statistically supported after Holm adjustment. However, overall discrimination remained modest.

Sensitivity, specificity, and false-negative rates varied across models. Subgroup results also showed differences in detection across patient groups, particularly at fixed operating thresholds.

These findings do not establish the causes of subgroup differences or demonstrate algorithmic fairness.

# Reproducibility
Primary random seed: 6670

Five robustness seeds: 6670, 242851, 427072, 334875, 712894

The Python dependencies and package versions used for the analysis are listed in requirements.txt.

The analysis uses fixed participant splits, training-only preprocessing, validation-based model selection, and a separate later-cycle test cohort.

# Run order
Run the following scripts from the publication directory:

dataset.py
clean_data.py
train_models.py
development_robustness.py
evaluate_test.py
statistical_model_comparison.py
subgroup_analysis.py
error_analysis.py
ablation_analysis.py
cohort_table.py
calibration_curves.py
performance_figure.py
publication_tables.py
Additional checks:

verify_data.py inspects selected variables in the original NHANES XPT files.
check_distributions.py summarises the distributions of continuous cohort characteristics.
Outputs
Generated outputs are stored in the results directory.

# Main manuscript tables:

table1_cohort_characteristics.csv
table2_test_performance.csv
table3_model_comparison.csv
Figures:

test_performance.png
test_performance.pdf
calibration_curves.png
calibration_curves.pdf
Supplementary tables:

tableS1_development_robustness.csv
tableS2_predictor_analysis.csv
tableS3_subgroup_performance.csv
tableS4_error_analysis.csv
Additional outputs include model predictions, calibration points, cohort summaries, statistical comparisons, and predictor-analysis results.

# Data source
This study uses public-use data from the National Health and Nutrition Examination Survey (NHANES), provided by the CDC National Center for Health Statistics.

The development cohort uses NHANES 2017-March 2020 prepandemic files, and the later-cycle test cohort uses August 2021-August 2023 data.

Original datasets and documentation are available from the CDC/NCHS NHANES website.

NHANES examination weights and survey-design variables were retained during cohort construction but were not used in model development or evaluation. The reported performance estimates describe the analytical cohorts and should not be interpreted as nationally representative.

# Intended use
This study evaluates predictive reliability, later-cycle performance, and differences in detection across patient groups.

The models are research models and have not been validated for clinical deployment. They should not replace blood-pressure measurement or clinical judgement.
