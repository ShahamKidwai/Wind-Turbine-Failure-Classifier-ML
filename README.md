# Wind Turbine Drivetrain Fault Detection

Can a maintenance team use turbine sensor readings to decide which machines to inspect first? This project compares five machine learning models that classify the drivetrain as **normal** or **faulty** at the time of each reading.

The tuned XGBoost model detected **59.24% of fault readings** in the test period, about twice the share detected by the tuned neural network. The trade-off was more false alarms.

[View the analysis notebook](AIML_Project_1_Full_Code_Notebook.ipynb) · [Explore the dataset](data/wind_turbine_detection.csv)

## Test results

| Model | Fault recall | Fault precision | F1 score | Accuracy |
| --- | ---: | ---: | ---: | ---: |
| Tuned XGBoost | **59.24%** | 54.54% | **0.5679** | 93.43% |
| Tuned neural network | 29.44% | **67.52%** | 0.4101 | **93.83%** |

Faults were rare, so accuracy alone gave an incomplete picture. Both models exceeded 93% accuracy, yet the neural network missed more than seven in ten fault readings. The notebook recommends XGBoost because the case study places a higher cost on missing faults than on unnecessary inspections.

These metrics count individual readings. Several readings may describe the same fault, so the results do not establish how many separate breakdowns the model would catch or how much warning it would provide.

## Data and approach

The [CSV file](data/wind_turbine_detection.csv) contains 131,760 records and 35 columns from 15 turbines. The supervisory control and data acquisition (SCADA) system recorded measurements every 10 minutes. The target column is `failure`, where `1` indicates a fault and `0` indicates normal operation.

1. **Explore sensor patterns.** Compare vibration, temperatures, oil particle counts, power output and maintenance history across operating conditions.
2. **Split by time.** Sort readings by timestamp and turbine ID. Use the earliest 70% for training, the next 15% for validation and the latest 15% for testing.
3. **Prepare the features.** Handle missing readings, exclude the timestamp and turbine ID from model inputs, and standardize features for the neural network.
4. **Compare models.** Evaluate a decision tree, random forest, gradient boosting, XGBoost and a neural network. Tune promising models and examine which features influence their predictions.

Drivetrain and tower vibration ranked among the most important features for XGBoost. Fault readings also tended to show lower power output and higher oil particle counts, although particle counts overlapped across both classes.

## Run the notebook

From the repository root, run these commands in Windows PowerShell with Python installed. Skip the first command if you already have a virtual environment named `.venv`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install jupyterlab pandas numpy matplotlib seaborn scikit-learn xgboost tensorflow keras
.\.venv\Scripts\python.exe -m jupyterlab
```

Open `AIML_Project_1_Full_Code_Notebook.ipynb` in JupyterLab. Skip the notebook's `!pip install` cell because the command above installs the dependencies. Run the remaining cells in order. Keep the CSV in `data/` so the notebook can find it.

## Before deployment

The neural network led on validation data. The recommendation changed to XGBoost after comparing both models on the test period. That comparison influenced model selection, so a fresh period of data is needed for an independent performance estimate.

For a maintenance pilot, group consecutive alerts by turbine and measure how many distinct faults are detected, how early they are flagged and how many inspections the alerts would trigger.
