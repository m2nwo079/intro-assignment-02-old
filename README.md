# IAI Lab Intro Assignment 02

**Learning Time-Series Experiment Design by Forecasting Transformer Oil Temperature**

This repository forecasts transformer oil temperature (OT) on the ETTh1 dataset using two baselines (naive and seasonal naive), linear regression on flattened windows, and a PyTorch GRU with a hand-written training loop. It examines how the input length and forecast horizon affect model choice and analyzes when and why large errors occur.

## Dataset

- [ETDataset](https://github.com/zhouhaoyi/ETDataset) (ETTh1): hourly records from July 2016 to June 2018, with 6 load features and oil temperature (17,420 rows)
- The data is not included in this repository. Download `ETT-small/ETTh1.csv` from the link above and place it at `data/ETTh1.csv`.
- There are no missing values or duplicate timestamps. Some load values stay frozen for several days in late July 2017; they are kept as is.

## Experiment setup

- **Task:** use the past L hours of all 7 variables to forecast OT for the next H hours (L = 24, 168 and H = 1, 24, 96).
- **Split:** chronological train / validation / test = 12 / 4 / 4 months, with one month defined as 30 days. The remaining 3,020 rows are not used.

| Split | Period | Rows |
|---|---|---|
| Train | 2016-07-01 to 2017-06-25 | 8,640 |
| Validation | 2017-06-26 to 2017-10-23 | 2,880 |
| Test | 2017-10-24 to 2018-02-20 | 2,880 |

- **Normalization:** the mean and standard deviation are computed on the training period only.
- **Windows:** built inside each split, so no window crosses a split boundary. Both input lengths are evaluated on the same forecast start times.
- **Model selection:** all comparisons are made on the validation period. The test period is evaluated once, after every setting is fixed.
- **Repeats:** the GRU is trained with three seeds (0, 1, 2) and reported as mean ± standard deviation.
- **Metrics:** MAE and RMSE in °C.

## Setup

Tested with Python 3.12 on macOS.

```
git clone https://github.com/m2nwo079/intro-assignment-02.git
cd intro-assignment-02
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## How to run

Place the dataset at `data/ETTh1.csv`, open the notebooks in VS Code or Jupyter, select the `.venv` kernel, and run them in order (`01` → `06`). Run each notebook from top to bottom, since the GRU results depend on the random seed and execution order.

| Notebook | Content |
|---|---|
| `01_data_understanding.ipynb` | Trend, daily and weekly cycles, correlations, ACF |
| `02_baselines.ipynb` | Naive and seasonal naive forecasts |
| `03_models.ipynb` | Linear regression and GRU |
| `04_window_length.ipynb` | All combinations of L and H |
| `05_error_analysis.ipynb` | Error by forecast step and by date |
| `06_test.ipynb` | Final test evaluation |

Shared code is in `src/`:

- `dataset.py`: sliding window construction
- `gru.py`: GRU model
- `train.py`: training loop with early stopping