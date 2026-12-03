# Dynamic Asset Allocation with Reinforcement Learning
 
This project is a portfolio allocation model that decides, each month, how to split capital between two asset classes: **RUSSEL** (the Russell 3000, a broad US equity index) and **GSCI** (a commodity index covering energy, metals and agriculture). It is a simplified two-asset version of the method in the research paper included in this repository (Broda, De Nard and Walker, 2025), which applies reinforcement learning to asset allocation.
 
The model is a neural network that learns from historical prices, returns, momentum indicators, market volatility and interest-rate data. Instead of forecasting returns and then optimising a portfolio in a second step, it outputs the portfolio weights directly. It is trained with a walk-forward approach: every year it is retrained on all data available up to that point and then trades the following year, so every decision is made out-of-sample, with no look-ahead bias.
 
Performance is measured with a backtest from October 2011 to April 2025, with monthly rebalancing and a 10 basis point transaction cost on every trade. The model is compared against two benchmarks: **MPT** (Modern Portfolio Theory, which picks the portfolio with the best risk-adjusted return based on past data) and an **equal-weight** portfolio (50% in each asset). The trained model included here is a quick demo with very little training, so it shows how the pipeline works but is not expected to match the paper's results and is not investment advice. A full training run takes many hours.
 
## How to run
 
1. Install Python 3 and the required libraries: `pip install numpy matplotlib`
2. Open a terminal in this folder and run:
```
python pipeline.py --preset quick --max-refits 14 --M 1 --epochs 2
```
 
   This takes about 1-2 minutes. The results are written to a new `outputs` folder.
3. To skip training and reuse the included model: `python pipeline.py --skip-train`
 
## What is in this folder
 
### Code and instructions
 
- **`pipeline.py`**: the complete pipeline in a single file. It loads the data, runs a set of self-tests, trains the model, backtests it against the two benchmarks and saves the results. The comments in the code follow the structure of the paper, so it can be read alongside it.
- **`HOW_TO_RUN.txt`**: a short guide with the commands for running the pipeline (quick demo, full run, reusing a trained model and changing settings) and a description of what each run outputs.
### Data
 
- **`data/`**: the input data, covering 8,075 trading days from March 1993 to April 2025. It contains three files:
  - `asset_returns_daily.csv`: the daily return of each asset (RUSSEL and GSCI).
  - `features_daily.csv`: the 37 daily inputs the model uses. These are price, return, momentum (MACD) and variance indicators for each asset, plus market-wide signals such as the VIX, interest rates, credit spreads, oil prices and macroeconomic series.
  - `dataset_meta.json`: a description of the dataset, including its date range, column names and how the features were built.
### Trained model
 
- **`saved_model/`**: the trained model, which can be reloaded with `python pipeline.py --skip-train`. Following the walk-forward approach, the model is retrained every year, so the folder holds 14 files (`refit_0.npz` to `refit_13.npz`), one per year of the backtest. It also holds `config.json`, which records the model settings, training settings and the dates of each retraining. This is a quick demo model (1 model per ensemble, 2 training epochs), so it is not a fully trained model.
### Results
 
- **`weights_ours.csv`**: the portfolio weights chosen by the model at each of the 162 monthly rebalancing dates, from October 2011 to April 2025. Each row has the date and the weight in RUSSEL and in GSCI, and the two weights add up to 100%.
- **`weights_mpt.csv`**: the same table for the MPT benchmark, which picks the portfolio with the highest risk-adjusted return (Sharpe ratio) based on all data available up to each date. Comparing it with the file above shows how differently the two approaches allocate.
- **`fig4_weights_ours.png`**: a stacked bar chart of the model's weights over time. Each bar is one monthly rebalance, with RUSSEL in blue and GSCI in red. This corresponds to Figure 4 in the paper.
- **`fig5_weights_mpt.png`**: the same chart for the MPT benchmark, corresponding to Figure 5 in the paper.
### Handwritten Notes
- **`Dynamic-Asset-Allocation-with-RL-Notes-compressed.pdf`**: Handwritten Notes detailing the understanding of the paper.
### Reference
 
- **`ssrn-5185432.pdf`**: the research paper this project is based on, *Dynamic Asset Allocation with Reinforcement Learning* (Broda, De Nard and Walker, 2025). The paper covers four and six assets, while this project uses two.
### Created when you run the pipeline
 
Running `pipeline.py` creates an `outputs` folder with fresh copies of the weight files and charts, plus `table4_backtest.csv`. This table compares the model with MPT and the equal-weight portfolio on total return, volatility, Sharpe ratio and maximum drawdown, both before and after the 10 bps trading costs.
 
