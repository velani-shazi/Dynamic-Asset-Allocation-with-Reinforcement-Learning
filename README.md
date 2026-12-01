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

| File or folder | What it is |
|---|---|
| `pipeline.py` | The full pipeline: trains the model, runs the backtest and saves the results. |
| `data/` | The input data: daily asset prices, returns and the market indicators used as features. |
| `saved_model/` | The trained model, which can be reloaded without retraining. |
| `weights_ours.csv` | The portfolio weights the model chose at each monthly rebalance. |
| `weights_mpt.csv` | The portfolio weights the MPT benchmark chose at each rebalance. |
| `fig4_weights_ours.png` | Chart of the model's weights over time. |
| `fig5_weights_mpt.png` | Chart of the MPT weights over time. |
| `ssrn-5185432.pdf` | The research paper this project is based on. |
| `HOW_TO_RUN.txt` | A short version of the run instructions. |
