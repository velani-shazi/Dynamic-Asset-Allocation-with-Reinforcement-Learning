#!/usr/bin/env python3
"""
pipeline.py - Two-asset (RUSSEL, GSCI) version of "Dynamic Asset Allocation with
Reinforcement Learning" (Broda, De Nard, Walker, 2025). Uses numpy + matplotlib only, so the
LSTM, batch norm, RAdam optimizer and all gradients are written out by hand (no PyTorch).

What it does: load data -> run self-tests -> train an LSTM ensemble that outputs
portfolio weights (saved to disk) -> backtest it against MPT and equal weighting
-> write the results table, the weight files and the weight charts.

Usage:
    python pipeline.py --preset quick      # fast demo run
    python pipeline.py --preset full       # paper-size run (many CPU-hours)
    python pipeline.py --skip-train        # reuse the saved model, redo the backtest only

----------------------------------------------------------------------------------------
How this code maps onto the paper
----------------------------------------------------------------------------------------
Sec. 2 (problem)   Each month the model picks long-only weights w that maximize
                   w'mu - lambda * w'Sigma w  (eq. 1), where mu and Sigma are the mean and
                   covariance of the DAILY returns over the next 21-day trading interval and
                   lambda = 0.1 is the variance penalty. Because the investor is a price taker,
                   each month is an independent one-period problem, so the training loss is
                   just the average of this score over many sampled months (no RL machinery
                   such as value functions or rollouts is needed). See objective().
Sec. 3 (model)     Only the ENCODER of a sequence-to-sequence model is used (no decoder):
                   input window of SEQUENCE_LENGTH = 128 days -> BatchNorm layer -> stacked
                   LSTM -> last hidden state -> fully connected layer -> softmax -> weights.
                   Assets share one set of LSTM weights; the macro/market features get a
                   separate LSTM. See model_forward(). The softmax has a temperature beta that
                   can cap how concentrated the portfolio is at prediction time.
Sec. 4 (training)  Expanding-window walk-forward: train, trade the next 12 months, then
                   extend the window by 12 months and repeat. The last two years of each
                   training window are used for early stopping, then the model is retrained
                   from scratch for the best epoch count. Overfitting is further fought with
                   weight sharing, seed averaging (an ensemble of M models whose output
                   weights are averaged) and bias targeting (the output layer starts out
                   producing the Markowitz tangency portfolio). RAdam is the optimizer.
Sec. 5 (data)      Features per asset: price, 1/5/21-day return, three MACD signals and a
                   21-day variance (8 per asset). Global features (21): VIX level and its
                   1/5/21-day changes; 1/5/21-day changes of the T-bill rate, term spread,
                   Aaa-Treasury spread and WTI oil; and five slow macro series (NFCI, CPI,
                   unemployment, M2, Fed funds). With two assets that is 2*8 + 21 = 37 inputs
                   per day (the paper reports 76 features for its larger asset universe).
Sec. 6 (results)   Benchmarks are the long-only MPT tangency portfolio (re-estimated every
                   month on all data so far) and the equally weighted portfolio. Results are
                   shown gross and net of 10 bps trading costs.

Differences from the paper: only two assets (RUSSEL, GSCI) are modelled here, so the weight
sharing groups are trivial (both assets share one LSTM), and the model is written in numpy.

Glossary of names used in the code (paper hyperparameter names in brackets):
    N        number of assets                       T    input window length [SEQUENCE_LENGTH = 128]
    De, He   per-asset input size / hidden size     S    trading interval in days [TRADING_INTERVAL = 21]
             [ASSET_HIDDEN_SIZE = 4]                lam  variance penalty [VARIANCE_PENALTY = 0.1]
    Dg, Hg   global-feature input / hidden size     M    ensemble size [NSEEDS = 10 in the full preset]
             [MACRO_HIDDEN_SIZE = 32]               B    batch size [BATCH_SIZE = 16]
    L        LSTM layers [NUM_LAYERS = 4]           beta softmax temperature
    D        total features per day (N*De + Dg)     R    daily asset returns, shape (days, N)
    F        feature matrix, shape (days, D)        w    portfolio weights (non-negative, sum to 1)

How the walk-forward works (rows are trading days):
- Refit k trains on every row before train_end = i0 + 252*k, where i0 is the first test row.
  It then trades 12 monthly rebalances (21 trading days each) before the window grows by 252 days.
- The last 504 rows (about 2 years) of each training window are held out for early stopping.
- Between rebalances the weights drift with returns. A trade costs 10 bps of turnover,
  charged on the first holding day. Sharpe uses 252 days/year and a zero risk-free rate.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import argparse
import csv
import json
import math
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- settings -------------------------------------------------------------------------
# Chart settings (Figures 4 and 5)
TWO_PANEL_FIG45 = False          # True: draw both weight charts as one two-panel figure instead of two files
ASSET_COLORS = {"RUSSEL": "#3F3B8F", "GSCI": "#9B1B30"}
PAPER_STYLE_TICKS = True         # label the same bar positions as the paper's figures (False: one label per year)
PAPER_TICK_BARS = {"ours": [0, 27, 51, 75, 99, 123, 147], "mpt": [0, 39, 63, 87, 111, 135, 159]}  # bar numbers to label
BAR_EDGE_COLOR = "black"         # outline colour of the stacked bars
BAR_EDGE_LW = 0.4                # outline thickness

# Backtest settings
TRADING_DAYS = 252               # trading days per year, used to annualize mean return and volatility
COST_BPS = 10.0                  # trading cost in basis points of traded value (10 bps = 0.10%), as in Sec. 6
PAPER_TEST_START = "2011-10-20"  # first test day in the paper (the test set starts in October 2011)


# ======================================================================================
# Basic math helpers
# ======================================================================================

def sg(a):
    """Logistic sigmoid."""
    return 1.0 / (1.0 + np.exp(-a))


def tanh(a):
    """Hyperbolic tangent (np.tanh is overflow-safe)."""
    return np.tanh(a)


# ======================================================================================
# LSTM cell and stack
# ======================================================================================

def lstm_cell(x, h, c, W, R, b_in, b_rec):
    """One LSTM time step for a batch of sequences: the building block of the paper's recurrent encoder.

    Shapes: x (B,din) is today's input, h (B,H) the previous hidden state, c (B,H) the previous cell
    state, W (4H,din) the input weights, R (4H,H) the recurrent weights, b_in/b_rec (4H,) the biases.
    The four gates are computed in one matrix product and then split:
      input gate and candidate decide what new information is written to memory,
      forget gate decides how much old memory is kept,
      output gate decides how much of the memory is shown as the hidden state h.
    The cell state c is the long-term memory; gating it is what lets an LSTM avoid the vanishing
    gradient problem mentioned in Sec. 3 of the paper.
    Returns h_new, c_new and a cache of intermediate values needed by the backward pass."""
    H = h.shape[1]
    a = x @ W.T + h @ R.T + (b_in + b_rec)
    ig = sg(a[:, 0:H])                  # input gate
    fg = sg(a[:, H:2 * H])              # forget gate
    cd = tanh(a[:, 2 * H:3 * H])        # candidate cell value
    og = sg(a[:, 3 * H:4 * H])          # output gate
    c_new = fg * c + ig * cd
    tc = tanh(c_new)
    h_new = og * tc
    return h_new, c_new, (x, h, c, ig, fg, cd, og, tc)


def lstm_cell_reference(x, h, c, W, R, b_in, b_rec, din, H):
    """Slow loop version of lstm_cell for ONE sample. Used only by the self-tests."""
    a = [0.0] * (4 * H)
    for r in range(4 * H):
        a[r] = b_in[r] + b_rec[r]
        for j in range(din):
            a[r] = a[r] + W[r, j] * x[j]
        for j in range(H):
            a[r] = a[r] + R[r, j] * h[j]
    h2 = np.zeros(H)
    c2 = np.zeros(H)
    for r in range(H):
        ig = 1.0 / (1.0 + math.exp(-a[r]))
        fg = 1.0 / (1.0 + math.exp(-a[H + r]))
        cd = math.tanh(a[2 * H + r])
        og = 1.0 / (1.0 + math.exp(-a[3 * H + r]))
        c2[r] = fg * c[r] + ig * cd
        h2[r] = og * math.tanh(c2[r])
    return h2, c2


def lstm_cell_backward(dh, dc, cache, W, R):
    """Backward pass (gradients) through one LSTM step.
    dh is the gradient arriving at h_t (from the layer above and from the next day), dc the gradient
    arriving at c_t from the next day. Returns dx (gradient for the input), dh_prev and dc_prev (to be
    passed to the previous day) and dA, the gradient at the four gate pre-activations.
    Weight gradients are NOT built here: lstm_encode_backward stacks dA over all days and forms
    them with one large matrix product per layer, which is much faster than adding them up day by day."""
    x, h, c, ig, fg, cd, og, tc = cache
    do = dh * tc
    dct = dc + dh * og * (1.0 - tc * tc)
    dig = dct * cd
    dcd = dct * ig
    dfg = dct * c
    dc_prev = dct * fg
    dA = np.concatenate([dig * ig * (1.0 - ig),
                         dfg * fg * (1.0 - fg),
                         dcd * (1.0 - cd * cd),
                         do * og * (1.0 - og)], axis=1)
    dx = dA @ W
    dh_prev = dA @ R
    return dx, dh_prev, dc_prev, dA


def lstm_encode(Y, Phi, p, mode, rng=None, keep_cache=True):
    """Run a stack of L LSTM layers over a window of T days and return the top layer's LAST hidden state.

    Y (Bn,T,d0) holds Bn input windows. Day by day, the data goes up through the layers (layer 1 takes the
    features, layer l takes the hidden state of layer l-1), while each layer also passes its own state to
    the next day. After the last day, the top layer's hidden state (Bn,H) is the "latent representation"
    that summarizes the whole window: this is the encoder output of the paper's Seq2Seq setup, and it is
    fed to the readout layer instead of a decoder.
    Dropout (probability p) is applied between layers in TRAIN mode only; the paper's setting is p = 0.
    Phi is a list of L dicts holding each layer's weights. keep_cache=False skips saving values for backprop."""
    L = len(Phi)
    Bn, T, _ = Y.shape
    H = Phi[0]["R"].shape[1]
    h = [np.zeros((Bn, H)) for _ in range(L)]
    c = [np.zeros((Bn, H)) for _ in range(L)]
    caches, masks = [], []
    for t in range(T):
        v = Y[:, t, :]
        cc, mm = [], []
        for l in range(L):
            P = Phi[l]
            h[l], c[l], cache = lstm_cell(v, h[l], c[l], P["W"], P["R"], P["b_in"], P["b_rec"])
            cc.append(cache)
            if l < L - 1:
                if mode == "TRAIN" and p > 0.0:
                    xi = (rng.random((Bn, H)) >= p) / (1.0 - p)
                    v = xi * h[l]
                    mm.append(xi)
                else:
                    v = h[l]
                    mm.append(None)
        if keep_cache:
            caches.append(cc)
            masks.append(mm)
    return h[L - 1], (caches, masks, Y.shape)


def lstm_encode_backward(dh_top, enc_cache, Phi):
    """Backpropagation through time for lstm_encode: walks backwards over the days and layers.
    dh_top (Bn,H) is the gradient on the final top-layer hidden state (the only output used downstream).
    Returns the weight gradients of every layer (same layout as Phi) and dY (Bn,T,d0), the gradient
    with respect to the stack input, which is needed to train the batch-norm scale and shift."""
    caches, masks, yshape = enc_cache
    Bn, T, d0 = yshape
    L = len(Phi)
    H = Phi[0]["R"].shape[1]
    dh_rec = [np.zeros((Bn, H)) for _ in range(L)]
    dc_rec = [np.zeros((Bn, H)) for _ in range(L)]
    dA_l = [[] for _ in range(L)]
    X_l = [[] for _ in range(L)]
    Hp_l = [[] for _ in range(L)]
    dY = np.zeros((Bn, T, d0))
    for t in range(T - 1, -1, -1):
        dv = None
        for l in range(L - 1, -1, -1):
            dh = dh_rec[l]
            if dv is not None:
                dh = dh + dv
            if l == L - 1 and t == T - 1:
                dh = dh + dh_top        # only the final top-layer state feeds the readout
            cache = caches[t][l]
            dx, dh_prev, dc_prev, dA = lstm_cell_backward(dh, dc_rec[l], cache, Phi[l]["W"], Phi[l]["R"])
            dh_rec[l], dc_rec[l] = dh_prev, dc_prev
            dA_l[l].append(dA)
            X_l[l].append(cache[0])
            Hp_l[l].append(cache[1])
            if l > 0:
                xi = masks[t][l - 1]
                dv = dx if xi is None else dx * xi
            else:
                dY[:, t, :] = dx
    gPhi = []
    for l in range(L):
        dA = np.concatenate(dA_l[l], axis=0)
        X = np.concatenate(X_l[l], axis=0)
        Hp = np.concatenate(Hp_l[l], axis=0)
        db = dA.sum(axis=0)
        gPhi.append({"W": dA.T @ X, "R": dA.T @ Hp, "b_in": db, "b_rec": db.copy()})
    return gPhi, dY


# ======================================================================================
# Input normalization (batch norm at the input layer, Sec. 3)
# The paper normalizes the raw features with a BatchNorm layer placed at the very start of the
# network, instead of fixed means and standard deviations. While training, each batch is
# normalized with its own mean/variance and a running average of them is kept; at prediction
# time only the running averages are used. The learnable scale (gamma) and shift (eta) let the
# network undo the normalization where that helps.
# ======================================================================================

def bn_batch_stats(Ubatch, mu_run, var_run, alpha):
    """Mean and variance of each feature over a training batch (B,T,D), pooled over all B*T entries.
    Also updates the running mean/variance (mu_run, var_run) IN PLACE as an exponential moving
    average with smoothing factor alpha; these running values are what the model uses at prediction time."""
    D = Ubatch.shape[2]
    flat = Ubatch.reshape(-1, D)
    mu = flat.mean(axis=0)
    var = ((flat - mu) ** 2).mean(axis=0)
    mu_run[:] = (1.0 - alpha) * mu_run + alpha * mu
    var_run[:] = (1.0 - alpha) * var_run + alpha * var
    return mu, var


def bn_apply(U, mu, var, gamma, eta, eps):
    """Standardize U with (mu, var) (eps avoids division by zero), then apply the learnable scale gamma
    and shift eta. Returns the result and the standardized input (kept for the backward pass)."""
    xhat = (U - mu) / np.sqrt(var + eps)
    return gamma * xhat + eta, xhat


def bn_apply_reference(U, mu, var, gamma, eta, eps):
    """Slow loop version of bn_apply for ONE window (T,D). Used only by the self-tests."""
    T, D = U.shape
    Ubar = np.zeros((T, D))
    for t in range(T):
        for q in range(D):
            Ubar[t, q] = gamma[q] * (U[t, q] - mu[q]) / math.sqrt(var[q] + eps) + eta[q]
    return Ubar


def bn_backward(dUbar, xhat):
    """Gradients for the batch-norm scale (gamma) and shift (eta). Because this layer is the first one in
    the network, its mean/variance depend on the data only, never on model weights, so no gradient
    has to flow back through them."""
    return (dUbar * xhat).sum(axis=(0, 1)), dUbar.sum(axis=(0, 1))


# ======================================================================================
# Model parameters
# ======================================================================================

def make_cfg(meta, args=None):
    """Model and training settings. The data-dependent sizes (number of assets, feature counts, hidden sizes,
    layers, group assignment) come from dataset_meta.json; the rest are the paper's Table 1 values:
    T = SEQUENCE_LENGTH 128, S = TRADING_INTERVAL 21, lam = VARIANCE_PENALTY 0.1, B = BATCH_SIZE 16,
    p = dropout 0.0, M = NSEEDS 10 (overridden by the preset). kappa[i] is the weight-sharing group of
    asset i; assets in the same group share one LSTM. beta_tr is the softmax temperature used during
    training (1.0); eps/alpha are the batch-norm constants; eps_log floors zero weights before the log
    in the bias-targeting initialization."""
    d = meta["dims"]
    cfg = dict(N=d["N"], K=d["K"], De=d["De"], Dg=d["Dg"], D=d["D"], He=d["He"], Hg=d["Hg"], Z=d["Z"],
               L=d["L"], kappa=list(d["kappa"]), T=128, S=21, p=0.0, lam=0.1, M=10, B=16,
               eps=1e-5, alpha=0.1, eps_log=1e-8, beta_tr=1.0, params_expected=d["trainable_params_per_member"])
    return cfg


def init_theta(cfg, rng):
    """Create a fresh parameter set for ONE ensemble member.
    LSTM weights/biases are drawn uniformly from (-1/sqrt(H), 1/sqrt(H)), batch norm starts as the identity
    (gamma = 1, eta = 0) and the readout layer starts at zero (init_readout then sets its bias).
    Phi[0] is the LSTM stack for the global (macro/market) features, with its own weights; Phi[1..K] are
    the stacks for the asset groups, shared by all assets in that group (Sec. 3: weight sharing reduces
    parameters and maps every asset to a comparable latent representation)."""
    L = cfg["L"]

    def stack(d0, H):
        bound = 1.0 / math.sqrt(H)
        out = []
        for l in range(L):
            d = d0 if l == 0 else H
            out.append({"W": rng.uniform(-bound, bound, (4 * H, d)), "R": rng.uniform(-bound, bound, (4 * H, H)),
                        "b_in": rng.uniform(-bound, bound, 4 * H), "b_rec": rng.uniform(-bound, bound, 4 * H)})
        return out

    # Phi[0] = network for the shared market features, Phi[1..K] = per-asset-group networks
    Phi = [stack(cfg["Dg"], cfg["Hg"])] + [stack(cfg["De"], cfg["He"]) for _ in range(cfg["K"])]
    return {"gamma": np.ones(cfg["D"]), "eta": np.zeros(cfg["D"]), "Phi": Phi,
            "W_o": np.zeros((cfg["N"], cfg["Z"])), "b_o": np.zeros(cfg["N"])}


def iter_params(Theta):
    """Yield (name, array) for every parameter in a fixed order. The same order is used for counting,
    saving, loading and for matching parameters with their gradients in the optimizer."""
    yield "gamma", Theta["gamma"]
    yield "eta", Theta["eta"]
    for k, Phi in enumerate(Theta["Phi"]):
        for l, P in enumerate(Phi):
            for nm in ("W", "R", "b_in", "b_rec"):
                yield "Phi%d_L%d_%s" % (k, l + 1, nm), P[nm]
    yield "W_o", Theta["W_o"]
    yield "b_o", Theta["b_o"]


def theta_like(Theta):
    """Zero-filled copy of Theta's structure (holds gradients)."""
    return {"gamma": np.zeros_like(Theta["gamma"]), "eta": np.zeros_like(Theta["eta"]),
            "Phi": [[{k: np.zeros_like(v) for k, v in P.items()} for P in Phi] for Phi in Theta["Phi"]],
            "W_o": np.zeros_like(Theta["W_o"]), "b_o": np.zeros_like(Theta["b_o"])}


def count_params(Theta):
    return int(sum(a.size for _, a in iter_params(Theta)))


def p_stack(d, H, L):
    """Number of parameters of an L-layer LSTM stack with input size d and hidden size H
    (each layer has 4 gates, each with input weights, recurrent weights and two biases)."""
    return 4 * H * (d + H) + 8 * H + (L - 1) * (4 * H * 2 * H + 8 * H)


# ======================================================================================
# Forward / backward pass of one model (Sec. 3, Figure 1)
# ======================================================================================

def softmax_beta(o, beta):
    """Turn the network's raw scores o (B,N) into long-only weights that sum to 1 (no short selling).
    beta is the model temperature of Sec. 3: a larger beta makes the portfolio more concentrated, a smaller
    beta spreads it out, so it can be used at prediction time to cap how much goes into one asset."""
    mx = o.max(axis=1, keepdims=True)
    ex = np.exp(beta * (o - mx))
    return ex / ex.sum(axis=1, keepdims=True)


def groups_of(cfg):
    """Map each weight-sharing group id to the list of assets in it (0-indexed asset positions)."""
    g = {k: [] for k in range(1, cfg["K"] + 1)}
    for i, k in enumerate(cfg["kappa"]):
        g[k].append(i)
    return g


def model_forward(U, Theta, mu, var, beta, mode, rng, cfg, keep_cache=True):
    """Forward pass of the network in Figure 1: features -> BatchNorm -> LSTM -> FC -> softmax -> weights.

    U (B,T,D) is a batch of B windows of T days. Its columns are laid out as: the De features of asset 0,
    then of asset 1, ..., then the Dg global features. (mu, var) are the batch-norm statistics: batch
    statistics in TRAIN mode, running statistics in EVAL mode.
    1. Batch norm standardizes every feature.
    2. Each asset's columns go through the LSTM stack of its group. Assets of one group are stacked on the
       batch axis, so they literally share weights and are all encoded the same way.
    3. The global columns go through their own LSTM stack.
    4. The last hidden states are concatenated into z = [asset 0, asset 1, ..., global].
    5. A fully connected layer o = W_o z + b_o gives one score per asset and the softmax turns the
       scores into portfolio weights.
    Returns the weights (B,N) and a cache for the backward pass."""
    N, De, He, Dg, Hg = cfg["N"], cfg["De"], cfg["He"], cfg["Dg"], cfg["Hg"]
    B = U.shape[0]
    Ubar, xhat = bn_apply(U, mu, var, Theta["gamma"], Theta["eta"], cfg["eps"])
    z = np.zeros((B, cfg["Z"]))
    enc, groups = {}, groups_of(cfg)
    for k, members in groups.items():
        if not members:
            continue
        Yk = np.concatenate([Ubar[:, :, i * De:(i + 1) * De] for i in members], axis=0)
        e, ec = lstm_encode(Yk, Theta["Phi"][k], cfg["p"], mode, rng, keep_cache)
        enc[k] = ec
        for j, i in enumerate(members):
            z[:, i * He:(i + 1) * He] = e[j * B:(j + 1) * B]
    Yg = Ubar[:, :, N * De:]            # shared market features
    e0, ec0 = lstm_encode(Yg, Theta["Phi"][0], cfg["p"], mode, rng, keep_cache)
    enc[0] = ec0
    z[:, N * He:] = e0
    o = z @ Theta["W_o"].T + Theta["b_o"]
    w = softmax_beta(o, beta)
    cache = {"xhat": xhat, "z": z, "w": w, "beta": beta, "enc": enc, "groups": groups, "B": B, "T": U.shape[1]}
    return w, cache


def model_backward(dw, cache, Theta, cfg):
    """Backward pass of model_forward. dw (B,N) is the gradient of the loss with respect to the weights.
    Returns gradients with the same structure as Theta. Gradients from all assets in a group are added
    into that group's single shared parameter set."""
    N, De, He = cfg["N"], cfg["De"], cfg["He"]
    B, T = cache["B"], cache["T"]
    w, beta = cache["w"], cache["beta"]
    do = beta * w * (dw - (w * dw).sum(axis=1, keepdims=True))      # softmax backward
    G = theta_like(Theta)
    G["W_o"][:] = do.T @ cache["z"]
    G["b_o"][:] = do.sum(axis=0)
    dz = do @ Theta["W_o"]
    dUbar = np.zeros((B, T, cfg["D"]))
    for k, members in cache["groups"].items():
        if not members:
            continue
        dh = np.concatenate([dz[:, i * He:(i + 1) * He] for i in members], axis=0)
        gPhi, dY = lstm_encode_backward(dh, cache["enc"][k], Theta["Phi"][k])
        for l in range(cfg["L"]):
            for nm in gPhi[l]:
                G["Phi"][k][l][nm] += gPhi[l][nm]
        for j, i in enumerate(members):
            dUbar[:, :, i * De:(i + 1) * De] = dY[j * B:(j + 1) * B]
    gPhi, dY = lstm_encode_backward(dz[:, N * He:], cache["enc"][0], Theta["Phi"][0])
    for l in range(cfg["L"]):
        for nm in gPhi[l]:
            G["Phi"][0][l][nm] += gPhi[l][nm]
    dUbar[:, :, N * De:] = dY
    G["gamma"][:], G["eta"][:] = bn_backward(dUbar, cache["xhat"])
    return G


# ======================================================================================
# Ensemble prediction (seed averaging) and readout start-up (bias targeting), Sec. 4
# ======================================================================================

def ensemble_predict(U, members, beta, cfg):
    """Seed averaging (Sec. 4): run the M independently trained models on the same input and average their
    output weights. Averaging portfolios keeps the result long-only and fully invested, and reduces the
    noise caused by random initialization. Each member uses its own saved running batch-norm statistics."""
    wbar = np.zeros((U.shape[0], cfg["N"]))
    for Theta, mu_run, var_run in members:
        w, _ = model_forward(U, Theta, mu_run, var_run, beta, "EVAL", None, cfg, keep_cache=False)
        wbar += w / len(members)
    return wbar


def predict_batched(U, members, beta, cfg, bs=64):
    """ensemble_predict, 64 windows at a time to limit memory."""
    return np.concatenate([ensemble_predict(U[i:i + bs], members, beta, cfg) for i in range(0, U.shape[0], bs)], 0)


def init_readout(Theta, wstar, eps_log, beta_tr):
    """Bias targeting (Sec. 4). Sets the readout weights W_o to zero and the bias to log(wstar)/beta, where
    wstar is the long-only tangency (maximum Sharpe ratio) portfolio from the training data. With W_o = 0
    the network ignores its inputs, and the softmax of these biases gives back exactly wstar, so training
    starts from the Markowitz portfolio and only moves away from it if that improves the objective.
    Zero weights are floored at eps_log so the log stays finite."""
    Theta["W_o"][:] = 0.0
    Theta["b_o"][:] = np.log(np.maximum(wstar, eps_log)) / beta_tr
    return Theta["W_o"], Theta["b_o"]


# ======================================================================================
# Training objective (eq. 1): expected return minus a variance penalty
# For a sampled month t the score is  J = w'mu_hat - lam * w'Sigma_hat w , where mu_hat and
# Sigma_hat are the sample mean and covariance of the 21 daily returns that FOLLOW the
# decision date. The model is trained to maximize the average J over many sampled months.
# The paper prefers this to maximizing the Sharpe ratio because it is less noisy and is time-separable.
# ======================================================================================

def horizon_stats(rho):
    """Sample mean and covariance of the S daily returns of each holding horizon.
    rho (B,S,N) holds B horizons -> mu_hat (B,N) and Sigma_hat (B,N,N). The covariance uses the
    unbiased divisor S-1."""
    S = rho.shape[1]
    mu_hat = rho.mean(axis=1)
    cen = rho - mu_hat[:, None, :]
    Sigma_hat = np.einsum("bsi,bsj->bij", cen, cen) / (S - 1)
    return mu_hat, Sigma_hat


def objective(w, rho, lam):
    """Score to maximize, per sample: w'mu_hat - lam * w'Sigma_hat w (eq. 1 of the paper).
    Returns the score J (B,) together with mu_hat and Sigma_hat."""
    mu_hat, Sigma_hat = horizon_stats(rho)
    return objective_from_stats(w, mu_hat, Sigma_hat, lam), mu_hat, Sigma_hat


def objective_from_stats(w, mu_hat, Sigma_hat, lam):
    """Same score as objective(), from precomputed mean and covariance (saves recomputing them every batch)."""
    return (w * mu_hat).sum(axis=1) - lam * np.einsum("bi,bij,bj->b", w, Sigma_hat, w)


def objective_grad_w(w, mu_hat, Sigma_hat, lam):
    """Gradient of the score with respect to the weights: mu_hat - 2*lam*Sigma_hat w (Sigma_hat is symmetric)."""
    return mu_hat - 2.0 * lam * np.einsum("bij,bj->bi", Sigma_hat, w)


def objective_reference(w, rho, lam):
    """Slow loop version of the score for ONE sample. Used only by the self-tests."""
    S, N = rho.shape
    mu_hat = [0.0] * N
    for i in range(N):
        s = 0.0
        for tau in range(S):
            s = s + rho[tau][i]
        mu_hat[i] = s / S
    Sig = [[0.0] * N for _ in range(N)]
    for i in range(N):
        for j in range(N):
            s = 0.0
            for tau in range(S):
                s = s + (rho[tau][i] - mu_hat[i]) * (rho[tau][j] - mu_hat[j])
            Sig[i][j] = s / (S - 1)
    lin = 0.0
    for i in range(N):
        lin = lin + w[i] * mu_hat[i]
    quad = 0.0
    for i in range(N):
        for j in range(N):
            quad = quad + w[i] * Sig[i][j] * w[j]
    return lin - lam * quad


# ======================================================================================
# Optimizer
# ======================================================================================

class RAdam:
    """RAdam (rectified Adam, Liu et al. 2021), the optimizer used in the paper's training.
    Like Adam it keeps running averages of the gradient and its square, but in the first iterations the
    variance estimate is unreliable, so it is "rectified": plain momentum steps are used until enough
    steps have passed. Updates the given numpy arrays in place; step() takes gradients in the same order."""

    def __init__(self, params, lr=5e-5, betas=(0.9, 0.999), eps=1e-8):
        self.params, self.lr, self.b1, self.b2, self.eps = params, lr, betas[0], betas[1], eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0
        self.rho_inf = 2.0 / (1.0 - self.b2) - 1.0

    def step(self, grads):
        self.t += 1
        t, b1, b2 = self.t, self.b1, self.b2
        rho_t = self.rho_inf - 2.0 * t * (b2 ** t) / (1.0 - b2 ** t)
        bc1 = 1.0 - b1 ** t
        bc2 = 1.0 - b2 ** t
        if rho_t > 5.0:                 # adaptive step once the variance estimate is reliable
            r = math.sqrt(((rho_t - 4.0) * (rho_t - 2.0) * self.rho_inf) /
                          ((self.rho_inf - 4.0) * (self.rho_inf - 2.0) * rho_t))
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m *= b1
            m += (1.0 - b1) * g
            v *= b2
            v += (1.0 - b2) * g * g
            mhat = m / bc1
            if rho_t > 5.0:
                p -= self.lr * r * mhat / (np.sqrt(v / bc2) + self.eps)
            else:
                p -= self.lr * mhat     # plain momentum step in the first iterations


# ======================================================================================
# Anchor portfolio: long-only maximum-Sharpe (tangency) portfolio from Markowitz's MPT.
# It is used twice: as the starting point of the model (bias targeting) and as the MPT benchmark.
# ======================================================================================

def project_simplex(v):
    """Closest point to v with all entries >= 0 that sum to 1."""
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    rho = np.nonzero(u - css / ind > 0)[0][-1]
    theta = css[rho] / (rho + 1.0)
    return np.maximum(v - theta, 0.0)


def sharpe_of(w, mu, Sigma):
    """w'mu / sqrt(w'Sigma w), with a zero risk-free rate. -inf if the variance is not positive."""
    v = float(w @ Sigma @ w)
    return float(w @ mu) / math.sqrt(v) if v > 0 else -np.inf


def golden_max(f, lo, hi, iters=80):
    """Golden-section search for the maximum of f on [lo, hi]."""
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c, d = b - gr * (b - a), a + gr * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(iters):
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = f(d)
    return 0.5 * (a + b)


def tangency_longonly(mu, Sigma):
    """Long-only max-Sharpe (tangency) weights from the mean mu (N,) and covariance Sigma (N,N) of returns.
    There is no closed form once short selling is banned, so it is solved numerically:
    two assets -> fine grid search plus golden-section refinement; more assets -> projected gradient
    ascent from several starting points."""
    mu = np.asarray(mu, float)
    N = len(mu)
    if N == 1:
        return np.ones(1)
    if np.max(mu) <= 0.0:               # no asset has a positive mean: use the best one alone
        w = np.zeros(N)
        w[int(np.argmax(mu))] = 1.0
        return w
    if N == 2:                          # coarse grid, then refine around the best point
        grid = np.linspace(0.0, 1.0, 2001)
        Wg = np.stack([grid, 1.0 - grid], axis=1)
        var = np.einsum("gi,ij,gj->g", Wg, Sigma, Wg)
        S = np.where(var > 0, (Wg @ mu) / np.sqrt(np.maximum(var, 1e-300)), -np.inf)
        i = int(np.argmax(S))
        lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, 2000)]
        f = lambda x: sharpe_of(np.array([x, 1.0 - x]), mu, Sigma)
        cands = [lo, golden_max(f, lo, hi), hi]
        x = max(cands, key=f)
        return np.array([x, 1.0 - x])
    best, bestS = None, -np.inf         # N > 2: projected gradient ascent from several starting points
    starts = [np.eye(N)[i] for i in range(N)] + [np.ones(N) / N]
    for w in starts:
        w = w.copy()
        s = sharpe_of(w, mu, Sigma)
        for _ in range(500):
            v = float(w @ Sigma @ w)
            if v <= 0:
                break
            sd = math.sqrt(v)
            g = mu / sd - (w @ mu) * (Sigma @ w) / sd ** 3
            gn = np.linalg.norm(g)
            if gn < 1e-14:
                break
            step, improved = 0.5 / gn, False
            while step > 1e-14:
                wn = project_simplex(w + step * g)
                sn = sharpe_of(wn, mu, Sigma)
                if sn > s + 1e-15:
                    w, s, improved = wn, sn, True
                    break
                step *= 0.5
            if not improved:
                break
        if s > bestS:
            best, bestS = w, s
    return best


def anchor_from_rows(R, lo, hi, limit=None):
    """Tangency weights estimated from the sample mean and covariance of return rows lo..hi-1. R (n,N) -> (N,).
    `limit` is the first row the estimate is NOT allowed to see (e.g. the start of the test period);
    the assert stops any accidental look-ahead."""
    if limit is not None:
        assert lo >= 0 and hi <= limit, "look-ahead: estimation rows %d..%d exceed limit %d" % (lo, hi - 1, limit)
    X = R[lo:hi]
    mu = X.mean(axis=0)
    cen = X - mu
    Sigma = cen.T @ cen / (len(X) - 1)
    return tangency_longonly(mu, Sigma)


# ======================================================================================
# Data loading and walk-forward schedule
# ======================================================================================

def load_data(data_dir, meta):
    """Read the feature and return CSVs and check they match the metadata (columns, row count, dates,
    and that each asset's 1-day-return feature equals its return series). Rows at the start that
    contain NaN (warm-up for the rolling features) are dropped; a NaN anywhere later is an error.
    Returns dict(dates, F (n,D) features, R (n,N) daily returns, n_dropped, assets)."""
    def read(path):
        with open(path, newline="") as fh:
            rows = list(csv.reader(fh))
        return rows[0], rows[1:]

    hf, rf = read(os.path.join(data_dir, "features_daily.csv"))
    hr, rr = read(os.path.join(data_dir, "asset_returns_daily.csv"))
    print("features header: %d columns, first 3 = %s ... last = %s" % (len(hf), hf[:3], hf[-1]))
    print("returns  header:", hr)
    assert hf[0] == "Date" and hf[1:] == meta["columns_in_u_order"], "feature columns != columns_in_u_order"
    assert hr[1:] == meta["assets"], "return columns != meta assets"
    assert len(rf) == len(rr) == meta["n_rows"], "row count != n_rows (%d, %d vs %d)" % (len(rf), len(rr), meta["n_rows"])
    dates_f, dates_r = [r[0] for r in rf], [r[0] for r in rr]
    assert dates_f == dates_r, "feature and return dates are not aligned"
    assert [dates_f[0], dates_f[-1]] == meta["date_range"], "date range != meta"

    def tofloat(rows):
        return np.array([[float(x) if x not in ("", "NA", "nan", "NaN") else np.nan for x in r[1:]] for r in rows], dtype=np.float64)

    F, R = tofloat(rf), tofloat(rr)
    bad = np.isnan(F).any(axis=1) | np.isnan(R).any(axis=1) | ~np.isfinite(F).all(axis=1)
    n_drop = 0
    if bad.any():
        first_good = int(np.argmax(~bad))
        assert not bad[first_good:].any(), "NaN/inf after the first clean row (interior gap)"
        n_drop = first_good
        F, R, dates_f = F[first_good:], R[first_good:], dates_f[first_good:]
    assert not np.isnan(F).any() and not np.isnan(R).any()
    # the 1-day-return feature of each asset must equal the returns file
    cols = meta["columns_in_u_order"]
    for a, name in enumerate(meta["assets"]):
        j = cols.index("%s__ret_1d" % name)
        assert np.allclose(F[:, j], R[:, a], atol=1e-8), "%s__ret_1d != returns csv" % name
    print("dropped %d warm-up rows; usable rows n = %d (%s .. %s)" % (n_drop, len(F), dates_f[0], dates_f[-1]))
    return {"dates": dates_f, "F": np.ascontiguousarray(F), "R": np.ascontiguousarray(R), "n_dropped": n_drop,
            "assets": meta["assets"]}


def build_schedule(n, cfg, test_frac=0.6, refit_days=252, interval=21, val_days=504, max_refits=None, i0=None):
    """Expanding-window walk-forward plan of Sec. 4. Returns (list of refits, first test row i0, test end row).
    Refit k trains on rows 0..train_end-1 with train_end = i0 + 252*k (the window grows by one year per refit),
    keeps the last 504 of those rows for validation / early stopping, and then trades 12 rebalances of
    21 days each. The first rebalance row is train_end-1 (last training day; its features are known at
    the close), and the weights are held from the next day on.
    The paper starts the test set at 40% of the sample; i0 defaults to int(test_frac * n) unless a first
    test row is given (main() pins it to the paper's start date)."""
    i0 = int(test_frac * n) if i0 is None else int(i0)
    refits, k = [], 0
    while True:
        train_end = i0 + refit_days * k
        if train_end >= n or (max_refits is not None and k >= max_refits):
            break
        decisions = [train_end - 1 + interval * j for j in range(refit_days // interval)]
        decisions = [d for d in decisions if d + 1 <= n - 1]
        refits.append({"k": k, "train_end": train_end, "val_start": train_end - val_days, "decisions": decisions})
        k += 1
    test_end = min(n, refits[-1]["train_end"] + refit_days)
    return refits, i0, test_end


def window_index(ts, T):
    """Row indices of the T-day input windows that END at each row in ts -> array (len(ts), T)."""
    return np.asarray(ts)[:, None] + np.arange(-T + 1, 1)[None, :]


# ======================================================================================
# Training with early stopping
# ======================================================================================

_G = {}   # data shared with worker processes (inherited through fork)


def val_total_return(Theta, mu_run, var_run, F, mu_hat_val, ts_val, cfg):
    """Early-stopping score: the summed expected return w'mu_hat of the model's weights over the validation
    samples (Sec. 4 stops when the total return on the validation set no longer improves). Higher is better."""
    tot = 0.0
    for i in range(0, len(ts_val), 64):
        U = F[window_index(ts_val[i:i + 64], cfg["T"])]
        w, _ = model_forward(U, Theta, mu_run, var_run, cfg["beta_tr"], "EVAL", None, cfg, keep_cache=False)
        tot += float((w * mu_hat_val[i:i + 64]).sum())
    return tot


def train_one(m, k, F, R, cfg, tc, train_end, val_start, wstar, n_epochs, early_stop):
    """Train ONE ensemble member (model number m, refit k) from scratch with RAdam.
    Training samples are decision days t spaced `stride` days apart. For each, the input is the T-day
    window ending at t and the target statistics (mu_hat, Sigma_hat) come from the S daily returns
    AFTER t; the loss is the negative average of the eq. (1) score.
    early_stop=True : train on rows before val_start, score on the validation rows after every epoch,
                      stop after `patience` epochs without improvement and report the best epoch.
    early_stop=False: retrain on all rows before train_end for exactly n_epochs epochs (the best epoch
                      count found in the early-stopping phase).
    The model starts at the anchor portfolio wstar (bias targeting). Returns the trained parameters,
    the batch-norm running statistics and the training curves."""
    T, S, B, D = cfg["T"], cfg["S"], cfg["B"], cfg["D"]
    rng_init = np.random.default_rng(np.random.SeedSequence([tc["seed"], m, k]))
    Theta = init_theta(cfg, rng_init)           # seeded by (member, refit): each member of the ensemble starts differently,
                                                # and both phases of one member start from the SAME initial weights
    init_readout(Theta, wstar, cfg["eps_log"], cfg["beta_tr"])      # bias targeting: start at the tangency portfolio
    mu_run, var_run = np.zeros(D), np.ones(D)
    rng = np.random.default_rng(np.random.SeedSequence([tc["seed"], m, k, 1 if early_stop else 2]))
    train_hi = (val_start if early_stop else train_end)
    # decision days of the training samples; the S-day return horizon after each one must end inside the training rows
    ts_tr = np.arange(T - 1, train_hi - S, tc["stride"])
    assert ts_tr.max() + S <= train_hi - 1, "leak: training horizon beyond training rows"
    rho_tr = R[ts_tr[:, None] + 1 + np.arange(S)[None, :]]      # the S daily returns after each decision day
    mu_tr, Sig_tr = horizon_stats(rho_tr)                       # targets of eq. (1), computed once up front
    ts_val = mu_val = None
    if early_stop:
        ts_val = np.arange(val_start, train_end - S, tc["stride"])
        assert len(ts_val) > 0 and ts_val.min() >= val_start and ts_val.max() + S <= train_end - 1, "leak: validation horizon"
        mu_val, _ = horizon_stats(R[ts_val[:, None] + 1 + np.arange(S)[None, :]])
    params = [a for _, a in iter_params(Theta)]
    opt = RAdam(params, lr=tc["lr"])
    val_curve, loss_curve = [], []
    best, best_epoch, bad = -np.inf, 1, 0
    epochs_run = 0
    for ep in range(1, n_epochs + 1):
        perm = rng.permutation(len(ts_tr))      # reshuffle the training samples every epoch
        eloss, nb = 0.0, 0
        for b0 in range(0, len(perm), B):
            sel = perm[b0:b0 + B]
            U = F[window_index(ts_tr[sel], T)]
            mu, var = bn_batch_stats(U, mu_run, var_run, cfg["alpha"])                      # batch-norm statistics of this batch
            w, cache = model_forward(U, Theta, mu, var, cfg["beta_tr"], "TRAIN", rng, cfg)  # weights for each window in the batch
            J = objective_from_stats(w, mu_tr[sel], Sig_tr[sel], cfg["lam"])    # score of each chosen portfolio, eq. (1)
            g = objective_grad_w(w, mu_tr[sel], Sig_tr[sel], cfg["lam"])        # how the score changes with the weights
            G = model_backward(-g / len(sel), cache, Theta, cfg)        # loss = -mean(score)
            opt.step([a for _, a in iter_params(G)])
            eloss += float(-J.mean())
            nb += 1
        loss_curve.append(eloss / max(nb, 1))
        epochs_run = ep
        if early_stop:
            v = val_total_return(Theta, mu_run, var_run, F, mu_val, ts_val, cfg)
            val_curve.append(v)
            if v > best:
                best, best_epoch, bad = v, ep, 0
            else:
                bad += 1
                if bad >= tc["patience"]:
                    break
    return {"Theta": Theta, "mu_run": mu_run, "var_run": var_run, "val_curve": val_curve,
            "loss_curve": loss_curve, "best_epoch": best_epoch, "epochs_run": epochs_run}


def fit_member(args):
    """Fit one ensemble member for one refit, in two phases as in Sec. 4:
    (1) train with early stopping on the training rows only, to find the best number of epochs;
    (2) retrain from scratch on the full training window, including the validation years,
        for exactly that many epochs. Phase 1 uses an anchor computed WITHOUT the validation rows,
        phase 2 an anchor computed on the full training window."""
    m, k, cfg, tc, train_end, val_start, wstar_es, wstar_full = args
    F, R = _G["F"], _G["R"]
    es = train_one(m, k, F, R, cfg, tc, train_end, val_start, wstar_es, tc["max_epochs"], True)
    fin = train_one(m, k, F, R, cfg, tc, train_end, val_start, wstar_full, es["best_epoch"], False)
    fin["val_curve"], fin["best_epoch"], fin["epochs_run_es"] = es["val_curve"], es["best_epoch"], es["epochs_run"]
    return fin


def run_training(data, cfg, tc, refits, model_dir, workers=1):
    """Train all refits of the walk-forward, one after the other, and save each as soon as it finishes.
    Each refit trains M ensemble members (seed averaging) that never share anything except the data;
    with workers > 1 the members are trained in parallel processes.
    Returns ({refit k: [(parameters, running mean, running variance) per member]}, info about the run)."""
    import multiprocessing as mp
    _G["F"], _G["R"] = data["F"], data["R"]
    dates = data["dates"]
    models, info = {}, {"anchors": {}, "anchors_es": {}, "epochs": {}, "val_best": {}, "val_curves": {}}
    t0 = time.time()
    for idx, rf in enumerate(refits):
        k, te, vs = rf["k"], rf["train_end"], rf["val_start"]
        assert vs - 1 < te and te - 504 == vs
        # tangency (max-Sharpe) anchors for bias targeting, estimated on past rows only
        wstar_es = anchor_from_rows(data["R"], 0, vs, limit=vs)     # early-stopping phase never sees validation rows
        wstar_full = anchor_from_rows(data["R"], 0, te, limit=te)   # final phase sees the whole training set
        tasks = [(m, k, cfg, tc, te, vs, wstar_es, wstar_full) for m in range(cfg["M"])]
        if workers > 1:
            with mp.get_context("fork").Pool(workers) as pool:
                outs = pool.map(fit_member, tasks)
        else:
            outs = [fit_member(t) for t in tasks]
        models[k] = [(o["Theta"], o["mu_run"], o["var_run"]) for o in outs]
        save_refit(model_dir, k, models[k])
        info["anchors"][k], info["anchors_es"][k] = wstar_full.tolist(), wstar_es.tolist()
        info["epochs"][k] = [int(o["best_epoch"]) for o in outs]
        info["val_best"][k] = [float(max(o["val_curve"])) if o["val_curve"] else None for o in outs]
        info["val_curves"][k] = [[float(x) for x in o["val_curve"]] for o in outs]
        el = time.time() - t0
        eta = el / (idx + 1) * (len(refits) - idx - 1)
        print("[refit %2d/%2d] train_end=%s elapsed=%6.1fs epochs(best, per member)=%s  val_total_ret(mean best)=%.5f  ETA=%6.1fs"
              % (k + 1, len(refits), dates[te - 1], el, info["epochs"][k],
                 float(np.mean([v for v in info["val_best"][k] if v is not None] or [0.0])), eta), flush=True)
    return models, info


# ======================================================================================
# Saving and loading the trained model
# ======================================================================================

def save_refit(path, k, members):
    """Write refit_<k>.npz: for every ensemble member all parameters plus its batch-norm running statistics."""
    os.makedirs(path, exist_ok=True)
    arrs = {}
    for m, (Theta, mu_run, var_run) in enumerate(members):
        for name, a in iter_params(Theta):
            arrs["m%d__%s" % (m, name)] = a
        arrs["m%d__mu_run" % m] = mu_run
        arrs["m%d__var_run" % m] = var_run
    np.savez(os.path.join(path, "refit_%d.npz" % k), **arrs)


def save_model(path, models, config):
    """Save all refits plus config.json (model sizes, training settings, walk-forward dates, anchors) into `path`."""
    os.makedirs(path, exist_ok=True)
    for k, members in models.items():
        save_refit(path, k, members)
    with open(os.path.join(path, "config.json"), "w") as fh:
        json.dump(config, fh, indent=1)


def load_model(path):
    """Load a model written by save_model. Returns ({refit k: members}, config)."""
    with open(os.path.join(path, "config.json")) as fh:
        config = json.load(fh)
    cfg = config["dims_cfg"]
    models = {}
    for rf in config["refits"]:
        k = rf["k"]
        z = np.load(os.path.join(path, "refit_%d.npz" % k))
        members = []
        for m in range(cfg["M"]):
            Theta = init_theta(cfg, np.random.default_rng(0))
            for name, a in iter_params(Theta):
                a[:] = z["m%d__%s" % (m, name)]
            members.append((Theta, z["m%d__mu_run" % m].copy(), z["m%d__var_run" % m].copy()))
        models[k] = members
    return models, config


# ======================================================================================
# Benchmarks
# ======================================================================================

def mpt_weights(R, d):
    """MPT benchmark of Sec. 6: long-only tangency weights estimated on an expanding window, i.e. all
    returns up to and including rebalance row d (re-estimated at every rebalance)."""
    return anchor_from_rows(R, 0, d + 1, limit=d + 1)


def ew_weights(N):
    """Equal-weight benchmark: 1/N in every asset (rebalanced back to 1/N at every rebalance date)."""
    return np.ones(N) / N


# ======================================================================================
# Backtest
# ======================================================================================

def our_weights(data, cfg, models, refits, beta):
    """Our ensemble's weights at every rebalance row of every refit, using only the model trained before
    that refit's test year. Returns the rebalance rows (P,), the weights (P,N) and the refit id of each (P,)."""
    decs, Ws, ks = [], [], []
    for rf in refits:
        if rf["k"] not in models or not rf["decisions"]:
            continue
        d = np.array(rf["decisions"])
        assert d.min() - cfg["T"] + 1 >= 0
        U = data["F"][window_index(d, cfg["T"])]
        Ws.append(predict_batched(U, models[rf["k"]], beta, cfg))
        decs.extend(d.tolist())
        ks.extend([rf["k"]] * len(d))
    return np.array(decs), np.concatenate(Ws, 0), np.array(ks)


def simulate(R, decisions, weights, test_end, interval=21, cost_rate=COST_BPS / 1e4):
    """Daily returns of a rebalance-then-drift strategy (used identically for Ours, MPT and EW).
    After each rebalance row d the new weights are held for up to `interval` days. Without trading, the
    weights drift with the day's returns. Turnover = sum of absolute weight changes versus the drifted
    weights, and the trading cost (cost_rate * turnover) is deducted from the first holding day's net return.
    Returns gross and net daily returns, their row numbers and the turnover of each rebalance."""
    N = weights.shape[1]
    w_dr = np.zeros(N)                  # start in cash, so the first trade buys the whole portfolio
    gross, net, rows, turn = [], [], [], []
    for d, w_new in zip(decisions, weights):
        assert abs(w_new.sum() - 1) < 1e-9 and (w_new >= -1e-15).all()
        t_o = float(np.abs(w_new - w_dr).sum())
        turn.append(t_o)
        w = w_new.copy()
        for r_idx in range(d + 1, min(d + interval, test_end - 1) + 1):
            r = R[r_idx]
            rp = float(w @ r)
            w = w * (1.0 + r) / (1.0 + rp)      # weights drift with the day's returns
            gross.append(rp)
            net.append(rp - (cost_rate * t_o if r_idx == d + 1 else 0.0))
            rows.append(r_idx)
        w_dr = w
    return {"gross": np.array(gross), "net": np.array(net), "rows": np.array(rows), "turnover": np.array(turn)}


# ======================================================================================
# Performance metrics
# ======================================================================================

def max_drawdown(r):
    """Maximum drawdown: the largest peak-to-trough fall of the wealth curve (a negative number).
    r = daily returns; the wealth curve starts at 1."""
    wealth = np.concatenate([[1.0], np.cumprod(1.0 + r)])
    peak = np.maximum.accumulate(wealth)
    return float((wealth / peak - 1.0).min())


def perf_metrics(r):
    """The statistics of Table 4 from a series of daily returns r:
    total return (compounded), annualized mean return (arithmetic, x252), annualized volatility,
    Sharpe ratio (mean / volatility, zero risk-free rate), worst and best day, and maximum drawdown."""
    mean = float(r.mean()) * TRADING_DAYS
    vol = float(r.std(ddof=1)) * math.sqrt(TRADING_DAYS)
    return {"Tot. ret.": float(np.prod(1.0 + r) - 1.0), "Mean ret.": mean, "Volatility": vol,
            "Sharpe": mean / vol if vol > 0 else float("nan"), "Min": float(r.min()), "Max": float(r.max()),
            "MaxDD": max_drawdown(r)}


# ======================================================================================
# Output: tables, CSVs and weight charts
# ======================================================================================

def fmt_table(title, header, rows, fmt="%.2f"):
    """Plain-text table. rows: list of (label, [numbers])."""
    w0 = max(len(r[0]) for r in rows + [(" ", [])]) + 2
    lines = [title, " " * w0 + "".join("%12s" % h for h in header)]
    for lab, vals in rows:
        lines.append(lab.ljust(w0) + "".join("%12s" % (fmt % v) for v in vals))
    return "\n".join(lines)


def write_csv(path, header, rows):
    with open(path, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(header)
        wr.writerows(rows)


def _draw_weights(ax, W, labels, assets, title, which="ours"):
    """Stacked bar chart of portfolio weights over time (one bar per monthly rebalance), as in Figures 4 and 5.
    `which` selects the paper-style tick positions: "ours" or "mpt"."""
    x = np.arange(len(W))
    bottom = np.zeros(len(W))
    for a, name in enumerate(assets):
        ax.bar(x, W[:, a], bottom=bottom, width=1.0, color=ASSET_COLORS.get(name, None), linewidth=BAR_EDGE_LW, edgecolor=BAR_EDGE_COLOR, label=name)
        bottom += W[:, a]
    ax.set_xlim(-0.5, len(W) - 0.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Weights")
    ax.set_title(title, fontsize=10)
    ticks, last_year = [], None
    if PAPER_STYLE_TICKS:
        ticks = [i for i in PAPER_TICK_BARS[which] if i < len(labels)]
    else:
        for i, lab in enumerate(labels):
            if lab[:4] != last_year:
                ticks.append(i); last_year = lab[:4]
    ax.set_xticks(ticks)
    ax.set_xticklabels([labels[i] for i in ticks], rotation=45, ha="right", fontsize=8)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)


def fig45_weights(W_ours, W_mpt, labels, assets, out_dir):
    """Save the weight charts: Figure 4 (our strategy) and Figure 5 (MPT), as two files or one two-panel file."""
    if TWO_PANEL_FIG45:
        fig, axs = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
        _draw_weights(axs[0], W_ours, labels, assets, "Our strategy", "ours")
        _draw_weights(axs[1], W_mpt, labels, assets, "MPT", "mpt")
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, "fig4_5_weights.png"), dpi=200); plt.close(fig)
        return
    for W, title, fn, which in ((W_ours, "Figure 4: portfolio weights, our strategy", "fig4_weights_ours.png", "ours"),
                                (W_mpt, "Figure 5: portfolio weights, MPT", "fig5_weights_mpt.png", "mpt")):
        fig, ax = plt.subplots(figsize=(10, 3.8))
        _draw_weights(ax, W, labels, assets, title, which)
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, fn), dpi=200); plt.close(fig)


# ======================================================================================
# Self-tests (run at start; any failure stops the program)
# ======================================================================================

def _ok(msg):
    print("[PASS] " + msg, flush=True)


def tiny_cfg():
    """Very small model used for the gradient check."""
    return dict(N=3, K=2, De=3, Dg=2, D=3 * 3 + 2, He=2, Hg=3, Z=3 * 2 + 3, L=2, kappa=[1, 2, 1], T=6, S=4, p=0.0,
                lam=0.1, M=2, B=3, eps=1e-5, alpha=0.1, eps_log=1e-8, beta_tr=1.0)


def fd_check(cfg, p, beta, seed=0, eps_fd=1e-6, n_pick=3, tol=1e-5):
    """Gradient check: compare the hand-written gradients with finite differences (nudge one parameter up and
    down, see how the loss changes) on a tiny model. Because backprop is hand-coded here, this is the main
    guard against gradient bugs."""
    rng = np.random.default_rng(seed)
    Theta = init_theta(cfg, rng)
    for _, a in iter_params(Theta):
        a += 0.3 * rng.standard_normal(a.shape)             # move every parameter away from its start value
    B, T, D, S, N = cfg["B"], cfg["T"], cfg["D"], cfg["S"], cfg["N"]
    U = rng.standard_normal((B, T, D)) * 2.0 + 1.0
    rho = rng.standard_normal((B, S, N))
    mu_hat, Sig = horizon_stats(rho)
    mu, var = bn_batch_stats(U, np.zeros(D), np.ones(D), cfg["alpha"])

    def loss():
        r = np.random.default_rng(777)                       # same dropout masks every call
        w, _ = model_forward(U, Theta, mu, var, beta, "TRAIN", r, cfg)
        return float(-objective_from_stats(w, mu_hat, Sig, cfg["lam"]).mean())

    r = np.random.default_rng(777)
    w, cache = model_forward(U, Theta, mu, var, beta, "TRAIN", r, cfg)
    g = objective_grad_w(w, mu_hat, Sig, cfg["lam"])
    G = model_backward(-g / B, cache, Theta, cfg)
    worst, kinds = 0.0, set()
    prng = np.random.default_rng(seed + 1)
    for (name, a), (_, ga) in zip(iter_params(Theta), iter_params(G)):
        for _ in range(n_pick):
            idx = tuple(int(prng.integers(s)) for s in a.shape)
            old = a[idx]
            a[idx] = old + eps_fd; lp = loss()
            a[idx] = old - eps_fd; lm = loss()
            a[idx] = old
            fd = (lp - lm) / (2 * eps_fd)
            err = abs(fd - ga[idx]) / max(abs(fd), abs(ga[idx]), 1e-4)
            worst = max(worst, err)
            kinds.add(name.split("_")[-1] if name.startswith("Phi") else name)
            assert err < tol, "FD mismatch %s%s: fd=%.3e analytic=%.3e rel=%.2e" % (name, idx, fd, ga[idx], err)
    return worst, sorted(kinds)


def run_tests(meta, cfg, n_rows, test_frac=0.6, i0=None):
    """Self-tests that run before every training. They check: the parameter count, that the fast vectorized
    code equals simple loop versions, that the hand-written gradients equal finite-difference gradients,
    that the model starts at the anchor portfolio, that outputs are valid long-only weights, that no step of
    the walk-forward looks into the future, and that the tangency solver finds the true maximum."""
    # 1. parameter count
    th = init_theta(cfg, np.random.default_rng(0))
    cnt = count_params(th)
    formula = 2 * cfg["D"] + p_stack(cfg["Dg"], cfg["Hg"], cfg["L"]) + cfg["K"] * p_stack(cfg["De"], cfg["He"], cfg["L"]) \
        + cfg["N"] * cfg["Z"] + cfg["N"]
    assert cnt == formula == meta["dims"]["trainable_params_per_member"] == 33244, (cnt, formula)
    _ok("1. params per member = %d (arrays) = %d (formula) = meta" % (cnt, formula))
    # 2. fast vectorized code matches the slow loop versions
    rng = np.random.default_rng(1)
    B, din, H = 5, 7, 4
    x, h, c = rng.standard_normal((B, din)), rng.standard_normal((B, H)), rng.standard_normal((B, H))
    W, R_, bi, br = rng.standard_normal((4 * H, din)), rng.standard_normal((4 * H, H)), rng.standard_normal(4 * H), rng.standard_normal(4 * H)
    h2, c2, _ = lstm_cell(x, h, c, W, R_, bi, br)
    e = 0.0
    for b in range(B):
        hr, cr = lstm_cell_reference(x[b], h[b], c[b], W, R_, bi, br, din, H)
        e = max(e, np.abs(hr - h2[b]).max(), np.abs(cr - c2[b]).max())
    assert e < 1e-10, e
    T_, D_ = 9, 6
    U = rng.standard_normal((4, T_, D_)); mu, var = rng.standard_normal(D_), rng.random(D_) + 0.5
    ga, et = rng.standard_normal(D_), rng.standard_normal(D_)
    Ub, _ = bn_apply(U, mu, var, ga, et, 1e-5)
    e2 = max(np.abs(bn_apply_reference(U[b], mu, var, ga, et, 1e-5) - Ub[b]).max() for b in range(4))
    assert e2 < 1e-10, e2
    wv = rng.random((3, 4)); wv /= wv.sum(1, keepdims=True); rho = rng.standard_normal((3, 21, 4)) * 0.01
    Jv, _, _ = objective(wv, rho, 0.1)
    e3 = max(abs(objective_reference(wv[b], rho[b], 0.1) - Jv[b]) for b in range(3))
    assert e3 < 1e-10, e3
    assert np.abs(tanh(x) - (np.exp(x) - np.exp(-x)) / (np.exp(x) + np.exp(-x))).max() < 1e-12
    _ok("2. vectorized == loop reference: lstm_cell %.1e, bn_apply %.1e, objective %.1e" % (e, e2, e3))
    # 3. analytic gradients match finite differences
    tc = tiny_cfg()
    w1, kinds = fd_check(tc, p=0.0, beta=2.0, seed=0)
    tc2 = dict(tc, p=0.25)
    w2, _ = fd_check(tc2, p=0.25, beta=1.0, seed=3)
    _ok("3. FD gradient check (N=3, K=2, kappa=[1,2,1], L=2; p=0 and p=0.25): worst rel err %.1e / %.1e over %s" % (w1, w2, kinds))
    rng = np.random.default_rng(5)
    o = rng.standard_normal((4, 3)); beta = 1.7; g = rng.standard_normal((4, 3))
    wv = softmax_beta(o, beta)
    do = beta * wv * (g - (wv * g).sum(1, keepdims=True))
    fd = np.zeros_like(o)
    for i in range(4):
        for j in range(3):
            op, om = o.copy(), o.copy(); op[i, j] += 1e-6; om[i, j] -= 1e-6
            fd[i, j] = ((softmax_beta(op, beta) - softmax_beta(om, beta)) * g).sum() / 2e-6
    assert np.abs(fd - do).max() < 1e-8
    _ok("3b. analytic softmax_beta gradient vs finite differences: %.1e" % np.abs(fd - do).max())
    # 4. a fresh model outputs the anchor weights
    th = init_theta(cfg, np.random.default_rng(2))
    wstar = np.array([1.0, 0.0])
    init_readout(th, wstar, cfg["eps_log"], cfg["beta_tr"])
    U = rng.standard_normal((3, 10, cfg["D"])) * 5
    w, _ = model_forward(U, th, np.zeros(cfg["D"]), np.ones(cfg["D"]), cfg["beta_tr"], "EVAL", None, cfg)
    q = np.maximum(wstar, cfg["eps_log"]); q = q / q.sum()
    assert np.abs(w - q).max() < 1e-12, np.abs(w - q).max()
    l1 = np.abs(w - wstar).sum(axis=1).max()
    assert l1 <= 2 * cfg["N"] * cfg["eps_log"], l1
    _ok("4. readout start: output == floored anchor (err %.1e); ||w-w*||_1=%.2e <= 2*N*eps_log=%.1e" % (np.abs(w - q).max(), l1, 2 * cfg["N"] * cfg["eps_log"]))
    # 5. outputs are valid portfolios (non-negative, sum to 1)
    th = init_theta(cfg, np.random.default_rng(3))
    for _, a in iter_params(th):
        a += 0.5 * rng.standard_normal(a.shape)
    for beta in (0.5, 1.0, 3.0):
        w, _ = model_forward(rng.standard_normal((6, 8, cfg["D"])) * 10, th, np.zeros(cfg["D"]), np.ones(cfg["D"]), beta, "EVAL", None, cfg)
        assert (w >= 0).all() and np.abs(w.sum(1) - 1).max() < 1e-12
    wbar = ensemble_predict(rng.standard_normal((4, 8, cfg["D"])), [(th, np.zeros(cfg["D"]), np.ones(cfg["D"]))] * 2, 1.0, cfg)
    assert (wbar >= 0).all() and np.abs(wbar.sum(1) - 1).max() < 1e-12
    _ok("5. all model/ensemble outputs are valid weights (tol 1e-12)")
    # 6. no look-ahead anywhere in the schedule
    refits, i0, test_end = build_schedule(n_rows, cfg, test_frac, i0=i0)
    for rf in refits:
        te, vs, S, T = rf["train_end"], rf["val_start"], cfg["S"], cfg["T"]
        ts_tr = np.arange(T - 1, vs - S, 1)
        assert ts_tr.max() + S <= vs - 1, "train horizon reaches validation"
        ts_va = np.arange(vs, te - S, 1)
        assert ts_va.max() + S <= te - 1, "validation horizon reaches test"
        assert rf["decisions"][0] == te - 1 and all(d - T + 1 >= 0 for d in rf["decisions"])
        assert vs >= T - 1 and te - vs == 504
    assert refits[0]["train_end"] == i0
    Rdummy = np.random.default_rng(0).standard_normal((50, 2)) * 0.01     # the look-ahead guard must fire
    try:
        anchor_from_rows(Rdummy, 0, 31, limit=30)
    except AssertionError:
        pass
    else:
        raise AssertionError("leakage guard did not fire")
    R2 = Rdummy.copy()
    R2[41:] = 0.5                                            # changing rows after the rebalance row must not change MPT
    assert np.array_equal(mpt_weights(Rdummy, 40), mpt_weights(R2, 40)), "MPT weights depend on future rows"
    _ok("6. no look-ahead: %d refits; train horizons < val start; val horizons < test start; anchors rows < train_end; MPT window ends at rebalance date" % len(refits))
    # 7. tangency solver against brute force
    mu = np.array([0.0006, 0.0003]); Sg = np.array([[1.0e-4, 2.0e-5], [2.0e-5, 2.0e-4]])
    a2 = tangency_longonly(mu, Sg)
    best = max(np.linspace(0, 1, 100001), key=lambda x: sharpe_of(np.array([x, 1 - x]), mu, Sg))
    assert abs(a2[0] - best) < 1e-4
    mu3 = np.append(mu, 0.0004); S3 = np.zeros((3, 3)); S3[:2, :2] = Sg; S3[2, 2] = 3e-4; S3[0, 2] = S3[2, 0] = 1e-5
    a3 = tangency_longonly(mu3, S3)
    assert abs(a3.sum() - 1) < 1e-12 and (a3 >= 0).all()
    f3 = sharpe_of(a3, mu3, S3)
    gridbest = max(sharpe_of(np.array([x, y, 1 - x - y]), mu3, S3) for x in np.linspace(0, 1, 101) for y in np.linspace(0, 1, 101) if x + y <= 1)
    assert f3 >= gridbest - 1e-6
    wu = np.linalg.solve(Sg, mu); wu /= wu.sum()
    if (wu >= 0).all():
        assert abs(wu[0] - a2[0]) < 1e-4
    _ok("7. tangency solver: N=2 grid/golden matches brute force; N=3 projected-gradient >= 101x101 grid")


# ======================================================================================
# Main
# ======================================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=["quick", "full"], default="quick",
                    help="quick: 2 members, <=5 epochs, stride 21, 2 refits. full: paper settings (10 members, <=100 epochs, stride 5, all refits)")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--beta", type=float, default=1.0, help="softmax temperature used when predicting")
    ap.add_argument("--stride", type=int, default=None, help="days between training samples")
    ap.add_argument("--M", type=int, default=None, help="number of ensemble members")
    ap.add_argument("--epochs", type=int, default=None, help="max training epochs per refit")
    ap.add_argument("--patience", type=int, default=5, help="early-stopping patience in epochs")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-refits", type=int, default=None, help="limit the number of yearly refits")
    ap.add_argument("--test-frac", type=float, default=0.6)
    ap.add_argument("--test-start-date", default=PAPER_TEST_START,
                    help="first test (holding) day; the row before it is the first rebalance date. "
                         "Default is the paper's 2011-10-20. 'none' uses int(test_frac * n) instead.")
    ap.add_argument("--workers", type=int, default=1, help="CPU processes for training ensemble members")
    ap.add_argument("--skip-train", action="store_true", help="load the saved model instead of training")
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--model-dir", default="./saved_model")
    ap.add_argument("--out-dir", default="./outputs")
    args = ap.parse_args()
    t_start = time.time()
    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    quick = args.preset == "quick"
    with open(os.path.join(args.data_dir, "dataset_meta.json")) as fh:
        meta = json.load(fh)
    cfg = make_cfg(meta)
    # this script is built for the two-asset dataset (RUSSEL, GSCI): 2 assets in 1 sharing group,
    # 8 features per asset, 21 global features, 37 inputs per day, hidden sizes 4 / 32, 4 layers
    assert (cfg["N"], cfg["K"], cfg["kappa"], cfg["De"], cfg["Dg"], cfg["D"]) == (2, 1, [1, 1], 8, 21, 37)
    assert (cfg["He"], cfg["Hg"], cfg["Z"], cfg["L"]) == (4, 32, 40, 4)
    cfg["M"] = args.M or (2 if quick else 10)
    tc = {"seed": args.seed, "stride": args.stride or (21 if quick else 5), "max_epochs": args.epochs or (5 if quick else 100),
          "patience": args.patience, "lr": args.lr}
    max_refits = args.max_refits if args.max_refits is not None else (2 if quick else None)

    # ---- step 1: load and check the data ----
    print("=" * 90 + "\nDATA")
    data = load_data(args.data_dir, meta)
    n, dates, F, R = len(data["dates"]), data["dates"], data["F"], data["R"]
    i0_arg = None
    if str(args.test_start_date).lower() != "none":
        cand = [i for i, d in enumerate(dates) if d >= args.test_start_date]
        assert cand, "test-start-date %s is after the last data date %s" % (args.test_start_date, dates[-1])
        i0_arg = cand[0]
        print("test start pinned by date: first test row %d = %s (first decision/rebalance date = %s); int(%.2f*n) would give row %d = %s"
              % (i0_arg, dates[i0_arg], dates[i0_arg - 1], args.test_frac, int(args.test_frac * n), dates[int(args.test_frac * n)]))
    # ---- step 2: self-tests (gradients, no look-ahead, solver); the run stops if any fails ----
    print("\n" + "=" * 90 + "\nTESTS")
    run_tests(meta, cfg, n, args.test_frac, i0=i0_arg)

    # ---- step 3: plan the yearly walk-forward refits, then train (or load) the ensembles ----
    refits, i0, test_end = build_schedule(n, cfg, args.test_frac, max_refits=max_refits, i0=i0_arg)
    print("\n" + "=" * 90)
    if not args.skip_train:
        print("TRAINING  preset=%s  M=%d  max_epochs=%d  stride=%d  lr=%g  refits=%d  workers=%d"
              % (args.preset, cfg["M"], tc["max_epochs"], tc["stride"], tc["lr"], len(refits), args.workers))
        models, info = run_training(data, cfg, tc, refits, args.model_dir, args.workers)
        config = {"dims_cfg": cfg, "train_cfg": tc, "preset": args.preset, "n_rows": n, "n_dropped_warmup": data["n_dropped"],
                  "date_range": [dates[0], dates[-1]], "first_test_row": i0, "test_end_row": test_end,
                  "refits": [dict(rf, train_end_date=dates[rf["train_end"] - 1], decision_dates=[dates[d] for d in rf["decisions"]],
                                  anchor=info["anchors"][rf["k"]], anchor_es=info["anchors_es"][rf["k"]],
                                  epochs_per_member=info["epochs"][rf["k"]], val_best_per_member=info["val_best"][rf["k"]],
                                  val_curve_summary=[{"len": len(c), "first": c[0] if c else None, "best": max(c) if c else None,
                                                      "last": c[-1] if c else None} for c in info["val_curves"][rf["k"]]])
                             for rf in refits]}
        save_model(args.model_dir, models, config)
        print("saved model -> %s (refit_<k>.npz x %d + config.json)" % (args.model_dir, len(refits)))
    else:
        print("SKIP-TRAIN: reloading %s" % args.model_dir)
        models, config = load_model(args.model_dir)
        assert config["n_rows"] == n and config["date_range"] == [dates[0], dates[-1]], "saved model was trained on different data"
        cfg = config["dims_cfg"]
        refits = [{k: rf[k] for k in ("k", "train_end", "val_start", "decisions")} for rf in config["refits"]]
        i0, test_end = config["first_test_row"], config["test_end_row"]

    # ---- backtest: Ours vs MPT vs equal weight ----
    # All three strategies rebalance on the same dates; they differ only in how the weights are chosen.
    print("\n" + "=" * 90 + "\nBACKTEST  (beta=%.3g, test rows %d..%d: %s .. %s)" % (args.beta, i0, test_end - 1, dates[i0], dates[test_end - 1]))
    decs, W_ours, ks = our_weights(data, cfg, models, refits, args.beta)
    assert (W_ours >= 0).all() and np.abs(W_ours.sum(1) - 1).max() < 1e-12
    W_mpt = np.array([mpt_weights(R, d) for d in decs])
    W_ew = np.tile(ew_weights(cfg["N"]), (len(decs), 1))
    sims = {nm: simulate(R, decs, W, test_end) for nm, W in (("Ours", W_ours), ("MPT", W_mpt), ("EW", W_ew))}
    rows_t = sims["Ours"]["rows"]
    assert np.array_equal(rows_t, np.arange(decs[0] + 1, test_end)), "holding rows must tile the test period"
    for s in sims.values():
        assert np.array_equal(s["rows"], rows_t)
    assets = data["assets"]

    # ---- step 4: performance statistics (the paper's Table 4), gross and net of 10 bps trading costs ----
    names = ["Tot. ret.", "Mean ret.", "Volatility", "Sharpe", "Min", "Max", "MaxDD"]
    mets = {(kind, nm): perf_metrics(sims[nm][kind]) for kind in ("gross", "net") for nm in sims}
    h4 = ["G-Ours", "G-MPT", "G-EW", "N-Ours", "N-MPT", "N-EW"]
    t4 = [(r, [mets[(kind, nm)][r] for kind in ("gross", "net") for nm in ("Ours", "MPT", "EW")]) for r in names]
    txt4 = fmt_table("Table 4: backtest results with two assets (G = gross, N = net of 10 bps; Sharpe rf=0)", h4, t4)
    print(txt4)
    turn = {nm: float(sims[nm]["turnover"].mean()) for nm in sims}
    print("\nmean turnover per rebalance (sum|dw|): " + ", ".join("%s %.3f" % (k, v) for k, v in turn.items()))
    write_csv(os.path.join(args.out_dir, "table4_backtest.csv"), ["Metric"] + h4, [[r] + v for r, v in t4])

    # ---- step 5: save the weights at every rebalance date and draw Figures 4 and 5 ----
    labels = [dates[d] for d in decs]
    for nm, W in (("ours", W_ours), ("mpt", W_mpt)):
        write_csv(os.path.join(args.out_dir, "weights_%s.csv" % nm), ["rebalance_date"] + assets,
                  [[l] + w.tolist() for l, w in zip(labels, W)])
    fig45_weights(W_ours, W_mpt, labels, assets, args.out_dir)
    print("\nfiles in %s:" % args.out_dir)
    for f in sorted(os.listdir(args.out_dir)):
        print("  ", f)
    print("total time %.1fs" % (time.time() - t_start))


if __name__ == "__main__":
    main()
