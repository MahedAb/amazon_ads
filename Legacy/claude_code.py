"""
Bayesian AdComB: Keyword-Level Bayesian Online Bid Optimization
Based on: "Keyword-Level Bayesian Online Bid Optimization for Sponsored Search Advertising"
Majima et al. (2024), Operations Research Forum 5:45

Algorithm overview:
  - Update subroutine:  Bayesian network + variational inference (NumPyro)
  - Explore subroutine: Percentile (PT) or Thompson Sampling (TS) bandit
  - Optimize subroutine: Integer programming (PuLP / CBC solver)

Dependencies:
    pip install numpyro jax pulp numpy scipy
"""

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.special import expit
from typing import Literal
import warnings
warnings.filterwarnings("ignore")

# ── optional heavy deps ────────────────────────────────────────────────────────
try:
    import numpyro
    import numpyro.distributions as dist
    from numpyro.infer import SVI, Trace_ELBO, autoguide
    from numpyro.infer import Predictive
    import jax
    import jax.numpy as jnp
    HAS_NUMPYRO = True
except ImportError:
    HAS_NUMPYRO = False
    print("[WARNING] NumPyro not found – falling back to analytic/Monte-Carlo approximation.")

try:
    import pulp
    HAS_PULP = True
except ImportError:
    HAS_PULP = False
    print("[WARNING] PuLP not found – falling back to greedy knapsack solver.")


# ══════════════════════════════════════════════════════════════════════════════
#  1.  PROBABILISTIC MODEL  (Likelihood function 3 + Prior B from the paper)
# ══════════════════════════════════════════════════════════════════════════════

class BayesianKeywordModel:
    """
    Bayesian network for a single keyword (likelihood function 3 in the paper).

    Generative process
    ------------------
    volume  ~ N(mu_vol, sigma_vol^2)          # latent search volume
    imp     ~ N(b^2/(b^2+c^2) * volume, sig_imp^2)   # impressions
    click   ~ Binomial(imp, CTR)
    cv      ~ Binomial(click, CVR)
    cost    ~ N((alpha*b + beta) * click, sig_cost^2)

    Parameters learned via stochastic variational inference (NumPyro).
    When NumPyro is unavailable a simple moment-matching fallback is used.
    """

    def __init__(self, prior: Literal["A", "B"] = "B", C: float = 3.0):
        self.prior_type = prior
        self.C = C
        # Variational posterior parameters (means); initialised to broad values
        self.params = {
            "mu_vol":    1000.0,
            "sigma_vol": 300.0,
            "sigma_imp": 50.0,
            "c":         1.0,
            "CTR":       0.03,
            "CVR":       0.05,
            "alpha":     1.0,
            "beta_cost": 0.0,
            "sigma_cost": 5.0,
        }
        self._history = []   # list of dicts: {bid, imp, click, cv, cost}
        self._fitted  = False

    # ------------------------------------------------------------------
    def update(self, bid: float, imp: int, click: int, cv: int, cost: float):
        """Add one round of observations and refit the model."""
        self._history.append(dict(bid=bid, imp=imp, click=click, cv=cv, cost=cost))
        if HAS_NUMPYRO and len(self._history) >= 2:
            self._fit_svi()
        else:
            self._fit_moment_matching()
        self._fitted = True

    # ------------------------------------------------------------------
    def _fit_moment_matching(self):
        """Simple moment-matching fallback (no NumPyro required)."""
        if not self._history:
            return
        bids   = np.array([h["bid"]   for h in self._history])
        imps   = np.array([h["imp"]   for h in self._history], dtype=float)
        clicks = np.array([h["click"] for h in self._history], dtype=float)
        cvs    = np.array([h["cv"]    for h in self._history], dtype=float)
        costs  = np.array([h["cost"]  for h in self._history], dtype=float)

        # CTR / CVR via beta posterior (Beta(1,1) prior → add 1 pseudo-count)
        total_imp   = imps.sum()   + 2
        total_click = clicks.sum() + 1
        total_cv    = cvs.sum()    + 1
        self.params["CTR"] = total_click / total_imp
        self.params["CVR"] = total_cv    / total_click

        # alpha (cost-per-click ≈ alpha*b + beta_cost)
        safe_clicks = np.maximum(clicks, 1e-6)
        cpc = costs / safe_clicks          # cost per click
        if len(bids) >= 2:
            A = np.column_stack([bids, np.ones_like(bids)])
            try:
                coef, _, _, _ = np.linalg.lstsq(A, cpc, rcond=None)
                self.params["alpha"]     = float(coef[0])
                self.params["beta_cost"] = float(coef[1])
            except Exception:
                pass

        # volume / c from impression ratios
        ratio = imps / (np.maximum(imps, 1))  # imp / volume ≈ b^2/(b^2+c^2)
        imp_mean = imps.mean()
        self.params["mu_vol"]    = max(imp_mean * 1.5, 1.0)
        self.params["sigma_vol"] = max(imps.std() * 1.5, 1.0)
        self.params["sigma_imp"] = max(imps.std(), 1.0)
        self.params["sigma_cost"]= max(costs.std(), 0.1)

    # ------------------------------------------------------------------
    def _fit_svi(self):
        """Fit via stochastic variational inference using NumPyro."""
        history = self._history

        def model(bids, imps, clicks, cvs, costs):
            n = len(bids)
            mu_vol    = numpyro.sample("mu_vol",    dist.HalfNormal(1e3))
            sigma_vol = numpyro.sample("sigma_vol", dist.HalfNormal(1e3))
            sigma_imp = numpyro.sample("sigma_imp", dist.HalfNormal(1e3))
            c_param   = numpyro.sample("c_param",   dist.HalfNormal(1e3))
            CTR       = numpyro.sample("CTR",       dist.Beta(1., 1.))
            CVR       = numpyro.sample("CVR",       dist.Beta(1., 1.))
            alpha     = numpyro.sample("alpha",     dist.Normal(0., 1e3))
            beta_c    = numpyro.sample("beta_c",    dist.Normal(0., 1e3))
            sigma_cost= numpyro.sample("sigma_cost",dist.HalfNormal(1e3))

            with numpyro.plate("obs", n):
                volume = numpyro.sample("volume",
                    dist.Normal(mu_vol, sigma_vol).expand([n]), obs=None)
                imp_mu = (bids**2 / (bids**2 + c_param**2)) * volume
                numpyro.sample("imp",  dist.Normal(imp_mu, sigma_imp), obs=imps)
                # clicks ~ Binomial(imp, CTR) – approximate with Normal for SVI
                numpyro.sample("click",
                    dist.Normal(imps * CTR, jnp.sqrt(imps * CTR * (1-CTR) + 1e-6)),
                    obs=clicks)
                numpyro.sample("cv",
                    dist.Normal(clicks * CVR, jnp.sqrt(clicks * CVR * (1-CVR) + 1e-6)),
                    obs=cvs)
                cost_mu = (alpha * bids + beta_c) * clicks
                numpyro.sample("cost", dist.Normal(cost_mu, sigma_cost), obs=costs)

        bids   = jnp.array([h["bid"]   for h in history])
        imps   = jnp.array([h["imp"]   for h in history], dtype=float)
        clicks = jnp.array([h["click"] for h in history], dtype=float)
        cvs    = jnp.array([h["cv"]    for h in history], dtype=float)
        costs  = jnp.array([h["cost"]  for h in history], dtype=float)

        guide    = autoguide.AutoNormal(model)
        optimizer = numpyro.optim.Adam(step_size=0.001)
        svi      = SVI(model, guide, optimizer, loss=Trace_ELBO())
        svi_result = svi.run(jax.random.PRNGKey(0), 5000,
                             bids, imps, clicks, cvs, costs, progress_bar=False)
        params = svi_result.params
        # Extract posterior means
        for key, internal in [("mu_vol","mu_vol"), ("sigma_vol","sigma_vol"),
                               ("sigma_imp","sigma_imp"), ("c","c_param"),
                               ("CTR","CTR"), ("CVR","CVR"),
                               ("alpha","alpha"), ("beta_cost","beta_c"),
                               ("sigma_cost","sigma_cost")]:
            loc_key = f"AutoNormal.{internal}_loc"
            if loc_key in params:
                self.params[key] = float(params[loc_key])

    # ------------------------------------------------------------------
    def sample_metrics(self, bid: float, n_samples: int = 10_000):
        """
        Draw Monte-Carlo samples of (conversions, cost) at a given bid price.
        Returns arrays of shape (n_samples,).
        """
        p = self.params
        b = bid

        # Search volume
        vol = np.random.normal(p["mu_vol"], p["sigma_vol"] + 1e-6, n_samples)
        vol = np.maximum(vol, 0)

        # Impressions
        win_rate = b**2 / (b**2 + p["c"]**2 + 1e-9)
        imp_mu   = win_rate * vol
        imp      = np.random.normal(imp_mu, p["sigma_imp"] + 1e-6, n_samples)
        imp      = np.maximum(np.round(imp), 0).astype(int)

        # Clicks
        CTR    = np.clip(p["CTR"], 1e-6, 1 - 1e-6)
        clicks = np.random.binomial(imp, CTR)

        # Conversions
        CVR = np.clip(p["CVR"], 1e-6, 1 - 1e-6)
        cvs = np.random.binomial(clicks, CVR)

        # Cost
        cost_mu = (p["alpha"] * b + p["beta_cost"]) * clicks
        cost    = np.random.normal(cost_mu, p["sigma_cost"] + 1e-6, n_samples)
        cost    = np.maximum(cost, 0)

        return cvs.astype(float), cost

    # ------------------------------------------------------------------
    def predict(self, bid: float, q_cv: int = 70, q_cost: int = 60,
                n_samples: int = 10_000):
        """
        Return (cv_estimate, cost_estimate) as percentile values.
        Used by Bayesian AdComB-PT.
        """
        cvs, costs = self.sample_metrics(bid, n_samples)
        return float(np.percentile(cvs, q_cv)), float(np.percentile(costs, q_cost))

    def sample_single(self, bid: float, n_samples: int = 10_000):
        """
        Return one random draw (Thompson sampling).
        Used by Bayesian AdComB-TS.
        """
        cvs, costs = self.sample_metrics(bid, n_samples)
        idx = np.random.randint(n_samples)
        return float(cvs[idx]), float(costs[idx])


# ══════════════════════════════════════════════════════════════════════════════
#  2.  INTEGER PROGRAMMING OPTIMISER
# ══════════════════════════════════════════════════════════════════════════════

def solve_ip(cv_hat: np.ndarray, cost_hat: np.ndarray,
             budget_per_round: float) -> np.ndarray:
    """
    Solve optimization problem (12) from the paper.

    Parameters
    ----------
    cv_hat   : shape (N, |B|)  – estimated conversions for each keyword × bid
    cost_hat : shape (N, |B|)  – estimated cost      for each keyword × bid
    budget_per_round : scalar

    Returns
    -------
    selected_idx : shape (N,)  – index into bid_set for each keyword
    """
    N, B = cv_hat.shape

    if HAS_PULP:
        prob = pulp.LpProblem("BidOptimization", pulp.LpMaximize)
        z = [[pulp.LpVariable(f"z_{i}_{j}", cat="Binary")
              for j in range(B)] for i in range(N)]

        # Objective: maximise total conversions
        prob += pulp.lpSum(cv_hat[i, j] * z[i][j]
                           for i in range(N) for j in range(B))

        # Budget constraint
        prob += (pulp.lpSum(cost_hat[i, j] * z[i][j]
                            for i in range(N) for j in range(B))
                 <= budget_per_round)

        # Each keyword gets exactly one bid
        for i in range(N):
            prob += pulp.lpSum(z[i][j] for j in range(B)) == 1

        prob.solve(pulp.PULP_CBC_CMD(msg=0))

        selected_idx = np.zeros(N, dtype=int)
        for i in range(N):
            for j in range(B):
                if pulp.value(z[i][j]) and pulp.value(z[i][j]) > 0.5:
                    selected_idx[i] = j
        return selected_idx

    else:
        # Greedy knapsack fallback
        # efficiency = cv / cost for each (keyword, bid) pair
        efficiency = np.where(cost_hat > 1e-9,
                              cv_hat / (cost_hat + 1e-9),
                              0.0)
        selected_idx = np.zeros(N, dtype=int)
        remaining    = budget_per_round

        # Sort keywords by best possible efficiency
        best_eff = efficiency.max(axis=1)
        order    = np.argsort(-best_eff)

        for i in order:
            # Pick best bid that fits remaining budget
            for j in np.argsort(-efficiency[i]):
                if cost_hat[i, j] <= remaining:
                    selected_idx[i] = j
                    remaining -= cost_hat[i, j]
                    break
        return selected_idx


# ══════════════════════════════════════════════════════════════════════════════
#  3.  MAIN ALGORITHM: Bayesian AdComB
# ══════════════════════════════════════════════════════════════════════════════

class BayesianAdComB:
    """
    Full Bayesian AdComB algorithm.

    Parameters
    ----------
    bid_set     : array of candidate bid prices (shared across keywords)
    total_budget: B  in the paper
    total_rounds: T  in the paper
    mode        : "PT" (percentile) or "TS" (Thompson sampling)
    q_cv        : percentile for conversion estimate (default 70)
    q_cost      : percentile for cost estimate       (default 60)
    n_samples   : Monte-Carlo samples per prediction
    prior       : "A" or "B"
    C           : hyperparameter for prior B
    """

    def __init__(self,
                 bid_set: np.ndarray,
                 total_budget: float,
                 total_rounds: int,
                 n_keywords: int,
                 mode: Literal["PT", "TS", "MEAN"] = "PT",
                 q_cv: int = 70,
                 q_cost: int = 60,
                 n_samples: int = 10_000,
                 prior: Literal["A", "B"] = "B",
                 C: float = 3.0):

        self.bid_set       = np.sort(bid_set)
        self.B_total       = total_budget
        self.T             = total_rounds
        self.N             = n_keywords
        self.mode          = mode
        self.q_cv          = q_cv
        self.q_cost        = q_cost
        self.n_samples     = n_samples

        # One model per keyword
        self.models = [BayesianKeywordModel(prior=prior, C=C)
                       for _ in range(n_keywords)]

        self.B_remaining = total_budget
        self.round       = 0

    # ------------------------------------------------------------------
    def decide(self) -> np.ndarray:
        """
        Run one round: exploration + optimization.
        Returns selected bid prices for each keyword (shape N,).
        """
        if self.B_remaining <= 0:
            return np.full(self.N, self.bid_set[0])

        rounds_left         = self.T - self.round + 1
        budget_this_round   = self.B_remaining / rounds_left

        n_bids = len(self.bid_set)
        cv_hat   = np.zeros((self.N, n_bids))
        cost_hat = np.zeros((self.N, n_bids))

        for i, model in enumerate(self.models):
            for j, b in enumerate(self.bid_set):
                if not model._fitted:
                    # No data yet → use neutral estimate
                    cv_hat[i, j]   = 0.0
                    cost_hat[i, j] = b * 0.5
                    continue

                if self.mode == "PT":
                    cv_hat[i, j], cost_hat[i, j] = model.predict(
                        b, q_cv=self.q_cv, q_cost=self.q_cost,
                        n_samples=self.n_samples)
                elif self.mode == "TS":
                    cv_hat[i, j], cost_hat[i, j] = model.sample_single(
                        b, n_samples=self.n_samples)
                else:  # MEAN
                    cvs, costs = model.sample_metrics(b, self.n_samples)
                    cv_hat[i, j]   = cvs.mean()
                    cost_hat[i, j] = costs.mean()

        selected_idx = solve_ip(cv_hat, cost_hat, budget_this_round)
        return self.bid_set[selected_idx]

    # ------------------------------------------------------------------
    def observe(self, bids: np.ndarray,
                imps: np.ndarray, clicks: np.ndarray,
                cvs: np.ndarray, costs: np.ndarray):
        """
        Feed back observed metrics and update all keyword models.

        Parameters (all shape N,)
        ----------
        bids   : bid prices used this round
        imps   : impressions observed
        clicks : clicks observed
        cvs    : conversions observed
        costs  : ad costs incurred
        """
        for i in range(self.N):
            self.models[i].update(
                bid=float(bids[i]),
                imp=int(imps[i]),
                click=int(clicks[i]),
                cv=int(cvs[i]),
                cost=float(costs[i])
            )
        self.B_remaining -= float(costs.sum())
        self.round       += 1


# ══════════════════════════════════════════════════════════════════════════════
#  4.  SIMPLE SIMULATOR  (for testing without real data)
# ══════════════════════════════════════════════════════════════════════════════

class SponsoredSearchSimulator:
    """
    Toy simulator matching the paper's setup.
    Each keyword has fixed latent parameters; the algorithm must learn them.
    """

    def __init__(self, n_keywords: int = 10, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.N = n_keywords
        # True latent params per keyword
        self.mu_vol    = rng.uniform(500,  2000, n_keywords)
        self.c         = rng.uniform(0.5,  3.0,  n_keywords)
        self.CTR       = rng.uniform(0.01, 0.08, n_keywords)
        self.CVR       = rng.uniform(0.02, 0.15, n_keywords)
        self.alpha     = rng.uniform(0.5,  2.0,  n_keywords)
        self.beta_cost = rng.uniform(0.0,  0.5,  n_keywords)

    def step(self, bids: np.ndarray):
        """Simulate one round given bid prices. Returns (imp, click, cv, cost)."""
        imps   = np.zeros(self.N, dtype=int)
        clicks = np.zeros(self.N, dtype=int)
        cvs    = np.zeros(self.N, dtype=int)
        costs  = np.zeros(self.N)

        for i in range(self.N):
            b = bids[i]
            vol      = max(np.random.normal(self.mu_vol[i], self.mu_vol[i] * 0.1), 0)
            win_rate = b**2 / (b**2 + self.c[i]**2 + 1e-9)
            imp      = max(int(np.random.normal(win_rate * vol, vol * 0.05)), 0)
            click    = np.random.binomial(imp,   self.CTR[i])
            cv       = np.random.binomial(click, self.CVR[i])
            cost     = max(np.random.normal(
                            (self.alpha[i] * b + self.beta_cost[i]) * click,
                            click * 0.1 + 0.1), 0)
            imps[i], clicks[i], cvs[i], costs[i] = imp, click, cv, cost

        return imps, clicks, cvs, costs


# ══════════════════════════════════════════════════════════════════════════════
#  5.  DEMO / ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def run_demo():
    print("=" * 60)
    print("Bayesian AdComB – Demo Simulation")
    print("=" * 60)

    N_KEYWORDS   = 10
    T_ROUNDS     = 30
    BID_SET      = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0])
    TOTAL_BUDGET = 5000.0

    sim = SponsoredSearchSimulator(n_keywords=N_KEYWORDS, seed=0)

    # --- Warm-up: 5 rounds of random bidding (accumulated logs) ---
    print("\n[Phase 1] Warm-up with random bids (5 rounds)...")
    agent = BayesianAdComB(
        bid_set=BID_SET,
        total_budget=TOTAL_BUDGET,
        total_rounds=T_ROUNDS,
        n_keywords=N_KEYWORDS,
        mode="PT",
        q_cv=70,
        q_cost=60,
        n_samples=5_000,
    )

    for t in range(5):
        random_bids = np.random.choice(BID_SET, size=N_KEYWORDS)
        imps, clicks, cvs, costs = sim.step(random_bids)
        agent.observe(random_bids, imps, clicks, cvs, costs)
        print(f"  Round {t+1:2d} | bids (mean)={random_bids.mean():.2f} "
              f"| cvs={cvs.sum():3d} | cost={costs.sum():.1f}")

    # --- Main optimization loop ---
    print(f"\n[Phase 2] Bayesian AdComB-PT optimization ({T_ROUNDS - 5} rounds)...")
    total_cvs  = 0
    total_cost = 0.0

    # Baselines for comparison
    random_cvs  = 0
    random_cost = 0.0

    for t in range(5, T_ROUNDS):
        # Proposed method
        bids = agent.decide()
        imps, clicks, cvs, costs = sim.step(bids)
        agent.observe(bids, imps, clicks, cvs, costs)
        total_cvs  += cvs.sum()
        total_cost += costs.sum()

        # Random baseline (same simulator state)
        r_bids = np.random.choice(BID_SET, size=N_KEYWORDS)
        _, _, r_cvs, r_costs = sim.step(r_bids)
        random_cvs  += r_cvs.sum()
        random_cost += r_costs.sum()

        if (t + 1) % 5 == 0 or t == T_ROUNDS - 1:
            print(f"  Round {t+1:2d} | bids (mean)={bids.mean():.2f} "
                  f"| cvs={cvs.sum():3d} | budget_left={agent.B_remaining:.0f}")

    print("\n" + "=" * 60)
    print(f"{'Metric':<25} {'AdComB-PT':>12} {'Random':>12}")
    print("-" * 60)
    print(f"{'Total conversions':<25} {total_cvs:>12d} {random_cvs:>12d}")
    print(f"{'Total cost':<25} {total_cost:>12.1f} {random_cost:>12.1f}")
    if random_cvs > 0:
        uplift = (total_cvs - random_cvs) / random_cvs * 100
        print(f"{'Uplift vs Random (%)':<25} {uplift:>11.1f}%")
    print("=" * 60)
    print("\nDone.")


if __name__ == "__main__":
    run_demo()