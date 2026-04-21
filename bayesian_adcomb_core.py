# ==============================
# Bayesian AdComB — Merged Implementation
# ==============================
#
# Combines:
#   - Clean architecture & OR-Tools IP solver from the prototype
#   - Full Bayesian network (likelihood function 3) from the paper
#   - Proper online observe() feedback loop
#
# Paper: "Keyword-Level Bayesian Online Bid Optimization for
#          Sponsored Search Advertising", Majima et al. (2024)
#
# Dependencies:
#   pip install ortools numpy scipy
#
# Optional (for full SVI):
#   pip install numpyro jax
# ==============================

import numpy as np
from dataclasses import dataclass, field
from typing import List, Literal

try:
    from ortools.linear_solver import pywraplp
    HAS_ORTOOLS = True
except ImportError:
    HAS_ORTOOLS = False
    print("[WARNING] OR-Tools not found – falling back to greedy knapsack solver.")

try:
    import numpyro
    import numpyro.distributions as dist
    from numpyro.infer import SVI, Trace_ELBO, autoguide
    import jax
    import jax.numpy as jnp
    HAS_NUMPYRO = True
except ImportError:
    HAS_NUMPYRO = False
    print("[WARNING] NumPyro not found – using moment-matching approximation.")


# ==============================
# Keyword State
# ==============================

@dataclass
class KeywordState:
    """
    Holds both the observation history and the fitted Bayesian network
    parameters for a single keyword.

    Bayesian network (likelihood function 3 from the paper):
        volume  ~ N(mu_vol, sigma_vol²)               # latent search volume
        imp     ~ N(b²/(b²+c²) · volume, sigma_imp²)  # impressions via win-rate
        click   ~ Binomial(imp, CTR)
        cv      ~ Binomial(click, CVR)
        cost    ~ N((alpha·b + beta) · click, sigma_cost²)
    """
    name:     str
    bid_grid: List[float]

    # ── Observation history (updated via observe()) ──
    history: List[dict] = field(default_factory=list)

    # ── Beta posteriors for CTR and CVR ──
    a_ctr: float = 1.0   # Beta(a_ctr, b_ctr) → CTR
    b_ctr: float = 1.0
    a_cvr: float = 1.0   # Beta(a_cvr, b_cvr) → CVR
    b_cvr: float = 1.0

    # ── Regression parameters for impression & cost models ──
    # Impression: imp_mean = b²/(b²+c²) · mu_vol
    mu_vol:    float = 1000.0
    sigma_vol: float = 300.0
    sigma_imp: float = 50.0
    c:         float = 1.0     # competition parameter

    # Cost: cost_mean = (alpha·b + beta) · clicks
    alpha:      float = 1.0
    beta_cost:  float = 0.0
    sigma_cost: float = 5.0

    _fitted: bool = False

    # ------------------------------------------------------------------
    # Observation & model update
    # ------------------------------------------------------------------

    def observe(self, bid: float, imp: int, click: int, cv: int, cost: float):
        """
        Record one round of observations and refit the model.
        This is the Update Subroutine from Algorithm 1 of the paper.
        """
        self.history.append(dict(bid=bid, imp=imp, click=click, cv=cv, cost=cost))
        self._update_beta_posteriors(imp, click, cv)
        if HAS_NUMPYRO and len(self.history) >= 3:
            self._fit_svi()
        else:
            self._fit_moment_matching()
        self._fitted = True

    def _update_beta_posteriors(self, imp: int, click: int, cv: int):
        """Conjugate Beta update for CTR and CVR."""
        self.a_ctr += click
        self.b_ctr += max(imp - click, 0)
        self.a_cvr += cv
        self.b_cvr += max(click - cv, 0)

    def _fit_moment_matching(self):
        """
        Lightweight parameter estimation when NumPyro is unavailable.
        Uses least-squares regression on the observation history.
        """
        if len(self.history) < 2:
            return

        bids   = np.array([h["bid"]   for h in self.history])
        imps   = np.array([h["imp"]   for h in self.history], dtype=float)
        clicks = np.array([h["click"] for h in self.history], dtype=float)
        costs  = np.array([h["cost"]  for h in self.history], dtype=float)

        # Impression model: fit mu_vol and c via win-rate ratios
        self.mu_vol    = max(imps.mean() * 1.5, 1.0)
        self.sigma_vol = max(imps.std() * 1.5,  1.0)
        self.sigma_imp = max(imps.std(),         1.0)

        # Cost model: fit alpha, beta via linear regression on cost-per-click
        safe_clicks = np.maximum(clicks, 1e-6)
        cpc = costs / safe_clicks
        if len(bids) >= 2:
            A = np.column_stack([bids, np.ones_like(bids)])
            try:
                coef, _, _, _ = np.linalg.lstsq(A, cpc, rcond=None)
                self.alpha     = float(coef[0])
                self.beta_cost = float(coef[1])
            except Exception:
                pass
        self.sigma_cost = max(costs.std(), 0.1)

    def _fit_svi(self):
        """
        Full stochastic variational inference via NumPyro.
        Approximates the posterior over all latent parameters.
        """
        h = self.history
        bids   = jnp.array([x["bid"]   for x in h])
        imps   = jnp.array([x["imp"]   for x in h], dtype=float)
        clicks = jnp.array([x["click"] for x in h], dtype=float)
        cvs    = jnp.array([x["cv"]    for x in h], dtype=float)
        costs  = jnp.array([x["cost"]  for x in h], dtype=float)

        def model(bids, imps, clicks, cvs, costs):
            n = len(bids)
            mu_vol    = numpyro.sample("mu_vol",    dist.HalfNormal(1e3))
            sigma_vol = numpyro.sample("sigma_vol", dist.HalfNormal(1e3))
            sigma_imp = numpyro.sample("sigma_imp", dist.HalfNormal(1e3))
            c_p       = numpyro.sample("c_p",       dist.HalfNormal(1e3))
            alpha     = numpyro.sample("alpha",     dist.Normal(0., 1e3))
            beta_c    = numpyro.sample("beta_c",    dist.Normal(0., 1e3))
            sigma_cost= numpyro.sample("sigma_cost",dist.HalfNormal(1e3))

            with numpyro.plate("obs", n):
                imp_mu = (bids**2 / (bids**2 + c_p**2)) * mu_vol
                numpyro.sample("imp",
                    dist.Normal(imp_mu, sigma_imp), obs=imps)
                numpyro.sample("click",
                    dist.Normal(imps * (clicks / jnp.maximum(imps, 1)),
                                jnp.sqrt(imps * 0.03 * 0.97 + 1e-6)), obs=clicks)
                cost_mu = (alpha * bids + beta_c) * clicks
                numpyro.sample("cost",
                    dist.Normal(cost_mu, sigma_cost), obs=costs)

        guide  = autoguide.AutoNormal(model)
        opt    = numpyro.optim.Adam(step_size=0.001)
        svi    = SVI(model, guide, opt, loss=Trace_ELBO())
        result = svi.run(jax.random.PRNGKey(0), 3000,
                         bids, imps, clicks, cvs, costs, progress_bar=False)
        p = result.params
        for attr, key in [("mu_vol","mu_vol"), ("sigma_vol","sigma_vol"),
                          ("sigma_imp","sigma_imp"), ("c","c_p"),
                          ("alpha","alpha"), ("beta_cost","beta_c"),
                          ("sigma_cost","sigma_cost")]:
            loc = f"AutoNormal.{key}_loc"
            if loc in p:
                setattr(self, attr, float(p[loc]))

    # ------------------------------------------------------------------
    # Sampling (Exploration Subroutine)
    # ------------------------------------------------------------------

    def sample_metrics(self, bid: float, n_samples: int = 10_000):
        """
        Monte-Carlo samples through the full Bayesian network.
        Returns arrays of shape (n_samples,) for conversions and cost.
        """
        # CTR and CVR from Beta posteriors
        ctr = np.random.beta(self.a_ctr, self.b_ctr, n_samples)
        cvr = np.random.beta(self.a_cvr, self.b_cvr, n_samples)

        # Impressions via win-rate model
        vol     = np.random.normal(self.mu_vol, self.sigma_vol + 1e-6, n_samples)
        vol     = np.maximum(vol, 0)
        win_rate = bid**2 / (bid**2 + self.c**2 + 1e-9)
        imp_mu  = win_rate * vol
        imp     = np.random.normal(imp_mu, self.sigma_imp + 1e-6, n_samples)
        imp     = np.maximum(np.round(imp), 0).astype(int)

        # Clicks and conversions
        clicks = np.random.binomial(imp,    np.clip(ctr, 1e-6, 1 - 1e-6))
        cvs    = np.random.binomial(clicks, np.clip(cvr, 1e-6, 1 - 1e-6))

        # Cost
        cost_mu = (self.alpha * bid + self.beta_cost) * clicks
        cost    = np.random.normal(cost_mu, self.sigma_cost + 1e-6, n_samples)
        cost    = np.maximum(cost, 0)

        return cvs.astype(float), cost

    def compute_hat_values(self, bid: float,
                           mode: Literal["PT", "TS", "MEAN"] = "PT",
                           q_cv: int = 70, q_cost: int = 60,
                           n_samples: int = 10_000):
        """
        Return (u_hat, c_hat) for a single bid price.
        This is the Exploration Subroutine from the paper.

        Modes
        -----
        PT   – Bayesian AdComB-PT:   q-th percentile of sampled distribution
        TS   – Bayesian AdComB-TS:   single Thompson sample
        MEAN – Bayesian AdComB-MEAN: posterior mean (no exploration)
        """
        if not self._fitted:
            # No data yet: neutral estimate
            return 0.0, bid * 0.5

        cvs, costs = self.sample_metrics(bid, n_samples)

        if mode == "PT":
            return float(np.percentile(cvs, q_cv)), float(np.percentile(costs, q_cost))
        elif mode == "TS":
            idx = np.random.randint(n_samples)
            return float(cvs[idx]), float(costs[idx])
        else:  # MEAN
            return float(cvs.mean()), float(costs.mean())


# ==============================
# Integer Programming Optimizer
# ==============================

class BidOptimizer:
    """
    Solves optimization problem (12) from the paper.

    max  Σ_i Σ_j  u_hat[i,j] · z[i,j]
    s.t. Σ_i Σ_j  c_hat[i,j] · z[i,j] <= daily_budget
         Σ_j z[i,j] = 1   for all i
         z[i,j] ∈ {0,1}
    """

    def solve(self, keywords: List[KeywordState],
              u_hat: dict, c_hat: dict,
              daily_budget: float) -> dict:

        if HAS_ORTOOLS:
            return self._solve_ip(keywords, u_hat, c_hat, daily_budget)
        else:
            return self._solve_greedy(keywords, u_hat, c_hat, daily_budget)

    def _solve_ip(self, keywords, u_hat, c_hat, daily_budget):
        solver = pywraplp.Solver.CreateSolver("SCIP")

        # Binary decision variables z[keyword][bid]
        z = {kw.name: {bid: solver.BoolVar(f"{kw.name}_{bid}")
                       for bid in kw.bid_grid}
             for kw in keywords}

        # One bid per keyword
        for kw in keywords:
            solver.Add(sum(z[kw.name][bid] for bid in kw.bid_grid) == 1)

        # Budget constraint
        solver.Add(
            sum(z[kw.name][bid] * c_hat[kw.name][bid]
                for kw in keywords for bid in kw.bid_grid)
            <= daily_budget
        )

        # Objective: maximise total conversions
        solver.Maximize(
            sum(z[kw.name][bid] * u_hat[kw.name][bid]
                for kw in keywords for bid in kw.bid_grid)
        )

        status = solver.Solve()
        if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
            # Fallback: minimum bid for all keywords
            return {kw.name: min(kw.bid_grid) for kw in keywords}

        return {kw.name: bid
                for kw in keywords
                for bid in kw.bid_grid
                if z[kw.name][bid].solution_value() > 0.5}

    def _solve_greedy(self, keywords, u_hat, c_hat, daily_budget):
        """Greedy efficiency-ratio knapsack fallback."""
        remaining = daily_budget
        selected  = {}

        # For each keyword, find the best affordable bid independently
        for kw in keywords:
            best_bid   = None
            best_score = -1.0
            for bid in sorted(kw.bid_grid):           # low → high cost
                cost  = c_hat[kw.name][bid]
                score = u_hat[kw.name][bid] / max(cost, 1e-9)
                if cost <= remaining and score > best_score:
                    best_bid   = bid
                    best_score = score
            if best_bid is None:                       # nothing fits: min bid
                best_bid = min(kw.bid_grid)
            else:
                remaining -= c_hat[kw.name][best_bid]
            selected[kw.name] = best_bid

        return selected


# ==============================
# Campaign Controller
# ==============================

class BayesianAdComB:
    """
    Full online Bayesian AdComB algorithm (Algorithm 1 from the paper).

    Usage
    -----
    campaign = BayesianAdComB(keywords, total_budget=5000, total_days=30)

    for day in range(30):
        bids = campaign.decide()          # Explore + Optimise
        # ... run ads, collect results ...
        campaign.observe(results)         # Update Bayesian models
    """

    def __init__(self,
                 keywords:        List[KeywordState],
                 total_budget:    float,
                 total_days:      int,
                 mode:            Literal["PT", "TS", "MEAN"] = "PT",
                 q_cv:            int   = 70,
                 q_cost:          int   = 60,
                 n_samples:       int   = 10_000):

        self.keywords         = keywords
        self.total_budget     = total_budget
        self.remaining_budget = total_budget
        self.total_days       = total_days
        self.current_day      = 1
        self.mode             = mode
        self.q_cv             = q_cv
        self.q_cost           = q_cost
        self.n_samples        = n_samples
        self.optimizer        = BidOptimizer()

    # ------------------------------------------------------------------
    def _daily_budget(self) -> float:
        days_left = max(self.total_days - self.current_day + 1, 1)
        return self.remaining_budget / days_left

    # ------------------------------------------------------------------
    def decide(self) -> dict:
        """
        Run Exploration + Optimization subroutines.
        Returns {keyword_name: selected_bid_price}.
        """
        if self.remaining_budget <= 0:
            return {kw.name: min(kw.bid_grid) for kw in self.keywords}

        # ── Exploration subroutine ──
        u_hat = {}
        c_hat = {}
        for kw in self.keywords:
            u_hat[kw.name] = {}
            c_hat[kw.name] = {}
            for bid in kw.bid_grid:
                u, c = kw.compute_hat_values(
                    bid, mode=self.mode,
                    q_cv=self.q_cv, q_cost=self.q_cost,
                    n_samples=self.n_samples)
                u_hat[kw.name][bid] = u
                c_hat[kw.name][bid] = c

        # ── Optimization subroutine ──
        selected_bids = self.optimizer.solve(
            self.keywords, u_hat, c_hat, self._daily_budget())

        return selected_bids

    # ------------------------------------------------------------------
    def observe(self, results: dict):
        """
        Feed back actual ad performance and update all keyword models.
        This is the Update Subroutine from Algorithm 1.

        Parameters
        ----------
        results : dict keyed by keyword name, each value a dict with keys:
                  bid, imp, click, cv, cost
        """
        total_cost = 0.0
        for kw in self.keywords:
            r = results.get(kw.name)
            if r is None:
                continue
            kw.observe(
                bid=float(r["bid"]),
                imp=int(r["imp"]),
                click=int(r["click"]),
                cv=int(r["cv"]),
                cost=float(r["cost"]),
            )
            total_cost += r["cost"]

        self.remaining_budget -= total_cost
        self.current_day      += 1


# ==============================
# Simple Simulator
# ==============================

class SponsoredSearchSimulator:
    """
    Toy simulator with true latent parameters per keyword.
    Feed it bid prices; get back {imp, click, cv, cost}.
    """

    def __init__(self, keywords: List[KeywordState], seed: int = 42):
        rng = np.random.default_rng(seed)
        self.true_params = {}
        for kw in keywords:
            self.true_params[kw.name] = dict(
                mu_vol    = rng.uniform(500,  2000),
                c         = rng.uniform(0.5,  3.0),
                CTR       = rng.uniform(0.01, 0.08),
                CVR       = rng.uniform(0.02, 0.15),
                alpha     = rng.uniform(0.5,  2.0),
                beta_cost = rng.uniform(0.0,  0.5),
            )

    def step(self, selected_bids: dict) -> dict:
        results = {}
        for kw_name, bid in selected_bids.items():
            p        = self.true_params[kw_name]
            vol      = max(np.random.normal(p["mu_vol"], p["mu_vol"] * 0.1), 0)
            win_rate = bid**2 / (bid**2 + p["c"]**2 + 1e-9)
            imp      = max(int(np.random.normal(win_rate * vol, vol * 0.05 + 1)), 0)
            click    = np.random.binomial(imp,   p["CTR"])
            cv       = np.random.binomial(click, p["CVR"])
            cost     = max(np.random.normal(
                           (p["alpha"] * bid + p["beta_cost"]) * click,
                           click * 0.1 + 0.1), 0)
            results[kw_name] = dict(bid=bid, imp=imp, click=click, cv=cv, cost=cost)
        return results


# ==============================
# Example Usage
# ==============================

if __name__ == "__main__":

    bid_grid = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]

    keywords = [
        KeywordState("running_shoes",    bid_grid),
        KeywordState("trail_running",     bid_grid),
        KeywordState("marathon_training", bid_grid),
    ]

    campaign = BayesianAdComB(
        keywords=keywords,
        total_budget=1000,
        total_days=30,
        mode="PT",      # "PT", "TS", or "MEAN"
        q_cv=70,
        q_cost=60,
        n_samples=5_000,
    )

    sim = SponsoredSearchSimulator(keywords, seed=0)

    print("=" * 55)
    print(f"{'Day':>4} | {'Bids':>30} | {'CVs':>4} | {'Cost':>7} | {'Budget Left':>11}")
    print("-" * 55)

    total_cvs  = 0
    total_cost = 0.0

    for day in range(30):

        # 1. Decide bids (Explore + Optimise)
        bids = campaign.decide()

        # 2. Simulate ad performance
        results = sim.step(bids)

        # 3. Observe and update models (Update subroutine)
        campaign.observe(results)

        day_cvs  = sum(r["cv"]   for r in results.values())
        day_cost = sum(r["cost"] for r in results.values())
        total_cvs  += day_cvs
        total_cost += day_cost

        bid_str = " ".join(f"{b:.1f}" for b in bids.values())
        print(f"{day+1:>4} | {bid_str:>30} | {day_cvs:>4} | "
              f"{day_cost:>7.1f} | {campaign.remaining_budget:>11.1f}")

    print("=" * 55)
    print(f"Total conversions : {total_cvs}")
    print(f"Total cost        : {total_cost:.1f}")
    print(f"Budget used       : {campaign.total_budget - campaign.remaining_budget:.1f} "
          f"/ {campaign.total_budget:.1f}")