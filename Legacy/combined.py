# ============================================================
# Hybrid Bayesian AdComB (Production-Oriented)
# ============================================================

import numpy as np
from dataclasses import dataclass
from typing import List, Literal
from scipy.optimize import curve_fit
from ortools.linear_solver import pywraplp


# ============================================================
# Utility: Impression Curve
# ============================================================

def impression_curve(b, V, c):
    return V * (b**2 / (b**2 + c**2 + 1e-9))


# ============================================================
# Keyword State
# ============================================================

@dataclass
class KeywordState:
    name: str
    bid_grid: np.ndarray
    
    # Historical logs
    bids: List[float]
    impressions: List[int]
    clicks: List[int]
    conversions: List[int]
    costs: List[float]
    
    # Offline learned parameters
    V: float = 1000.0
    c: float = 1.0
    
    # CPC model
    alpha: float = 1.0
    beta_cost: float = 0.0
    
    # Beta posteriors
    a_ctr: float = 1.0
    b_ctr: float = 1.0
    a_cvr: float = 1.0
    b_cvr: float = 1.0
    
    # --------------------------------------------------------
    # Offline Curve Fit
    # --------------------------------------------------------
    
    def fit_impression_curve(self):
        if len(self.bids) < 3:
            return
        
        try:
            popt, _ = curve_fit(
                impression_curve,
                np.array(self.bids),
                np.array(self.impressions),
                bounds=(0, np.inf),
                maxfev=5000
            )
            self.V, self.c = popt
        except:
            pass
    
    # --------------------------------------------------------
    # CPC Linear Fit
    # --------------------------------------------------------
    
    def fit_cpc_model(self):
        if len(self.bids) < 2:
            return
        
        bids = np.array(self.bids)
        clicks = np.array(self.clicks)
        costs = np.array(self.costs)
        
        valid = clicks > 0
        if valid.sum() < 2:
            return
        
        cpc = costs[valid] / clicks[valid]
        X = np.column_stack([bids[valid], np.ones(valid.sum())])
        
        try:
            coef, _, _, _ = np.linalg.lstsq(X, cpc, rcond=None)
            self.alpha, self.beta_cost = coef
        except:
            pass
    
    # --------------------------------------------------------
    # Bayesian Updates
    # --------------------------------------------------------
    
    def update_posteriors(self):
        total_imp = sum(self.impressions)
        total_click = sum(self.clicks)
        total_conv = sum(self.conversions)
        
        self.a_ctr = 1 + total_click
        self.b_ctr = 1 + total_imp - total_click
        
        self.a_cvr = 1 + total_conv
        self.b_cvr = 1 + total_click - total_conv
    
    # --------------------------------------------------------
    # Thompson Sampling Prediction
    # --------------------------------------------------------
    
    def predict(self, bid, mode="TS", q_cv=70, q_cost=60):
        
        imp = impression_curve(bid, self.V, self.c)
        
        if mode == "TS":
            ctr = np.random.beta(self.a_ctr, self.b_ctr)
            cvr = np.random.beta(self.a_cvr, self.b_cvr)
            
            clicks = imp * ctr
            conversions = clicks * cvr
            
            cpc = self.alpha * bid + self.beta_cost
            cost = clicks * cpc
            
            return conversions, max(cost, 0)
        
        else:  # Percentile mode
            
            ctr_samples = np.random.beta(self.a_ctr, self.b_ctr, 2000)
            cvr_samples = np.random.beta(self.a_cvr, self.b_cvr, 2000)
            
            clicks = imp * ctr_samples
            conversions = clicks * cvr_samples
            
            cpc = self.alpha * bid + self.beta_cost
            cost = clicks * cpc
            
            return (
                np.percentile(conversions, q_cv),
                np.percentile(cost, q_cost)
            )


# ============================================================
# Integer Programming Solver
# ============================================================

class BidOptimizer:
    
    def solve(self, keywords: List[KeywordState], daily_budget):
        
        solver = pywraplp.Solver.CreateSolver("SCIP")
        variables = {}
        
        for kw in keywords:
            variables[kw.name] = {}
            for bid in kw.bid_grid:
                variables[kw.name][bid] = solver.BoolVar(f"{kw.name}_{bid}")
        
        # One bid per keyword
        for kw in keywords:
            solver.Add(sum(variables[kw.name][b] for b in kw.bid_grid) == 1)
        
        # Budget constraint
        solver.Add(
            sum(
                variables[kw.name][b] *
                kw.predict(b)[1]
                for kw in keywords
                for b in kw.bid_grid
            ) <= daily_budget
        )
        
        # Objective
        solver.Maximize(
            sum(
                variables[kw.name][b] *
                kw.predict(b)[0]
                for kw in keywords
                for b in kw.bid_grid
            )
        )
        
        solver.Solve()
        
        selected = {}
        for kw in keywords:
            for b in kw.bid_grid:
                if variables[kw.name][b].solution_value() > 0.5:
                    selected[kw.name] = b
        
        return selected


# ============================================================
# Controller
# ============================================================

class HybridAdComB:
    
    def __init__(self, keywords, total_budget, total_days,
                 mode="TS"):
        
        self.keywords = keywords
        self.total_budget = total_budget
        self.remaining_budget = total_budget
        self.total_days = total_days
        self.day = 1
        self.mode = mode
        self.optimizer = BidOptimizer()
    
    def daily_budget(self):
        days_left = self.total_days - self.day + 1
        return self.remaining_budget / days_left
    
    def run_day(self):
        
        for kw in self.keywords:
            kw.fit_impression_curve()
            kw.fit_cpc_model()
            kw.update_posteriors()
        
        budget = self.daily_budget()
        
        bids = self.optimizer.solve(self.keywords, budget)
        
        return bids