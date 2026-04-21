# ==============================
# Bayesian AdComB Prototype
# ==============================

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict
from ortools.linear_solver import pywraplp


# ==============================
# Keyword State
# ==============================

@dataclass
class KeywordState:
    name: str
    bid_grid: List[float]
    
    impressions: int = 0
    clicks: int = 0
    conversions: int = 0
    cost: float = 0.0
    
    # Beta prior parameters
    a_ctr: float = 1.0
    b_ctr: float = 1.0
    
    a_cvr: float = 1.0
    b_cvr: float = 1.0
    
    # Saturation parameter for impressions
    saturation_k: float = 1.0
    
    def update_posteriors(self):
        self.a_ctr += self.clicks
        self.b_ctr += max(self.impressions - self.clicks, 0)
        
        self.a_cvr += self.conversions
        self.b_cvr += max(self.clicks - self.conversions, 0)
    
    def sample_ctr(self):
        return np.random.beta(self.a_ctr, self.b_ctr)
    
    def sample_cvr(self):
        return np.random.beta(self.a_cvr, self.b_cvr)
    
    def estimate_cpc(self):
        if self.clicks > 0:
            return self.cost / self.clicks
        return 0.5  # fallback estimate
    
    def impression_model(self, bid: float):
        # Saturating model
        max_impr = max(self.impressions, 100)  # prevent zero collapse
        return max_impr * (bid / (bid + self.saturation_k))


# ==============================
# Exploration Strategy
# ==============================

class ExplorationStrategy:
    
    def __init__(self, cost_percentile=50):
        self.cost_percentile = cost_percentile
    
    def compute_hat_functions(self, keywords: List[KeywordState]):
        
        u_hat = {}
        c_hat = {}
        
        for kw in keywords:
            ctr_sample = kw.sample_ctr()
            cvr_sample = kw.sample_cvr()
            cpc_estimate = kw.estimate_cpc()
            
            u_hat[kw.name] = {}
            c_hat[kw.name] = {}
            
            for bid in kw.bid_grid:
                
                impressions = kw.impression_model(bid)
                clicks = impressions * ctr_sample
                conversions = clicks * cvr_sample
                
                # Cost samples (simulate small noise)
                cost_samples = clicks * cpc_estimate * np.random.normal(1, 0.05, 50)
                
                predicted_cost = np.percentile(cost_samples, self.cost_percentile)
                
                u_hat[kw.name][bid] = conversions
                c_hat[kw.name][bid] = max(predicted_cost, 0)
        
        return u_hat, c_hat


# ==============================
# Integer Programming Optimizer
# ==============================

class BidOptimizer:
    
    def solve(self, keywords: List[KeywordState], u_hat, c_hat, daily_budget):
        
        solver = pywraplp.Solver.CreateSolver("SCIP")
        
        variables = {}
        
        # Create binary decision variables
        for kw in keywords:
            variables[kw.name] = {}
            for bid in kw.bid_grid:
                variables[kw.name][bid] = solver.BoolVar(f"{kw.name}_{bid}")
        
        # One bid per keyword constraint
        for kw in keywords:
            solver.Add(
                sum(variables[kw.name][bid] for bid in kw.bid_grid) == 1
            )
        
        # Budget constraint
        solver.Add(
            sum(
                variables[kw.name][bid] * c_hat[kw.name][bid]
                for kw in keywords
                for bid in kw.bid_grid
            ) <= daily_budget
        )
        
        # Objective
        solver.Maximize(
            sum(
                variables[kw.name][bid] * u_hat[kw.name][bid]
                for kw in keywords
                for bid in kw.bid_grid
            )
        )
        
        status = solver.Solve()
        
        if status != pywraplp.Solver.OPTIMAL:
            raise Exception("No optimal solution found.")
        
        selected_bids = {}
        for kw in keywords:
            for bid in kw.bid_grid:
                if variables[kw.name][bid].solution_value() > 0.5:
                    selected_bids[kw.name] = bid
        
        return selected_bids


# ==============================
# Campaign Controller
# ==============================

class BayesianAdComB:
    
    def __init__(self, keywords: List[KeywordState], total_budget: float, total_days: int,
                 cost_percentile=50):
        
        self.keywords = keywords
        self.total_budget = total_budget
        self.remaining_budget = total_budget
        self.total_days = total_days
        self.current_day = 1
        
        self.exploration = ExplorationStrategy(cost_percentile)
        self.optimizer = BidOptimizer()
    
    def compute_daily_budget(self):
        days_left = self.total_days - self.current_day + 1
        return self.remaining_budget / days_left
    
    def run_day(self):
        
        # 1️⃣ Update posteriors
        for kw in self.keywords:
            kw.update_posteriors()
        
        # 2️⃣ Thompson sampling reward landscape
        u_hat, c_hat = self.exploration.compute_hat_functions(self.keywords)
        
        # 3️⃣ Daily budget
        daily_budget = self.compute_daily_budget()
        
        # 4️⃣ Solve IP
        selected_bids = self.optimizer.solve(
            self.keywords,
            u_hat,
            c_hat,
            daily_budget
        )
        
        return selected_bids


# ==============================
# Example Usage
# ==============================

if __name__ == "__main__":
    
    bid_grid = [0.5, 1.0, 1.5, 2.0]
    
    keywords = [
        KeywordState("kw1", bid_grid, impressions=1000, clicks=50, conversions=5, cost=60),
        KeywordState("kw2", bid_grid, impressions=800, clicks=40, conversions=4, cost=48),
        KeywordState("kw3", bid_grid, impressions=1200, clicks=60, conversions=6, cost=72),
    ]
    
    campaign = BayesianAdComB(
        keywords=keywords,
        total_budget=1000,
        total_days=30,
        cost_percentile=50
    )
    
    bids = campaign.run_day()
    
    print("Selected Bids:", bids)