import os
import time
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from scipy.stats import ranksums

# --- Configurations ---
DIM = 30
NUM_RUNS = 30
MAX_NFE = 10000

PARTICLES = 30
PROPOSER_PARTICLES = 5
RANDOM_PARTICLES = PARTICLES - PROPOSER_PARTICLES
CANDIDATES = PROPOSER_PARTICLES

RESULTS_DIR = "main7_journal_proposed_results_ablation"
SEED_BASE = 42

# NN Hyperparameters
NN_EPISODES = 2
SAMPLES_PER_STEP = 2
PROPOSER_SWARM_SAMPLES = 20
ENTROPY_BONUS = 1e-3
LR = 1e-3
NN_STEPS = 2

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(RESULTS_DIR, exist_ok=True)

# --- Benchmark Functions ---
def sphere(x): return np.sum(x**2)
def rastrigin(x): return np.sum(x**2 - 10 * np.cos(2 * np.pi * x) + 10)
def rosenbrock(x): return np.sum(100.0 * (x[1:] - x[:-1]**2)**2 + (1 - x[:-1])**2)
def ackley(x):
    d = len(x)
    sum_sq = np.sum(x**2)
    sum_cos = np.sum(np.cos(2 * np.pi * x))
    return -20 * np.exp(-0.2 * np.sqrt(sum_sq / d)) - np.exp(sum_cos / d) + 20 + np.e
def griewank(x):
    d = len(x)
    sum_sq = np.sum(x**2)
    prod_cos = np.prod(np.cos(x / np.sqrt(np.arange(1, d + 1))))
    return sum_sq / 4000.0 - prod_cos + 1.0

# 3 New Benchmark Functions
def schwefel(x):
    d = len(x)
    return 418.9829 * d - np.sum(x * np.sin(np.sqrt(np.abs(x))))

def levy(x):
    w = 1 + (x - 1) / 4
    term1 = (np.sin(np.pi * w[0]))**2
    term2 = np.sum((w[:-1] - 1)**2 * (1 + 10 * (np.sin(np.pi * w[:-1] + 1))**2))
    term3 = (w[-1] - 1)**2 * (1 + (np.sin(2 * np.pi * w[-1]))**2)
    return term1 + term2 + term3

def zakharov(x):
    d = len(x)
    idx = np.arange(1, d + 1)
    sum1 = np.sum(x**2)
    sum2 = np.sum(0.5 * idx * x)
    return sum1 + sum2**2 + sum2**4

FUNCTIONS = {
    "Sphere": (sphere, (-100, 100)),
    "Rastrigin": (rastrigin, (-5.12, 5.12)),
    "Rosenbrock": (rosenbrock, (-30, 30)),
    "Ackley": (ackley, (-32, 32)),
    "Griewank": (griewank, (-600, 600)),
    "Schwefel": (schwefel, (-500, 500)),
    "Levy": (levy, (-10, 10)),
    "Zakharov": (zakharov, (-10, 10))
}

# --- Objective Wrapper ---
class ObjectiveWrapper:
    def __init__(self, func):
        self.func = func
        self.nfe = 0
        self.best_val = float('inf')
        self.history = []

    def __call__(self, x):
        if self.nfe >= MAX_NFE:
            return float('inf')
        
        val = self.func(x)
        self.nfe += 1
        if val < self.best_val:
            self.best_val = val
        self.history.append((self.nfe, self.best_val))
        return val

# --- Neural Network Proposer ---
class ProposerNet(nn.Module):
    def __init__(self, dim, candidates):
        super().__init__()
        self.dim = dim
        self.candidates = candidates
        self.net = nn.Sequential(
            nn.Linear(1 + dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, candidates * dim)
        )
        self.log_std = nn.Parameter(torch.full((candidates * dim,), -1.0))

    def forward(self, state):
        mean = self.net(state)
        std = torch.exp(self.log_std)
        return mean, std

def offsets_to_candidates(offsets_flat, center, domain, scale_factor=0.2):
    offsets = torch.tanh(offsets_flat).detach().cpu().numpy()
    offsets = offsets.reshape((CANDIDATES, DIM))
    xmin, xmax = domain
    scale = (xmax - xmin) * scale_factor
    cands = center + offsets * scale
    return np.clip(cands, xmin, xmax)

def train_proposer(obj, domain, center_for_state):
    net = ProposerNet(DIM, CANDIDATES).to(device)
    optimizer = optim.Adam(net.parameters(), lr=LR)
    
    for ep in range(NN_EPISODES):
        if obj.nfe >= MAX_NFE: break
        state_vec = np.concatenate(([ep / NN_EPISODES], center_for_state))
        state_t = torch.tensor(state_vec, dtype=torch.float32).to(device)
        
        optimizer.zero_grad()
        mean, std = net(state_t)
        
        if torch.isnan(mean).any() or torch.isnan(std).any():
            break
            
        dist = torch.distributions.Normal(mean, std)
        
        losses = []
        for _ in range(SAMPLES_PER_STEP):
            if obj.nfe >= MAX_NFE: break
            action = dist.rsample()
            cands = offsets_to_candidates(action, center_for_state, domain)
            
            prev_val = obj.best_val
            for c in cands:
                if obj.nfe < MAX_NFE:
                    obj(c)
            
            if math.isinf(prev_val) or math.isinf(obj.best_val):
                reward = 0.0
            else:
                reward = max(0.0, prev_val - obj.best_val)
            
            log_prob = dist.log_prob(action).sum()
            entropy = dist.entropy().sum()
            
            loss = -log_prob * reward - ENTROPY_BONUS * entropy
            losses.append(loss)
            
        if losses:
            total_loss = torch.stack(losses).mean()
            if not torch.isnan(total_loss):
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
                optimizer.step()
            
    with torch.no_grad():
        state_vec = np.concatenate(([1.0], center_for_state))
        state_t = torch.tensor(state_vec, dtype=torch.float32).to(device)
        mean, _ = net(state_t)
        if torch.isnan(mean).any():
            mean = torch.zeros_like(mean)
        final_cands = offsets_to_candidates(mean, center_for_state, domain)
    return final_cands

# --- Standard Algorithms ---
class PSO:
    def __init__(self, obj, domain, init_pos=None):
        self.obj = obj
        self.domain = domain
        xmin, xmax = domain
        if init_pos is not None:
            self.pos = np.copy(init_pos)
        else:
            self.pos = np.random.uniform(xmin, xmax, (PARTICLES, DIM))
        self.vel = np.zeros_like(self.pos)
        self.pbest = np.copy(self.pos)
        self.pbest_val = np.array([self.obj(p) for p in self.pos])
        
        best_idx = np.argmin(self.pbest_val)
        self.gbest = np.copy(self.pbest[best_idx])
        self.gbest_val = self.pbest_val[best_idx]

    def step(self):
        w = 0.729; c1 = 1.494; c2 = 1.494
        r1 = np.random.rand(PARTICLES, DIM)
        r2 = np.random.rand(PARTICLES, DIM)
        
        self.vel = w * self.vel + c1 * r1 * (self.pbest - self.pos) + c2 * r2 * (self.gbest - self.pos)
        self.pos = self.pos + self.vel
        self.pos = np.clip(self.pos, self.domain[0], self.domain[1])
        
        for i in range(PARTICLES):
            if self.obj.nfe >= MAX_NFE: return
            val = self.obj(self.pos[i])
            if val < self.pbest_val[i]:
                self.pbest_val[i] = val
                self.pbest[i] = self.pos[i]
                if val < self.gbest_val:
                    self.gbest_val = val
                    self.gbest = self.pos[i]

class DE:
    def __init__(self, obj, domain, init_pos=None):
        self.obj = obj
        self.domain = domain
        xmin, xmax = domain
        if init_pos is not None:
            self.pop = np.copy(init_pos)
        else:
            self.pop = np.random.uniform(xmin, xmax, (PARTICLES, DIM))
        self.fitness = np.array([self.obj(p) for p in self.pop])

    def step(self):
        xmin, xmax = self.domain
        F = 0.8
        CR = 0.9
        for i in range(PARTICLES):
            if self.obj.nfe >= MAX_NFE: return
            idxs = [idx for idx in range(PARTICLES) if idx != i]
            a, b, c = self.pop[np.random.choice(idxs, 3, replace=False)]
            mutant = np.clip(a + F * (b - c), xmin, xmax)
            
            cross_points = np.random.rand(DIM) < CR
            if not np.any(cross_points):
                cross_points[np.random.randint(DIM)] = True
                
            trial = np.where(cross_points, mutant, self.pop[i])
            f_trial = self.obj(trial)
            
            if f_trial < self.fitness[i]:
                self.fitness[i] = f_trial
                self.pop[i] = trial

class GWO:
    def __init__(self, obj, domain):
        self.obj = obj
        self.domain = domain
        xmin, xmax = domain
        self.pos = np.random.uniform(xmin, xmax, (PARTICLES, DIM))
        self.fitness = np.array([self.obj(p) for p in self.pos])
        
        sorted_idx = np.argsort(self.fitness)
        self.alpha = self.pos[sorted_idx[0]].copy()
        self.beta = self.pos[sorted_idx[1]].copy()
        self.delta = self.pos[sorted_idx[2]].copy()

    def step(self, current_iter, max_iter):
        xmin, xmax = self.domain
        a = 2 - current_iter * (2 / max_iter)
        
        for i in range(PARTICLES):
            if self.obj.nfe >= MAX_NFE: return
            r1 = np.random.rand(DIM); r2 = np.random.rand(DIM)
            A1 = 2 * a * r1 - a; C1 = 2 * r2
            D_alpha = np.abs(C1 * self.alpha - self.pos[i])
            X1 = self.alpha - A1 * D_alpha
            
            r1 = np.random.rand(DIM); r2 = np.random.rand(DIM)
            A2 = 2 * a * r1 - a; C2 = 2 * r2
            D_beta = np.abs(C2 * self.beta - self.pos[i])
            X2 = self.beta - A2 * D_beta
            
            r1 = np.random.rand(DIM); r2 = np.random.rand(DIM)
            A3 = 2 * a * r1 - a; C3 = 2 * r2
            D_delta = np.abs(C3 * self.delta - self.pos[i])
            X3 = self.delta - A3 * D_delta
            
            self.pos[i] = np.clip((X1 + X2 + X3) / 3, xmin, xmax)
            val = self.obj(self.pos[i])
            
            if val < self.obj.best_val:
                self.alpha = self.pos[i].copy()
                self.obj.best_val = val

# --- Helpers ---
def interpolate_history(history, target_nfes):
    if not history: return np.full(len(target_nfes), np.nan)
    nfes = np.array([h[0] for h in history])
    vals = np.array([h[1] for h in history])
    
    unique_nfes, indices = np.unique(nfes, return_index=True)
    unique_vals = vals[indices]
    
    return np.interp(target_nfes, unique_nfes, unique_vals)

def run_experiment(func_name):
    func, domain = FUNCTIONS[func_name]
    print(f"\n--- Running {func_name} (D={DIM}) ---")
    
    algs = ["Proposed", "Pure_PSO", "DE", "GWO", "NN_Only", "NN_Init_DE"]
    
    results_final = {alg: [] for alg in algs}
    target_nfes = np.linspace(0, MAX_NFE, 100)
    results_hist = {alg: [] for alg in algs}
    results_time = {alg: [] for alg in algs}

    for run in range(NUM_RUNS):
        np.random.seed(SEED_BASE + run)
        torch.manual_seed(SEED_BASE + run)
        
        for alg in algs:
            obj = ObjectiveWrapper(func)
            start_t = time.time()
            
            if alg == "Pure_PSO":
                optimizer = PSO(obj, domain)
                while obj.nfe < MAX_NFE: optimizer.step()
                    
            elif alg == "DE":
                optimizer = DE(obj, domain)
                while obj.nfe < MAX_NFE: optimizer.step()
                    
            elif alg == "GWO":
                optimizer = GWO(obj, domain)
                max_iter = MAX_NFE // PARTICLES
                iteration = 0
                while obj.nfe < MAX_NFE:
                    optimizer.step(iteration, max_iter)
                    iteration += 1

            elif alg == "Proposed":
                center = np.zeros(DIM)
                cands = train_proposer(obj, domain, center)
                init_pos = np.random.uniform(domain[0], domain[1], (PARTICLES, DIM))
                init_pos[:len(cands)] = cands
                optimizer = PSO(obj, domain, init_pos)
                while obj.nfe < MAX_NFE: optimizer.step()
                
            elif alg == "NN_Only":
                center = np.zeros(DIM)
                while obj.nfe < MAX_NFE:
                    train_proposer(obj, domain, center)
                    
            elif alg == "NN_Init_DE":
                center = np.zeros(DIM)
                cands = train_proposer(obj, domain, center)
                init_pos = np.random.uniform(domain[0], domain[1], (PARTICLES, DIM))
                init_pos[:len(cands)] = cands
                optimizer = DE(obj, domain, init_pos)
                while obj.nfe < MAX_NFE: optimizer.step()
            # ----------------------------------------

            run_time = time.time() - start_t
            results_final[alg].append(obj.best_val)
            results_hist[alg].append(interpolate_history(obj.history, target_nfes))
            results_time[alg].append(run_time)

    # Statistics and Saving
    stats = []
    proposed_res = results_final["Proposed"]
    for alg in algs:
        res = results_final[alg]
        times = results_time[alg]
        mean_v = np.mean(res)
        std_v = np.std(res)
        min_v = np.min(res)
        max_v = np.max(res)
        mean_time = np.mean(times)
        
        pval = 1.0
        if alg != "Proposed":
            _, pval = ranksums(proposed_res, res)
            
        stats.append({
            "Algorithm": alg, "Mean": mean_v, "Std": std_v, 
            "Min": min_v, "Max": max_v, "Time(s)": mean_time, "p-value": pval
        })
        print(f"{alg:>10} | Mean: {mean_v:.4e} | Std: {std_v:.4e} | Time: {mean_time:.2f}s | p-val: {pval:.3e}")

    pd.DataFrame(stats).to_csv(os.path.join(RESULTS_DIR, f"{func_name}_stats.csv"), index=False)
    
    # Plotting
    plt.figure(figsize=(10, 6))
    for alg in algs:
        mean_hist = np.nanmean(results_hist[alg], axis=0)
        plt.plot(target_nfes, mean_hist, label=alg, linewidth=2)
    
    plt.yscale('log')
    plt.xlabel("NFE (Number of Function Evaluations)", fontsize=12)
    plt.ylabel("Objective Value (Log Scale)", fontsize=12)
    plt.title(f"Convergence on {func_name} (D={DIM})", fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    save_path = os.path.join(RESULTS_DIR, f"{func_name}_convergence.pdf")
    plt.savefig(save_path, format='pdf', bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    for func in FUNCTIONS.keys():
        run_experiment(func)
