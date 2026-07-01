import json
import os
from scipy.stats import binomtest
from config.config import project_dir

# =======================
# CONSTANTS
# =======================

JSON_PATH = os.path.join(project_dir, 'radiologists_test', 'test_results', 'results-radiologist2.json')

LABEL_CYCLEGAN = "choice1"
LABEL_CYCLEDIFFUSION = "choice2"

SUCCESS_LABEL = LABEL_CYCLEGAN   # Test whether CycleGAN > chance
NULL_PROBABILITY = 0.5           # H0: equal preference (50/50)
ALTERNATIVE = "greater"        # "two-sided", "greater", or "less"

# =======================
# LOAD JSON
# =======================

with open(JSON_PATH, "r") as f:
    data = json.load(f)

trials = data[0]["data"].values()

# =======================
# COUNT RESULTS
# =======================

n = len(trials)
k = sum(1 for t in trials if t == SUCCESS_LABEL)
other = sum(1 for t in trials if t == LABEL_CYCLEDIFFUSION)

print(f"Total trials (n): {n}")
print(f"CycleGAN votes: {k}")
print(f"CycleDiffusion votes: {other}")

# =======================
# BINOMIAL TEST
# =======================

result = binomtest(k, n, p=NULL_PROBABILITY, alternative=ALTERNATIVE)

print(f"P-value: {result.pvalue}")