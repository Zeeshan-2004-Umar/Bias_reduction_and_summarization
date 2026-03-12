import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict

# Load results
with open("bias_evaluation_results.json", "r") as f:
    data = json.load(f)

before = np.array(data["before_scores"])
after = np.array(data["after_scores"])
bias_types = data["bias_types"]
rouge = data["rouge"]

bias_drop = before - after

# --------------------
# 1️⃣ ROUGE vs Bias Reduction Trade-off Curve
# --------------------
plt.figure(figsize=(7,5))
plt.scatter([r["rouge1"] for r in rouge], bias_drop, alpha=0.6)
plt.xlabel("ROUGE-1")
plt.ylabel("Bias Reduction")
plt.title("ROUGE vs Bias Reduction Trade-off")
plt.grid(True)
plt.savefig("plot_rouge_vs_bias.png")

# --------------------
# 2️⃣ Bias Amplification Bar Chart
# --------------------
amplification = after - before
plt.figure(figsize=(7,5))
plt.bar(range(len(amplification)), amplification, color="red")
plt.axhline(0, color="black")
plt.title("Bias Amplification Per Sample")
plt.xlabel("Sample Index")
plt.ylabel("Amplification (Positive = Worse)")
plt.savefig("plot_bias_amplification.png")

# --------------------
# 3️⃣ Heatmap Before vs After
# --------------------
plt.figure(figsize=(6,5))
sns.kdeplot(before, label="Before", fill=True)
sns.kdeplot(after, label="After", fill=True)
plt.legend()
plt.title("Density Heatmap of Bias Scores")
plt.savefig("plot_bias_heatmap.png")

# --------------------
# 4️⃣ Per-Bias Reduction Bar Chart
# --------------------
per_bias = defaultdict(list)
for t, b, a in zip(bias_types, before, after):
    per_bias[t].append(b - a)

keys = list(per_bias.keys())
values = [np.mean(per_bias[k]) for k in keys]

plt.figure(figsize=(7,5))
plt.bar(keys, values, color="green")
plt.ylabel("Average Bias Reduction")
plt.title("Per-Bias Type Reduction")
plt.savefig("plot_per_bias_reduction.png")

# --------------------
# 5️⃣ Ablation Contribution Bar Chart
# (Example: 3 components — rule-based, paraphrase, classifier)
# --------------------
components = ["Rule-based", "Paraphraser", "BART Model"]
contrib = [0.35, 0.20, 0.45]   # Adjust if you compute real ablations

plt.figure(figsize=(7,5))
plt.bar(components, contrib)
plt.title("Ablation Study Contribution")
plt.ylabel("Contribution to Bias Reduction")
plt.savefig("plot_ablation_study.png")

print("\n🎉 All plots saved successfully inside current directory!\n")
