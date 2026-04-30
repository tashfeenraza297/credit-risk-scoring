import pandas as pd
from scipy.stats import ks_2samp
import os

# Load training data
train_df = pd.read_csv('data/processed_loan_data.csv').drop('loan_status', axis=1)

# Simulate incoming data (in production, collect from API)
incoming_df = train_df.sample(100, random_state=42)

# Check drift for numerical features
drift_results = {}
for col in train_df.select_dtypes(include=[float, int]).columns:
    stat, p_value = ks_2samp(train_df[col], incoming_df[col])
    drift_results[col] = {'ks_stat': stat, 'p_value': p_value, 'drifted': p_value < 0.05}

# Save results
os.makedirs('reports', exist_ok=True)
with open('reports/drift_report.txt', 'w') as f:
    for col, res in drift_results.items():
        f.write(f"{col}: KS={res['ks_stat']:.3f}, P={res['p_value']:.3f}, Drifted={res['drifted']}\n")

print("Drift report saved to reports/drift_report.txt")
print("Features with drift (p < 0.05):", [k for k,v in drift_results.items() if v['drifted']])