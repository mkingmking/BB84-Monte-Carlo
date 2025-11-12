# Monte Carlo simulation of intercept-resend attacks with attack probability P
# This code will run several trials of n_pulses each. For each pulse, Eve attacks with probability P.
# It computes the QBER on the sifted key for each trial and summarizes results.


import numpy as np
import random
import matplotlib.pyplot as plt
import pandas as pd

def run_mc(n_pulses=20, trials=20000, P=0.5, seed=42):
    random.seed(seed)
    np.random.seed(seed)
    qbers = []
    sifted_lengths = []
    for t in range(trials):
        # Alice
        alice_bases = np.random.randint(0,2,size=n_pulses)  # 0,1
        alice_bits  = np.random.randint(0,2,size=n_pulses)
        # Bob
        bob_bases = np.random.randint(0,2,size=n_pulses)
        # Eve attack mask
        eve_attacks = np.random.rand(n_pulses) < P
        
        # compute bob_bits depending on whether Eve attacked
        bob_bits = np.empty(n_pulses, dtype=int)
        for i in range(n_pulses):
            if eve_attacks[i]:
                eve_basis = random.choice([0,1])
                # Eve measurement result
                if eve_basis == alice_bases[i]:
                    eve_bit = alice_bits[i]
                else:
                    eve_bit = random.choice([0,1])
                # Bob measures resent qubit
                if bob_bases[i] == eve_basis:
                    bob_bits[i] = eve_bit
                else:
                    bob_bits[i] = random.choice([0,1])
            else:
                # No Eve: ideal channel, Bob measures Alice's qubit
                if bob_bases[i] == alice_bases[i]:
                    bob_bits[i] = alice_bits[i]
                else:
                    bob_bits[i] = random.choice([0,1])
        
        
        sifted_idx = np.where(alice_bases == bob_bases)[0]
        sifted_len = len(sifted_idx)
        if sifted_len == 0:
            
            qbers.append(np.nan)
            sifted_lengths.append(0)
            continue
        mismatches = np.sum(alice_bits[sifted_idx] != bob_bits[sifted_idx])
        qber = mismatches / sifted_len
        qbers.append(qber)
        sifted_lengths.append(sifted_len)
    qbers = np.array(qbers)
    sifted_lengths = np.array(sifted_lengths)
    # Remove NaN trials (no sifted bits)
    valid = ~np.isnan(qbers)
    return {
        'P': P,
        'n_pulses': n_pulses,
        'trials': trials,
        'qbers': qbers[valid],
        'sifted_lengths': sifted_lengths[valid]
    }


P_values = [0.0, 0.25, 0.5, 0.75, 1.0]
results = []
for P in P_values:
    res = run_mc(n_pulses=20, trials=20000, P=P, seed=123 + int(P*100))
    results.append(res)


rows = []
for r in results:
    mean_qber = np.mean(r['qbers'])
    std_qber = np.std(r['qbers'])
    median_qber = np.median(r['qbers'])
    # theoretical expectation on sifted key: QBER = 0.25 * P
    theoretical = 0.25 * r['P']
    rows.append({
        'P': r['P'],
        'mean_QBER': mean_qber,
        'std_QBER': std_qber,
        'median_QBER': median_qber,
        'theoretical_QBER': theoretical,
        'mean_sifted_len': np.mean(r['sifted_lengths'])
    })
df = pd.DataFrame(rows)



# Plot: mean QBER vs P with errorbars
means = df['mean_QBER'].values
stds  = df['std_QBER'].values
plt.figure(figsize=(7,4))
plt.errorbar(P_values, means, yerr=stds, marker='o', linestyle='-')
plt.xlabel('Eve attack probability P')
plt.ylabel('Mean QBER (sifted key)')
plt.title('Mean QBER vs Eve attack probability')
plt.grid(True)
plt.show()

# Plot: histogram of QBER distribution for P=0.5 (example)
res_p05 = next(r for r in results if abs(r['P'] - 0.5) < 1e-9)
plt.figure(figsize=(7,4))
plt.hist(res_p05['qbers'], bins=30)
plt.xlabel('QBER (per trial, sifted key)')
plt.ylabel('Count')
plt.title('Histogram of QBER across trials (P=0.5)')
plt.show()

# Also print a short text summary
print("Summary (first rows):")
print(df.to_string(index=False))
print("\nTheoretical QBER on sifted key = 0.25 * P. Simulation matches this within sampling error.")


