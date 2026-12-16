import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import quadrant3 as q

prices, rate = q.load_data()
scores, _, _ = q.ml_scores(prices)
test = q.split_periods(prices)['OOS']


def sharpe_of(decide):
    return q.sharpe(q.simulate(test, decide)['value'], rate)


q3 = sharpe_of(q.make_decide(scores))
q1 = sharpe_of(q.monthly_rule())
momentum = q.relative_features(prices)['mom_13w'].dropna()
rule = sharpe_of(q.make_decide({d: v for d, v in zip(momentum.index, momentum.to_numpy())}))

random_runs = []
for seed in range(200):
    rng = np.random.default_rng(seed)
    random_runs.append(sharpe_of(q.make_decide({d: rng.permutation(s) for d, s in scores.items()})))
random_runs = np.array(random_runs)

text = [f'Quadrant 3 (ML weights):          Sharpe {q3:.3f}',
        f'Quadrant 1 (fixed weights):       Sharpe {q1:.3f}',
        f'Momentum rule without ML:         Sharpe {rule:.3f}',
        f'Random rankings: median {np.median(random_runs):.3f}, lowest {random_runs.min():.3f}, '
        f'highest {random_runs.max():.3f}',
        f'Random rankings better than Quadrant 3: {(random_runs >= q3).sum()} of {len(random_runs)}']
print('\n'.join(text))
(q.RESULT_DATA / 'quadrant3_luck_test.txt').write_text('\n'.join(text), encoding='utf-8')

plt.rcParams['font.family'] = 'DejaVu Sans'
fig, ax = plt.subplots(figsize=(6.27, 2.9))
ax.hist(random_runs, bins=np.arange(1.0, 2.001, .05), color='#cbd5e0', edgecolor='white',
        label='200 random rankings')
for x, color, style, label in [(q1, '#2f855a', '--', f'Quadrant 1, fixed weights ({q1:.2f})'),
                               (rule, '#805ad5', '-.', f'Momentum rule without ML ({rule:.2f})'),
                               (q3, '#c53030', '-', f'Quadrant 3, ML weights ({q3:.2f})')]:
    ax.axvline(x, color=color, ls=style, lw=1.8, label=label)
ax.set_xlabel('Sharpe ratio in the test period (2023-2026)', fontsize=8)
ax.set_ylabel('Number of runs', fontsize=8)
ax.tick_params(labelsize=7.5)
ax.set_xlim(1.0, 2.0)
ax.set_ylim(0, ax.get_ylim()[1] * 1.05)
for side in ['top', 'right']:
    ax.spines[side].set_visible(False)
ax.legend(fontsize=7.2, frameon=False, loc='upper left')
fig.tight_layout()
fig.savefig(q.RESULTS / 'quadrant3_luck_test.png', dpi=300)
