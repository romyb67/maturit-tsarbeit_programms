"""Appendix figures 6.1 and 6.2 (Random Forest explained with the data of this thesis).

Figure 6.1: one real regression tree of depth 2, trained on the Quadrant 3 data (labels ending before 2023).
Figure 6.2: training and test error of one decision tree and of the Random Forest for different tree depths.
            Training = labels ending before 1 Jan 2023, test = 2023-2026. Illustration only, no model is changed.

Uses the features and labels of quadrant3.py (loaded from the same folder), so the data are exactly the same.
Run quadrant3.py first.   python3 appendix_figures.py   (--demo: simulated prices, code test only)
Output: results/appendix/fig_6_1_tree.png, fig_6_2_depth.png, fig_6_2_depth.csv
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.tree import DecisionTreeRegressor, plot_tree

FOLDER = Path(__file__).resolve().parent
OUT = FOLDER / 'results' / 'appendix'
DEPTHS = [1, 2, 3, 4, 6, 8, 10, 12, 15, 20]
NAMES = ['Momentum 4w', 'Momentum 13w', 'Momentum 26w', 'Volatility 13w', 'Distance EMA20', 'RSI 14w']


def load(name):
    spec = importlib.util.spec_from_file_location(name, FOLDER / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    q = load('quadrant3')
    prices, _ = q.load_data()
    rows = q.build_rows(prices).dropna(subset=['rel'])
    train = rows[rows['label_end'] < pd.Timestamp(q.TEST_START)]
    test = rows[rows.index >= pd.Timestamp(q.TEST_START)]
    X, y = train[q.FEATURES].to_numpy(), train['rel'].to_numpy()
    Xt, yt = test[q.FEATURES].to_numpy(), test['rel'].to_numpy()
    OUT.mkdir(parents=True, exist_ok=True)

    out = []
    for d in DEPTHS:
        tree = DecisionTreeRegressor(max_depth=d, random_state=42).fit(X, y)
        forest = RandomForestRegressor(**{**q.RF, 'max_depth': d}).fit(X, y)
        out.append({'depth': d,
                    'tree train': mean_squared_error(y, tree.predict(X)),
                    'tree test': mean_squared_error(yt, tree.predict(Xt)),
                    'forest train': mean_squared_error(y, forest.predict(X)),
                    'forest test': mean_squared_error(yt, forest.predict(Xt))})
    df = pd.DataFrame(out).set_index('depth')
    naive = mean_squared_error(yt, np.zeros_like(yt))          # forecast "every asset = average"
    df['naive test (forecast 0)'] = naive
    df.to_csv(OUT / 'fig_6_2_depth.csv')
    print(f'Training rows {len(train)} (labels before {q.TEST_START}), test rows {len(test)}')
    print(df.round(4).to_string())

    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(df.index, df['tree train'], 'o--', c='#c53030', label='One tree – training data')
    ax.plot(df.index, df['tree test'], 'o-', c='#c53030', label='One tree – test data (2023–2026)')
    ax.plot(df.index, df['forest train'], 's--', c='#2f855a', label='Random Forest – training data')
    ax.plot(df.index, df['forest test'], 's-', c='#2f855a', label='Random Forest – test data')
    ax.axhline(naive, c='grey', lw=1, ls=':', label='Test error of the forecast "every asset = average"')
    ax.axvline(4, c='black', lw=.8, alpha=.5)
    ax.set_xticks(DEPTHS)
    ax.set_xlabel('Maximum depth of the trees')
    ax.set_ylabel('Mean squared error')
    ax.legend(fontsize=7.5, frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / 'fig_6_2_depth.png', dpi=200)
    plt.close(fig)

    small = DecisionTreeRegressor(max_depth=2, min_samples_leaf=20, random_state=42).fit(X, y)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    plot_tree(small, feature_names=NAMES, filled=True, precision=3, fontsize=8, ax=ax, rounded=True)
    fig.tight_layout()
    fig.savefig(OUT / 'fig_6_1_tree.png', dpi=200)
    plt.close(fig)
    t = small.tree_
    print('Figure 6.1 nodes (samples, value, squared error):')
    for i in range(t.node_count):
        print(f'  node {i}: samples {t.n_node_samples[i]}, value {t.value[i][0][0]:.3f}, error {t.impurity[i]:.3f}')
    print(f'Saved in {OUT.relative_to(FOLDER)}')


if __name__ == '__main__':
    main()
