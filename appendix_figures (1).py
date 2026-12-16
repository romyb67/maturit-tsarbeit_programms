import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.tree import DecisionTreeRegressor

FOLDER = Path(__file__).resolve().parent
OUT = FOLDER / 'results' / 'appendix'
DEPTHS = [1, 2, 3, 4, 6, 8, 10, 12, 15, 20]
GREEN, RED = '#2f855a', '#c53030'
PAID, NOT_PAID = '#43787b', '#b83c38'


def load(name):
    spec = importlib.util.spec_from_file_location(name, FOLDER / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gini(good, bad):
    n = good + bad
    return 1 - (good / n) ** 2 - (bad / n) ** 2


def figure_split(parent=(60, 40), left=(45, 5), right=(15, 35)):
    n = sum(parent)
    after = sum(left) / n * gini(*left) + sum(right) / n * gini(*right)
    fig, ax = plt.subplots(figsize=(6.27, 2.75))
    for (good, bad), x, y, color in [(parent, .5, .66, '#f2f3f5'), (left, .2, .02, '#e8f2f2'),
                                     (right, .8, .02, '#f7ebea')]:
        total = good + bad
        name = f'All {total} weeks' if total == n else f'{total} weeks'
        ax.add_patch(Rectangle((x - .16, y), .32, .33, facecolor=color, edgecolor='black', lw=1))
        ax.text(x, y + .27, name, ha='center', va='center', fontsize=8, weight='bold')
        ax.text(x, y + .19, f'{good} paid off, {bad} did not', ha='center', va='center', fontsize=7.5)
        width = .25
        ax.add_patch(Rectangle((x - width / 2, y + .105), width * good / total, .035, color=PAID, lw=0))
        ax.add_patch(Rectangle((x - width / 2 + width * good / total, y + .105), width * bad / total, .035,
                               color=NOT_PAID, lw=0))
        ax.text(x, y + .05, f'Gini impurity G = {gini(good, bad):.2f}', ha='center', va='center', fontsize=7.5)
    for x0, x1, text, xt in [(.42, .22, 'Yes', .25), (.58, .78, 'No', .75)]:
        ax.annotate('', xy=(x1, .36), xytext=(x0, .65), arrowprops=dict(arrowstyle='->', lw=1))
        ax.text(xt, .53, text, ha='center', fontsize=8, weight='bold')
    ax.text(.5, .50, 'Is the volatility of Bitcoin\nhigher than usual?', ha='center', va='center', fontsize=7.5,
            style='italic')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    fig.tight_layout(pad=.2)
    fig.savefig(OUT / 'fig_6_1_split.png', dpi=300)
    plt.close(fig)
    print(f'Figure 6.1: G before {gini(*parent):.2f}, left {gini(*left):.2f}, right {gini(*right):.2f}, '
          f'average after {after:.2f}, improvement {gini(*parent) - after:.2f}')


def figure_depth():
    q = load('quadrant3')
    prices, _ = q.load_data()
    rows = q.build_rows(prices).dropna(subset=['rel'])
    train = rows[rows['label_end'] < pd.Timestamp(q.TEST_START)]
    test = rows[rows.index >= pd.Timestamp(q.TEST_START)]
    X, y = train[q.FEATURES].to_numpy(), train['rel'].to_numpy()
    Xt, yt = test[q.FEATURES].to_numpy(), test['rel'].to_numpy()
    out = []
    for depth in DEPTHS:
        tree = DecisionTreeRegressor(max_depth=depth, random_state=42).fit(X, y)
        forest = RandomForestRegressor(**{**q.RF, 'max_depth': depth}).fit(X, y)
        out.append({'depth': depth,
                    'tree train': mean_squared_error(y, tree.predict(X)),
                    'tree test': mean_squared_error(yt, tree.predict(Xt)),
                    'forest train': mean_squared_error(y, forest.predict(X)),
                    'forest test': mean_squared_error(yt, forest.predict(Xt))})
    df = pd.DataFrame(out).set_index('depth')
    naive = mean_squared_error(yt, np.zeros_like(yt))
    df['naive test'] = naive
    df.to_csv(OUT / 'fig_6_2_depth.csv')
    print(f'Figure 6.2: {len(train)} training rows, {len(test)} test rows')
    print(df.round(4).to_string())

    fig, ax = plt.subplots(figsize=(6.27, 3.2))
    ax.plot(df.index, df['tree train'], 'o--', c=RED, ms=4, label='One tree, training data')
    ax.plot(df.index, df['tree test'], 'o-', c=RED, ms=4, label='One tree, test data (2023-2026)')
    ax.plot(df.index, df['forest train'], 's--', c=GREEN, ms=4, label='Random Forest, training data')
    ax.plot(df.index, df['forest test'], 's-', c=GREEN, ms=4, label='Random Forest, test data (2023-2026)')
    ax.axhline(naive, c='grey', lw=1.2, label='Simple guess "every asset = average", test data')
    ax.axvline(q.RF['max_depth'], c='black', lw=.8, ls=':')
    ax.text(q.RF['max_depth'] + .15, .121, 'depth used', fontsize=7, va='top')
    ax.set_xticks(DEPTHS)
    ax.set_xlabel('Maximum depth of the trees', fontsize=8)
    ax.set_ylabel('Mean squared error', fontsize=8)
    ax.tick_params(labelsize=7.5)
    ax.legend(fontsize=7, frameon=False, loc='center right', bbox_to_anchor=(1, .53))
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / 'fig_6_2_depth.png', dpi=300)
    plt.close(fig)


def main():
    plt.rcParams['font.family'] = 'DejaVu Sans'
    OUT.mkdir(parents=True, exist_ok=True)
    figure_split()
    figure_depth()
    print(f'Saved in {OUT.relative_to(FOLDER)}')


if __name__ == '__main__':
    main()
