from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, FuncFormatter, LogLocator, NullFormatter
from sklearn.ensemble import RandomForestRegressor

TICKERS = {'SPY': 'S&P 500', 'GLD': 'Gold', 'BTC-USD': 'Bitcoin'}
ASSETS = list(TICKERS.values())
BASE_WEIGHTS = np.array([.50, .30, .20])
START = '2015-01-01'
TEST_START = '2023-01-01'
END_EXCLUSIVE = '2026-10-03'
START_CAPITAL = 100_000
FEE = 0.0005
SLIPPAGE = 0.0005
COST_RATE = FEE + SLIPPAGE
GUARDRAIL = 0.15
GUARDRAIL_BACK = 0.10
FIRST_MODEL_YEAR = 2017
MIN_TRAIN_ROWS = 100
RATE_TICKER = '^IRX'
HIT_WEEKS = 4

FOLDER = Path(__file__).resolve().parent
DATA_DIR = FOLDER / 'data'
RESULTS = FOLDER / 'results'
RESULT_DATA = RESULTS / 'data'
PRICE_FILE = DATA_DIR / 'prices_weekly.csv'
RATE_FILE = DATA_DIR / 'rate_weekly.csv'

DEMO = '--demo' in sys.argv
NEW = '--new' in sys.argv
QUICK = '--quick' in sys.argv
RANDOM_RUNS = 20 if QUICK else 200
BOOT_DRAWS = 500 if QUICK else 5000

_y0, _yt, _ye = pd.Timestamp(START).year, pd.Timestamp(TEST_START).year, pd.Timestamp(END_EXCLUSIVE).year
PERIODS = {'IS': f'In-sample {_y0}–{_yt - 1}',
           'OOS': f'Out-of-sample {_yt}–{_ye}',
           'FS': f'Full sample {_y0}–{_ye}'}

ASSET_COLORS = {'S&P 500': '#2b6cb0', 'Gold': '#d69e2e', 'Bitcoin': '#dd6b20'}
COLORS = {'M0': '#718096', 'Q1': '#2f855a', 'Q2': '#c53030', 'Q3': '#2c7a7b', 'Q4': '#b7791f',
          'rule': '#805ad5'}
NAMES = {'M0': 'M0 Buy & Hold', 'Q1': 'Q1 Monthly rebalancing', 'Q2': 'Q2 ML timing',
         'Q3': 'Q3 ML weights', 'Q4': 'Q4 ML weights + timing'}
NAMES.update({'Q1G': 'Q1 + guardrail (control)', 'Q3G': 'Q3 + guardrail (control)'})
PREFIX = {'M0': 'model0', 'Q1': 'quadrant1', 'Q2': 'quadrant2', 'Q3': 'quadrant3', 'Q4': 'quadrant4',
          'Q1G': 'quadrant1_guardrail', 'Q3G': 'quadrant3_guardrail'}
INPUT = {}


def check_prices(prices, full_range=False):
    prices = prices.sort_index()
    if list(prices.columns) != ASSETS:
        raise ValueError('Unexpected asset columns.')
    if prices.isna().any().any() or (prices <= 0).any().any():
        raise ValueError('Missing or non-positive prices.')
    if not (prices.index.weekday == 4).all():
        raise ValueError('Weekly prices must be dated on Fridays.')
    if (prices.index.to_series().diff().dropna() != pd.Timedelta(days=7)).any():
        raise ValueError('Weekly prices have gaps.')
    if full_range:
        first = pd.Timestamp(START) + pd.offsets.Week(weekday=4)
        last = pd.Timestamp(END_EXCLUSIVE) - pd.offsets.Week(weekday=4)
        if prices.index[0] != first or prices.index[-1] != last:
            raise ValueError(f'Price file covers {prices.index[0].date()}–{prices.index[-1].date()}, '
                             f'expected {first.date()}–{last.date()}. Use --new.')
    return prices


def _limit(prices):
    prices = prices.loc[(prices.index >= START) & (prices.index < END_EXCLUSIVE)]
    return check_prices(prices, full_range=True)


def load_prices():
    if DEMO:
        rng = np.random.default_rng(42)
        dates = pd.date_range('2015-01-02', '2026-10-02', freq='W-FRI')
        r = rng.normal([.002, .001, .006], [.022, .020, .09], (len(dates), 3))
        return _limit(pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=dates, columns=ASSETS))
    if PRICE_FILE.exists() and not NEW:
        return _limit(pd.read_csv(PRICE_FILE, index_col=0, parse_dates=True))
    import yfinance as yf
    raw = yf.download(list(TICKERS), start=START, end=END_EXCLUSIVE, auto_adjust=True,
                      progress=False, threads=False)
    if raw.empty:
        raise ValueError('Yahoo Finance returned no data.')
    weekly = raw['Close'][list(TICKERS)].rename(columns=TICKERS).resample('W-FRI').last()
    weekly = _limit(weekly.loc[weekly.index < END_EXCLUSIVE])
    DATA_DIR.mkdir(exist_ok=True)
    weekly.to_csv(PRICE_FILE)
    print(f'Prices downloaded and saved in {PRICE_FILE.name}')
    return weekly


def load_rate(prices):
    if DEMO:
        year = prices.index.year
        annual = pd.Series(np.select([year <= 2017, year <= 2019, year <= 2021], [.005, .02, .002], .045),
                           index=prices.index)
    elif RATE_FILE.exists() and not NEW:
        annual = pd.read_csv(RATE_FILE, index_col=0, parse_dates=True).iloc[:, 0]
    else:
        import yfinance as yf
        raw = yf.download(RATE_TICKER, start=START, end=END_EXCLUSIVE, auto_adjust=False,
                          progress=False, threads=False)
        close = raw['Close']
        close = close.iloc[:, 0] if isinstance(close, pd.DataFrame) else close
        annual = (close / 100).resample('W-FRI').last().reindex(prices.index).ffill().bfill()
        annual.name = 'rate p.a. (^IRX)'
        DATA_DIR.mkdir(exist_ok=True)
        annual.to_frame().to_csv(RATE_FILE)
    annual = annual.reindex(prices.index)
    if annual.isna().any() or (annual < -0.01).any() or (annual > 0.2).any():
        raise ValueError('Interest rate file incomplete or invalid – use --new.')
    return (1 + annual) ** (1 / 52) - 1


def load_data():
    prices = load_prices()
    rate = load_rate(prices)
    print('DATA: ' + ('SIMULATED – NOT for the thesis!' if DEMO else
                      'Yahoo Finance, adjusted weekly closes (dividends included)'))
    RESULT_DATA.mkdir(parents=True, exist_ok=True)
    INPUT['fingerprint'] = fingerprint(prices, rate)
    return prices, rate


def fingerprint(prices, rate):
    import hashlib
    text = prices.round(8).to_csv() + rate.round(12).to_csv()
    return hashlib.md5(text.encode()).hexdigest()[:12]


def split_periods(prices):
    test = pd.Timestamp(TEST_START)
    return {'IS': prices.loc[prices.index < test], 'OOS': prices.loc[prices.index >= test], 'FS': prices}


def buy_and_hold(prices):
    amounts = prices.div(prices.iloc[0]).mul(BASE_WEIGHTS * START_CAPITAL)
    value = amounts.sum(axis=1)
    return {'value': value, 'weights': amounts.div(value, axis=0), 'trades': pd.DataFrame()}


def rebalance(value, amounts, target):
    net = value
    for _ in range(100):
        new = value - COST_RATE * np.abs(net * target - amounts).sum()
        if abs(new - net) < 1e-10:
            break
        net = new
    traded = np.abs(new * target - amounts).sum()
    costs = COST_RATE * traded
    return value - costs, traded, costs


def last_friday_of_month(date):
    return (date + pd.Timedelta(days=7)).month != date.month


def model_year(date):
    return (date + pd.Timedelta(days=7)).year


def guardrail_weights(w, chosen):
    drift = np.abs(w - chosen).max()
    return w + (1 - GUARDRAIL_BACK / drift) * (chosen - w)


def net_after(value, amounts, target, t, p):
    """Value HIT_WEEKS after a trade if it is made (after costs); compared with not trading."""
    net = rebalance(value, amounts, target)[0]
    return (net * target * p[t + HIT_WEEKS] / p[t]).sum()


def simulate(prices, decide, guardrail=False):
    prices = check_prices(prices)
    p, dates = prices.to_numpy(), prices.index
    units = START_CAPITAL * BASE_WEIGHTS / p[0]
    last_set, order = BASE_WEIGHTS.copy(), None
    values, weights, targets, probs, trades = [], [], [], [], []
    for t, date in enumerate(dates):
        amounts = units * p[t]
        value = amounts.sum()
        if order is not None and order[1] == 'guardrail':
            w_now = amounts / value
            order = (None if np.abs(w_now - last_set).max() <= GUARDRAIL_BACK else
                     (guardrail_weights(w_now, last_set), 'guardrail', order[2]))
        if order is not None:
            target, reason, signal_date = order
            net, traded, costs = rebalance(value, amounts, target)
            log = {'date': date.date(), 'signal_date': signal_date.date(), 'reason': reason,
                   'value_before': value, 'traded_usd': traded, 'turnover': traded / 2 / value,
                   'costs_usd': costs}
            log.update({f'before {a}': x for a, x in zip(ASSETS, amounts / value)})
            log.update({f'target {a}': x for a, x in zip(ASSETS, target)})
            log['pays'] = (np.nan if t + HIT_WEEKS >= len(dates) else   # did this trade pay after 4 weeks?
                           float(net_after(value, amounts, target, t, p) > (amounts * p[t + HIT_WEEKS] / p[t]).sum()))
            trades.append(log)
            units = net * target / p[t]
            if not np.isclose((units * p[t]).sum() + costs, value, rtol=0, atol=1e-6):
                raise AssertionError(f'Balance check failed on {date.date()}')
            if reason != 'guardrail':
                last_set = target.copy()
            amounts, value, order = units * p[t], net, None
        w = amounts / value
        target, trade, prob = decide(date, w)
        target = np.asarray(target, dtype=float)
        if trade:
            order = (target, trade if isinstance(trade, str) else 'ML', date)
        elif guardrail and np.abs(w - last_set).max() > GUARDRAIL:
            order = (None, 'guardrail', date)
        values.append(value)
        weights.append(w)
        targets.append(target)
        probs.append(prob)
    return {'value': pd.Series(values, index=dates), 'weights': pd.DataFrame(weights, dates, ASSETS),
            'targets': pd.DataFrame(targets, dates, ASSETS), 'probs': pd.Series(probs, index=dates),
            'trades': pd.DataFrame(trades)}


def monthly_rule(target=BASE_WEIGHTS):
    return lambda date, w: (target, 'monthly' if last_friday_of_month(date) else False, np.nan)


def train_yearly(rows, features, target, make_model, last_year, classification=True):
    models = {}
    for year in range(FIRST_MODEL_YEAR, last_year + 1):
        train = rows[rows['label_end'] < pd.Timestamp(f'{year}-01-01')]
        if len(train) < MIN_TRAIN_ROWS or (classification and train[target].nunique() < 2):
            continue
        models[year] = make_model().fit(train[features].to_numpy(), train[target].to_numpy())
        models[year].last_label_end_ = train['label_end'].max()
    return models


def check_label_timing(models, dates, name):
    lines = []
    for year, model in sorted(models.items()):
        used = [d for d in dates if model_year(d) == year]
        if not used:
            continue
        first, last_label = used[0], model.last_label_end_
        if last_label > first:
            raise AssertionError(f'{name}: model {year} learned a label ending {last_label.date()}, '
                                 f'but is already used on {first.date()}')
        lines.append(f'{name} model {year}: last label ended {last_label.date()}, first used for the '
                     f'signal of {first.date()} (trade {(first + pd.Timedelta(days=7)).date()}) – OK')
    return lines


def metrics(value, rate, trades=None):
    r = value.pct_change().dropna()
    years = (value.index[-1] - value.index[0]).days / 365.25
    excess = r - rate.shift(1).reindex(r.index)
    downside = np.sqrt(np.mean(np.minimum(excess.to_numpy(), 0) ** 2)) * np.sqrt(52)
    cagr = (value.iloc[-1] / START_CAPITAL) ** (1 / years) - 1
    max_dd = (value / value.cummax() - 1).min()
    n = 0 if trades is None or trades.empty else len(trades)
    return {'Total return (%)': (value.iloc[-1] / START_CAPITAL - 1) * 100,
            'Annual return (%)': cagr * 100,
            'Volatility (%)': r.std(ddof=1) * np.sqrt(52) * 100,
            'Max drawdown (%)': max_dd * 100,
            'Sharpe ratio': excess.mean() / excess.std(ddof=1) * np.sqrt(52),
            'Sortino ratio': excess.mean() * 52 / downside,
            'Calmar ratio': cagr / abs(max_dd),
            'Rebalancings': n,
            'Trades per year': n / years,
            'Hit rate (%)': (trades['pays'].mean() * 100 if n and 'pays' in trades and trades['pays'].notna().any()
                             else np.nan),
            'by guardrail': int((trades['reason'] == 'guardrail').sum()) if n else 0,
            'Turnover p.a. (%)': trades['turnover'].sum() / years * 100 if n else 0.0,
            'Trading costs (USD)': trades['costs_usd'].sum() if n else 0.0,
            'Final value (USD)': value.iloc[-1]}


def sharpe(value, rate):
    r = value.pct_change().dropna()
    excess = r - rate.shift(1).reindex(r.index)
    return excess.mean() / excess.std(ddof=1) * np.sqrt(52)


def usd(x):
    return f'{x:,.0f}'.replace(',', "'")


TABLE_ROWS = [('Total return (%)', '{:.2f}', +1), ('Annual return (%)', '{:.2f}', +1), ('Volatility (%)', '{:.2f}', -1),
              ('Max drawdown (%)', '{:.2f}', +1), ('Sharpe ratio', '{:.2f}', +1),
              ('Rebalancings', '{:.0f}', 0), ('Trades per year', '{:.1f}', 0),
              ('Hit rate (%)', '{:.0f}', +1), ('Trading costs (USD)', 'usd', 0),
              ('Final value (USD)', 'usd', +1)]


def fmt(x, form):
    if isinstance(x, str):
        return x
    if isinstance(x, float) and np.isnan(x):
        return '–'
    return usd(x) if form == 'usd' else form.format(x)


MONEY = FuncFormatter(lambda x, _: f'{x / 1e6:.1f} M' if x >= 1e6 else f'{x / 1000:,.0f}k'.replace(',', "'"))


def style(ax):
    ax.grid(alpha=.25)
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)


def log_axis(ax, formatter=MONEY):
    ax.set_yscale('log')
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 1.5, 2, 3, 5, 7)))
    ax.yaxis.set_major_formatter(formatter)
    ax.yaxis.set_minor_formatter(NullFormatter())


def test_line(ax, text=True):
    ax.axvline(pd.Timestamp(TEST_START), color='black', ls=':', lw=1)
    if text:
        ax.text(pd.Timestamp(TEST_START), 1.0, ' test →', transform=ax.get_xaxis_transform(),
                fontsize=8.5, va='top')


def composition(ax, weights, title):
    ax.stackplot(weights.index, *[weights[a] for a in ASSETS], labels=ASSETS,
                 colors=[ASSET_COLORS[a] for a in ASSETS], alpha=.9)
    for y in [.5, .8]:
        ax.axhline(y, color='white', lw=1.1, ls='--')
    ax.set_ylim(0, 1)
    ax.set_xlim(weights.index[0], weights.index[-1])
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylabel('Share of portfolio')
    ax.set_title(title, loc='left', fontsize=10.5, fontweight='bold')
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)


def fig_vs_buyhold(results, bh, short, prefix):
    fig, axes = plt.subplots(3, 1, figsize=(11, 10.5))
    for ax, key in zip(axes, PERIODS):
        ax.plot(results[key]['value'], color=COLORS[short], lw=1.6, label=NAMES[short])
        ax.plot(bh[key]['value'], color=COLORS['M0'], lw=1.3, ls='--', label=NAMES['M0'])
        log_axis(ax)
        ax.set_title(PERIODS[key], loc='left', fontsize=10.5, fontweight='bold')
        ax.set_ylabel('Portfolio value (USD)')
        ax.legend(loc='upper left', fontsize=9)
        style(ax)
    fig.suptitle(f'{NAMES[short]} vs. Buy & Hold (start 100\'000 USD, log scale)', fontsize=12,
                 fontweight='bold')
    fig.tight_layout()
    fig.savefig(RESULTS / f'{prefix}_B_vs_bh.png', dpi=150)
    plt.close(fig)


def table_png(table, directions, path, note, color):
    groups = list(dict.fromkeys(p for p, _ in table.columns))
    cols = list(table.columns)
    n_rows = len(table)
    label_in = 3.3
    fig_w = max(8.5, label_in + 1.25 * len(cols))
    fig, ax = plt.subplots(figsize=(fig_w, .36 * (n_rows + 4)))
    ax.set_xlim(0, 1)
    ax.set_ylim(n_rows + 2.6, -.95)
    ax.axis('off')
    left = label_in / fig_w
    width = (1 - left) / len(cols)
    for i, g in enumerate(groups):
        idx = [k for k, c in enumerate(cols) if c[0] == g]
        x0 = left + idx[0] * width
        ax.add_patch(plt.Rectangle((x0 + .003, -.9), width * len(idx) - .006, 2.15, color=color,
                                   alpha=.10 + .08 * i, lw=0))
        ax.text(x0 + width * len(idx) / 2, -.2, PERIODS.get(g, g).replace(' 20', '\n20', 1), ha='center', va='center',
                fontsize=9.5, fontweight='bold')
        for k in idx:
            ax.text(left + (k + .92) * width, .85, cols[k][1], ha='right', va='center', fontsize=9,
                    fontweight='bold', color='#4a5568')
    ax.plot([0, 1], [1.35, 1.35], color='black', lw=1)
    for r, (row, values) in enumerate(table.iterrows()):
        y = r + 2
        ax.text(.01, y, row, fontsize=9.5, va='center')
        best = set()
        d = directions.get(row, 0)
        for g in groups:
            idx = [k for k, c in enumerate(cols) if c[0] == g]
            nums = [_num(values.iloc[k]) for k in idx]
            if d and None not in nums and len(set(nums)) > 1:
                best.add(idx[int(np.argmax([v * d for v in nums]))])
        for k in range(len(cols)):
            ax.text(left + (k + .92) * width, y, values.iloc[k], ha='right', va='center', fontsize=9.5,
                    fontweight='bold' if k in best else 'normal')
        ax.plot([0, 1], [y + .5, y + .5], color='#e2e8f0', lw=.6)
    ax.plot([0, 1], [n_rows + 1.5, n_rows + 1.5], color='black', lw=1)
    ax.text(.01, n_rows + 2.2, note, fontsize=7.8, color='#4a5568', va='center')
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def _num(text):
    try:
        return float(str(text).replace("'", ''))
    except ValueError:
        return None


def model_table(short, results, bh, rate, extra=None):
    prefix = PREFIX[short]
    out, full = {}, {}
    for key in PERIODS:
        for col, res in [(short, results[key]), ('B&H', bh[key])]:
            m = metrics(res['value'], rate, res['trades'])
            full[(key, col)] = m
            column = {label: fmt(m[label], form) for label, form, _ in TABLE_ROWS}
            if extra:
                rows = extra(results[key])
                column.update(rows if col == short else {k: '–' for k in rows})
            out[(key, col)] = column
    table = pd.DataFrame(out)
    pd.DataFrame(full).to_csv(RESULT_DATA / f'{prefix}_all_metrics.csv', encoding='utf-8-sig')
    table.to_csv(RESULTS / f'{prefix}_table.csv', encoding='utf-8-sig')
    note = ('Bold = better value in the period. Every period starts with 100\'000 USD at 50/30/20. '
            'Costs: 0.1 % of the traded amount. Sharpe: excess return over 3-month US T-bills.'
            f'\nHit rate: share of trades that left more money {HIT_WEEKS} weeks later than not trading (after costs).')
    if short in ('Q2', 'Q3', 'Q4'):
        note += ('\nML models are retrained every January with data known at that time (walk-forward). '
                 f'Before {FIRST_MODEL_YEAR} there is no model yet and the strategy follows Q1.')
    table_png(table, {label: d for label, _, d in TABLE_ROWS}, RESULTS / f'{prefix}_table.png', note,
              COLORS[short])
    print(f'\n=== {NAMES[short]} vs. Buy & Hold ===')
    print(table.to_string())
    return table


def save_runs(short, results):
    for key, res in results.items():
        res['value'].rename(short).to_frame().to_csv(RESULT_DATA / f'{PREFIX[short]}_values_{key}.csv')
        res['trades'].to_csv(RESULT_DATA / f'{PREFIX[short]}_trades_{key}.csv', index=False)
    (RESULT_DATA / f'{PREFIX[short]}_input.txt').write_text(INPUT.get('fingerprint', '?'))


def robustness(periods, rate, make, settings, main):
    """Appendix: the same model with other settings that were fixed in advance (no retraining).
    Shows whether the result depends on one lucky setting. The main results are NOT chosen from this."""
    out = {}
    for s in settings:
        r = {k: simulate(periods[k], *make(s)) for k in ('IS', 'OOS')}
        m = {k: metrics(r[k]['value'], rate, r[k]['trades']) for k in r}
        out[f'{s}' + (' (main)' if s == main else '')] = {
            'Sharpe IS': m['IS']['Sharpe ratio'], 'Sharpe OOS': m['OOS']['Sharpe ratio'],
            'Total return OOS (%)': m['OOS']['Total return (%)'], 'Rebalancings OOS': m['OOS']['Rebalancings'],
            'Hit rate OOS (%)': m['OOS']['Hit rate (%)']}
    return pd.DataFrame(out).T


def signals_by_year(trades):
    """When does the strategy act? Trades per year by reason and the share that paid after HIT_WEEKS."""
    if trades.empty:
        return pd.DataFrame()
    t = trades.assign(year=pd.to_datetime(trades['date']).dt.year)
    out = t.pivot_table(index='year', columns='reason', values='pays', aggfunc='size', fill_value=0)
    out['total'] = out.sum(axis=1)
    out[f'paid after {HIT_WEEKS} w (%)'] = (t.groupby('year')['pays'].mean() * 100).round(0)
    return out


def write_report(short, lines):
    path = RESULT_DATA / f'{PREFIX[short]}_report.txt'
    path.write_text('\n'.join(lines), encoding='utf-8')
    print(f'Report: {path.relative_to(FOLDER)}')


TIMELINE = [
    'Order of events every Friday: 1) close prices known, 2) the order of last Friday is executed at this',
    '  close, 3) features are calculated and the signal for next Friday is generated after this close.',
    'Year boundary: the signal of Fri 30 Dec 2022 is generated after that close with the 2023 model, which',
    '  only learned labels that ended by 30 Dec 2022; it is executed on Fri 6 Jan 2023 (full-sample run).',
    'Separate periods: the out-of-sample run starts fresh on Fri 6 Jan 2023 at 50/30/20. The signal of',
    '  30 Dec 2022 is NOT carried over; the first signal is generated after the close of 6 Jan 2023',
    '  (executed 13 Jan 2023). The same holds for every model, so all start the test identically.']


def engine_self_test():
    dates = pd.date_range('2020-01-03', periods=10, freq='W-FRI')
    flat = pd.DataFrame(100.0, index=dates, columns=ASSETS)
    never = lambda d, w: (BASE_WEIGHTS, False, np.nan)
    res = simulate(flat, never, guardrail=True)
    assert np.allclose(res['value'], START_CAPITAL) and res['trades'].empty, 'test 1'
    p2 = flat.copy()
    p2.loc[dates[1]:, 'Bitcoin'] = 200.0
    assert simulate(p2, never, guardrail=True)['trades'].empty, 'test 2'
    p3 = flat.copy()
    p3.loc[dates[1]:, 'Bitcoin'] = 300.0
    res = simulate(p3, never, guardrail=True)
    tr = res['trades']
    assert len(tr) == 1 and tr['reason'].iloc[0] == 'guardrail', 'test 3a'
    assert np.isclose(np.abs(res['weights'].iloc[2] - BASE_WEIGHTS).max(), GUARDRAIL_BACK), 'test 3d: only back to 10 pp'
    p3e = p3.copy()
    p3e.loc[dates[4]:, 'Bitcoin'] = 400.0
    tr = simulate(p3e, never, guardrail=True)['trades']
    assert len(tr) == 2 and (tr['reason'] == 'guardrail').all(), 'test 3e: reference = last chosen target'
    p3f = p3.copy()
    p3f.loc[dates[2]:, 'Bitcoin'] = 100.0
    assert simulate(p3f, never, guardrail=True)['trades'].empty, 'test 3f: recalculated on execution day'
    assert tr['date'].iloc[0] == dates[2].date(), 'test 3b'
    assert np.isclose(tr['costs_usd'].iloc[0], COST_RATE * tr['traded_usd'].iloc[0]), 'test 3c'
    assert simulate(p3, never, guardrail=False)['trades'].empty, 'test 4'
    tr = simulate(p3, monthly_rule())['trades']
    first = [d.date() for d0, d in zip(dates[:-1], dates[1:]) if d.month != d0.month]
    assert list(tr['date']) == first, 'test 5'
    assert model_year(pd.Timestamp('2022-12-30')) == 2023 and model_year(pd.Timestamp('2022-12-23')) == 2022, 'test 5b'
    print('Self-test engine OK (costs, execution one week later, guardrail 15 pp, monthly rule).')
    print(f'Guardrail: fires above {GUARDRAIL:.0%} market drift from the last chosen target, moves back only '
          f'to {GUARDRAIL_BACK:.0%} (calculated on the execution Friday).')


HORIZON = 13
TILT = 0.10
ZSCORE_WEEKS, ZSCORE_MIN = 104, 26
FEATURES = ['mom_4w', 'mom_13w', 'mom_26w', 'vol_13w', 'dist_ema20w', 'rsi_14w']
RF = dict(n_estimators=300, max_depth=4, min_samples_leaf=20, max_samples=0.5, max_features='sqrt',
          random_state=42, n_jobs=1)


def raw_features(prices):
    r = np.log(prices).diff()
    delta = prices.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    return {'mom_4w': prices.pct_change(4), 'mom_13w': prices.pct_change(13),
            'mom_26w': prices.pct_change(26), 'vol_13w': r.rolling(13).std() * np.sqrt(52),
            'dist_ema20w': prices / prices.ewm(span=20, adjust=False).mean() - 1,
            'rsi_14w': 100 - 100 / (1 + gain / loss)}


def relative_features(prices):
    out = {}
    for name, f in raw_features(prices).items():
        roll = f.rolling(ZSCORE_WEEKS, min_periods=ZSCORE_MIN)
        z = (f - roll.mean()) / roll.std()
        out[name] = z.sub(z.mean(axis=1), axis=0)
    return out


def build_rows(prices):
    feats = relative_features(prices)
    p, dates = prices.to_numpy(), prices.index
    growth = np.full_like(p, np.nan)
    end = pd.Series(pd.NaT, index=dates)
    for t in range(len(dates) - 1 - HORIZON):
        growth[t] = p[t + 1 + HORIZON] / p[t + 1]
        end.iloc[t] = dates[t + 1 + HORIZON]
    rel = growth - growth.mean(axis=1, keepdims=True)
    parts = []
    for i, a in enumerate(ASSETS):
        part = pd.DataFrame({f: feats[f][a] for f in FEATURES}, index=dates)
        part['asset'], part['rel'], part['label_end'] = a, rel[:, i], end
        parts.append(part)
    rows = pd.concat(parts).sort_index(kind='stable')
    complete = rows[FEATURES].notna().all(axis=1).groupby(level=0).transform('all')
    return rows[complete]


def ml_scores(prices):
    rows = build_rows(prices)
    models = train_yearly(rows.dropna(subset=['rel']), FEATURES, 'rel',
                            lambda: RandomForestRegressor(**RF), prices.index[-1].year,
                            classification=False)
    years = model_year(rows.index)
    rows = rows.assign(score=np.nan)
    for year, model in models.items():
        mask = years == year
        rows.loc[mask, 'score'] = model.predict(rows.loc[mask, FEATURES].to_numpy())
    wide = rows.pivot_table(index=rows.index, columns='asset', values='score')[ASSETS].dropna()
    return dict(zip(wide.index, wide.to_numpy())), rows, models


def rank_tilt(score, tilt=TILT):
    target = BASE_WEIGHTS.copy()
    if score is None or np.ptp(score) < 1e-12:
        return target
    order = np.argsort(-np.asarray(score), kind='stable')
    target[order[0]] += tilt
    target[order[-1]] -= tilt
    return target


def ml_target_table(prices, scores):
    rows = []
    for d in prices.index:
        s = scores.get(d)
        rows.append(list(np.full(3, np.nan) if s is None else s) + list(rank_tilt(s)))
    return pd.DataFrame(rows, prices.index, [f'score {a}' for a in ASSETS] + [f'target {a}' for a in ASSETS])


def make_decide(scores, tilt=TILT):
    state = {'target': BASE_WEIGHTS.copy()}

    def decide(date, w):
        if last_friday_of_month(date):
            state['target'] = rank_tilt(scores.get(date), tilt)
            return state['target'], 'monthly', np.nan
        return state['target'], False, np.nan
    return decide


def forecast_quality(rows, dates=None):
    r = rows.dropna(subset=['score', 'rel'])
    r = r[[last_friday_of_month(d) for d in r.index]]
    if dates is not None:
        r = r[(r.index >= dates[0]) & (r.index <= dates[-1])]
    s = r.pivot_table(index=r.index, columns='asset', values='score')[ASSETS]
    y = r.pivot_table(index=r.index, columns='asset', values='rel')[ASSETS]
    if s.empty:
        return {'months': 0, 'IC': np.nan, '#1 correct (%)': np.nan, 'Bitcoin #1 (%)': np.nan}
    ic = s.rank(axis=1).corrwith(y.rank(axis=1), axis=1, method='pearson').fillna(0)
    return {'months': len(s), 'IC': ic.mean(),
            '#1 correct (%)': (s.to_numpy().argmax(1) == y.to_numpy().argmax(1)).mean() * 100,
            'Bitcoin #1 (%)': (s.to_numpy().argmax(1) == 2).mean() * 100}


def figure_model(res):
    fig, axes = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True, gridspec_kw={'height_ratios': [3, 2]})
    composition(axes[0], res['weights'], 'Q3: every month to the weights proposed by the ML')
    axes[0].legend(loc='upper left', ncol=3, fontsize=9, framealpha=.9)
    ax = axes[1]
    for i, a in enumerate(ASSETS):
        ax.step(res['targets'].index, (res['targets'][a] - BASE_WEIGHTS[i]) * 100, where='post',
                color=ASSET_COLORS[a], lw=1.4, label=a)
    ax.axhline(0, color='black', lw=.8)
    ax.set_ylim(-TILT * 100 - 4, TILT * 100 + 4)
    ax.set_ylabel('ML target minus\n50/30/20 (pp)')
    ax.set_xlabel('Date')
    ax.set_title('ML proposal: best asset +10 pp, worst asset -10 pp', loc='left', fontsize=10)
    ax.legend(loc='lower left', ncol=3, fontsize=9)
    style(ax)
    for a in axes:
        test_line(a, text=a is ax)
    fig.suptitle(f'Q3: what the model does – {PERIODS["FS"]}', fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS / 'quadrant3_A_model.png', dpi=150)
    plt.close(fig)


def extra_rows(res):
    w = res['weights'].mean() * 100
    return {'Avg. weights S&P / Gold / BTC (%)': ' / '.join(f'{x:.0f}' for x in w),
            'Rank IC of the forecasts': f'{res["ic"]:.2f}' if np.isfinite(res['ic']) else '–'}


def self_test(prices):
    assert np.allclose(rank_tilt([.1, .3, .2]), [.4, .4, .2]), 'rank tilt'
    assert np.allclose(rank_tilt([.2, .2, .2]), BASE_WEIGHTS), 'equal forecasts'
    later = prices.copy()
    later.iloc[300:] *= 3
    a, b = relative_features(prices), relative_features(later)
    assert all(np.allclose(a[f].iloc[:300], b[f].iloc[:300], equal_nan=True) for f in FEATURES), 'look-ahead'
    assert np.allclose(a['mom_13w'].sum(axis=1).dropna(), 0), 'relative features sum to 0'
    flat = split_periods(prices)['IS']
    q1 = simulate(flat, monthly_rule())['value']
    assert np.allclose(simulate(flat, make_decide({}))['value'], q1), 'without forecasts Q3 = Q1'
    print('Self-test Q3 OK (rank tilt, no look-ahead, relative features, Q3 without ML = Q1).')


def main():
    engine_self_test()
    prices, rate = load_data()
    self_test(prices)
    scores, rows, models = ml_scores(prices)
    print(f'Training rows (all years): {rows["rel"].notna().sum()}; models for {min(models)}–{max(models)}')
    timing_check = check_label_timing(models, prices.index, 'Q3 weights')
    ml_target_table(prices, scores).to_csv(RESULT_DATA / 'quadrant3_ml_targets.csv')

    periods = split_periods(prices)
    q3 = {}
    for key, p in periods.items():
        q3[key] = simulate(p, make_decide(scores))
        q3[key]['ic'] = forecast_quality(rows, p.index)['IC']
    bh = {key: buy_and_hold(p) for key, p in periods.items()}
    model_table('Q3', q3, bh, rate, extra_rows)
    figure_model(q3['FS'])
    fig_vs_buyhold(q3, bh, 'Q3', 'quadrant3')
    save_runs('Q3', q3)
    signals_by_year(q3['FS']['trades']).to_csv(RESULT_DATA / f'{PREFIX["Q3"]}_signals_by_year.csv')
    save_runs('Q3G', {key: simulate(p, make_decide(scores), guardrail=True) for key, p in periods.items()})

    quality = pd.DataFrame({y: forecast_quality(rows, [pd.Timestamp(f'{y}-01-01'), pd.Timestamp(f'{y}-12-31')])
                            for y in models}).T
    test = periods['OOS']
    feats = relative_features(prices)
    momentum = {d: v for d, v in zip(feats['mom_13w'].index, feats['mom_13w'].to_numpy())
                if not np.isnan(v).any()}
    controls = {'Q3 ML weights': q3['OOS'], 'Q1 fixed 50/30/20': simulate(test, monthly_rule()),
                'momentum rule (no ML)': simulate(test, make_decide(momentum)),
                'M0 Buy & Hold': buy_and_hold(test)}
    ctrl = pd.DataFrame({k: metrics(r['value'], rate, r['trades']) for k, r in controls.items()}).T
    ctrl = ctrl[['Sharpe ratio', 'Total return (%)', 'Annual return (%)', 'Volatility (%)', 'Max drawdown (%)',
                 'Turnover p.a. (%)', 'Trading costs (USD)']]
    rnd = []
    for seed in range(RANDOM_RUNS):
        rng = np.random.default_rng(seed)
        shuffled = {d: rng.permutation(s) for d, s in scores.items()}
        rnd.append(sharpe(simulate(test, make_decide(shuffled))['value'], rate))
    share = (np.array(rnd) >= sharpe(q3['OOS']['value'], rate)).mean()
    tilts = [0.05, 0.10, 0.15]
    rob = robustness(periods, rate, lambda tl: (make_decide(scores, tl), False), tilts, TILT)
    rob.index = [f'tilt ±{t * 100:.0f} pp' + (' (main)' if t == TILT else '') for t in tilts]
    rob.to_csv(RESULT_DATA / 'quadrant3_robustness.csv')
    write_report('Q3', [
        'Q3 ML weights – appendix', '=' * 60,
        f'Features: {", ".join(FEATURES)} (relative to the average of the 3 assets)',
        f'Label: relative return over {HORIZON} weeks. Random Forest regression: {RF}',
        f'Weights: rank tilt ±{TILT * 100:.0f} pp around 50/30/20, monthly.', '',
        'Forecast quality per year on signal days (each year predicted by a model trained only on '
        'earlier years; random: IC 0, #1 correct 33 %):',
        quality.to_string(float_format=lambda x: f'{x:.2f}'), '',
        f'Controls {PERIODS["OOS"]}:', ctrl.to_string(float_format=lambda x: f'{x:.2f}'), '',
        f'Random rankings ({RANDOM_RUNS} runs, same forecasts shuffled between the assets): {share:.0%} are at '
        f'least as good as Q3 (median Sharpe {np.median(rnd):.2f}).', '',
        f'Signals per year (full-sample run; paid = better after {HIT_WEEKS} weeks than not trading, after costs):',
        signals_by_year(q3['FS']['trades']).to_string(), '',
        'Robustness (other tilts fixed in advance, no retraining; the main setting is NOT chosen from this):',
        rob.to_string(float_format=lambda x: f'{x:.2f}'), '',
        'Check: labels known before each model is used (no look-ahead):'] + timing_check + [''] + TIMELINE)
    print(f'\nForecast quality per year:\n{quality.to_string(float_format=lambda x: f"{x:.2f}")}')
    print(f'\nControls {PERIODS["OOS"]}:\n{ctrl.to_string(float_format=lambda x: f"{x:.2f}")}')
    print(f'Random rankings: {share:.0%} at least as good as Q3.')


if __name__ == '__main__':
    main()
