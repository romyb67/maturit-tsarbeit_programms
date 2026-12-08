from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, FuncFormatter, LogLocator, NullFormatter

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


def usd(x):
    return f'{x:,.0f}'.replace(',', "'")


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


def _num(text):
    try:
        return float(str(text).replace("'", ''))
    except ValueError:
        return None


def bootstrap_sharpe_diff(value_a, value_b, rate, block=8, draws=BOOT_DRAWS, seed=0):
    ra, rb = value_a.pct_change().dropna(), value_b.pct_change().dropna()
    rf = rate.shift(1).reindex(ra.index)
    ea, eb = (ra - rf).to_numpy(), (rb - rf).to_numpy()
    n = len(ea)
    sh = lambda e: e.mean() / e.std(ddof=1) * np.sqrt(52)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, size=(draws, int(np.ceil(n / block))))
    idx = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]
    diffs = np.array([sh(ea[i]) - sh(eb[i]) for i in idx])
    p = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return sh(ea) - sh(eb), np.percentile(diffs, 2.5), np.percentile(diffs, 97.5), p


TIMELINE = [
    'Order of events every Friday: 1) close prices known, 2) the order of last Friday is executed at this',
    '  close, 3) features are calculated and the signal for next Friday is generated after this close.',
    'Year boundary: the signal of Fri 30 Dec 2022 is generated after that close with the 2023 model, which',
    '  only learned labels that ended by 30 Dec 2022; it is executed on Fri 6 Jan 2023 (full-sample run).',
    'Separate periods: the out-of-sample run starts fresh on Fri 6 Jan 2023 at 50/30/20. The signal of',
    '  30 Dec 2022 is NOT carried over; the first signal is generated after the close of 6 Jan 2023',
    '  (executed 13 Jan 2023). The same holds for every model, so all start the test identically.']


MODELS = ['M0', 'Q1', 'Q2', 'Q3', 'Q4']
CONTROLS = ['Q1G', 'Q3G']
CONTROL = {'Q2': 'Q1G', 'Q3': 'Q1', 'Q4': 'Q3G'}
LABEL = {'Q1G': 'Q1+G', 'Q3G': 'Q3+G'}
PAIRS = [('Q1', 'M0'), ('Q2', 'M0'), ('Q3', 'M0'), ('Q4', 'M0'),
         ('Q2', 'Q1G'), ('Q3', 'Q1'), ('Q4', 'Q3G'),
         ('Q2', 'Q1'), ('Q4', 'Q3'), ('Q4', 'Q2')]
PARTIAL = '--partial' in sys.argv


def load(short, key, index):
    values = RESULT_DATA / f'{PREFIX[short]}_values_{key}.csv'
    if not values.exists():
        return None
    value = pd.read_csv(values, index_col=0, parse_dates=True).iloc[:, 0]
    if not value.index.equals(index) or not np.isclose(value.iloc[0], START_CAPITAL):
        raise ValueError(f'{values.name} does not match the price file – run {PREFIX[short]}.py again.')
    trades_file = RESULT_DATA / f'{PREFIX[short]}_trades_{key}.csv'
    trades = pd.read_csv(trades_file) if trades_file.stat().st_size > 2 else pd.DataFrame()
    return {'value': value, 'trades': trades}


def run_checks(runs, available, prices, rate):
    lines = []
    current = fingerprint(prices, rate)
    for m in available:
        path = RESULT_DATA / f'{PREFIX[m]}_input.txt'
        used = path.read_text().strip() if path.exists() else '?'
        if used != current:
            raise ValueError(f'{PREFIX[m]}.py was run with different input data – run it again.')
    lines.append(f'Same input data in all {len(available)} runs (fingerprint {current}) – OK')
    n = 0
    for key in PERIODS:
        for m in available:
            tr = runs[key][m]['trades']
            if len(tr):
                lag = pd.to_datetime(tr['date']) - pd.to_datetime(tr['signal_date'])
                if (lag != pd.Timedelta(days=7)).any():
                    raise AssertionError(f'{m} {key}: a trade was not executed one week after its signal.')
                n += len(tr)
    lines.append(f'All {n} trades executed exactly 7 days after their signal – OK')
    p3, p4 = (RESULT_DATA / f'{x}_ml_targets.csv' for x in ('quadrant3', 'quadrant4'))
    if p3.exists() and p4.exists():
        t3 = pd.read_csv(p3, index_col=0, parse_dates=True)
        t4 = pd.read_csv(p4, index_col=0, parse_dates=True)
        if not (t3.index.equals(t4.index) and
                np.allclose(t3.to_numpy(), t4.to_numpy(), rtol=0, atol=1e-12, equal_nan=True)):
            raise AssertionError('Q3 and Q4 do not use the same ML scores and target weights.')
        d3 = set(runs['OOS']['Q3']['trades']['date']) if 'Q3' in available else set()
        d4 = set(runs['OOS']['Q4']['trades']['date']) if 'Q4' in available else set()
        lines.append(f'Q3 and Q4: identical scores and target weights on all {len(t3)} Fridays – OK; '
                     f'out-of-sample they trade on {len(d3)} and {len(d4)} dates, {len(d3 & d4)} in common')
    elif not PARTIAL:
        raise FileNotFoundError('quadrant3_ml_targets.csv or quadrant4_ml_targets.csv missing.')
    lines.append('Label timing (no look-ahead, incl. the Dec 2022 / Jan 2023 boundary): see the last lines '
                 'of quadrant2_report.txt, quadrant3_report.txt and quadrant4_report.txt')
    lines += [''] + TIMELINE
    return lines


def figure(runs, models):
    fig, axes = plt.subplots(3, 1, figsize=(11, 11))
    for ax, key in zip(axes, PERIODS):
        for m in models:
            ax.plot(runs[key][m]['value'], color=COLORS[m], lw=1.3 if m == 'M0' else 1.6,
                    ls='--' if m == 'M0' else '-', label=NAMES[m])
        log_axis(ax)
        ax.set_title(PERIODS[key], loc='left', fontsize=10.5, fontweight='bold')
        ax.set_ylabel('Portfolio value (USD)')
        ax.legend(loc='upper left', fontsize=8.5)
        style(ax)
    fig.suptitle('All models: portfolio value (start 100\'000 USD, log scale)', fontsize=12, fontweight='bold')
    fig.tight_layout()
    fig.savefig(RESULTS / 'final_figure.png', dpi=150)
    plt.close(fig)


def table_png(table, path, note):
    cols = list(table.columns)
    widths = [2.3, 1.1, 1.1, 1.1, 1.0, .8, .8, 1.0, 1.25, 2.6, 3.1][:len(cols) + 1]
    x = np.concatenate([[0], np.cumsum(widths)]) / sum(widths)
    fig, ax = plt.subplots(figsize=(sum(widths) * 1.05, .42 * (len(table) + 4)))
    ax.set_xlim(0, 1)
    ax.set_ylim(len(table) + 2.4, -.8)
    ax.axis('off')
    ax.add_patch(plt.Rectangle((0, -.8), 1, 1.6, color='#c53030', alpha=.12, lw=0))
    ax.text(.005, -.45, PERIODS['OOS'] + ' (the untouched test)', fontweight='bold', fontsize=10, va='center')
    for k, col in enumerate(cols):
        ax.text(x[k + 2] - .006, .45, col.replace(' [', '\n[').replace(' (', '\n('), ha='right', va='center', fontsize=8.5,
                fontweight='bold', color='#4a5568')
    ax.plot([0, 1], [.85, .85], color='black', lw=1)
    best = {}
    for col, d in [('Total return (%)', 1), ('Return p.a. (%)', 1), ('Volatility (%)', -1), ('Max DD (%)', 1), ('Sharpe', 1),
                   ('Final value (USD)', 1)]:
        nums = [_num(v) for v in table[col]]
        best[col] = int(np.argmax([v * d for v in nums]))
    for r, (name, row) in enumerate(table.iterrows()):
        y = r + 1.5
        short = name.split()[0]
        ax.text(.005, y, name, fontsize=9.5, va='center', color=COLORS[short], fontweight='bold')
        for k, col in enumerate(cols):
            ax.text(x[k + 2] - .006, y, row[col], ha='right', va='center', fontsize=9.5,
                    fontweight='bold' if best.get(col) == r else 'normal')
        ax.plot([0, 1], [y + .5, y + .5], color='#e2e8f0', lw=.6)
    ax.plot([0, 1], [len(table) + 1, len(table) + 1], color='black', lw=1)
    ax.text(.005, len(table) + 1.8, note, fontsize=7.8, color='#4a5568', va='center')
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def main():
    prices, rate = load_data()
    periods = split_periods(prices)
    runs = {key: {m: load(m, key, p.index) for m in MODELS + CONTROLS} for key, p in periods.items()}
    available = [m for m in MODELS + CONTROLS if all(runs[k][m] is not None for k in PERIODS)]
    missing = [m for m in MODELS + CONTROLS if m not in available]
    if missing:
        text = ('Missing: ' + ', '.join(PREFIX[m] for m in missing) +
                '. Run model0.py, quadrant1.py ... quadrant4.py first (in this order).')
        if not PARTIAL or 'M0' in missing:
            raise FileNotFoundError(text)
        print(text + ' Continuing because of --partial: the results table is INCOMPLETE.')
    models = [m for m in MODELS if m in available]
    checks = run_checks(runs, available, prices, rate)
    (RESULT_DATA / 'final_checks.txt').write_text('\n'.join(checks), encoding='utf-8')
    print('\nChecks:\n  ' + '\n  '.join(checks))

    full = {(key, m): metrics(runs[key][m]['value'], rate, runs[key][m]['trades'])
            for key in PERIODS for m in available}
    pd.DataFrame(full).to_csv(RESULT_DATA / 'final_all_metrics.csv', encoding='utf-8-sig')

    oos = runs['OOS']
    boot = {}
    for a, b in PAIRS:
        if a in available and b in available:
            row = {}
            for block in (4, 8, 13):
                d, lo, hi, p = bootstrap_sharpe_diff(oos[a]['value'], oos[b]['value'], rate, block=block)
                row.update({'difference': d, f'95% interval ({block} w)': f'{lo:+.2f} to {hi:+.2f}'})
                if block == 8:
                    row.update({'low': lo, 'high': hi, 'p-value': p})
            boot[f'{a} - {b}'] = row
    boot = pd.DataFrame(boot).T
    boot.to_csv(RESULT_DATA / 'final_bootstrap.csv', encoding='utf-8-sig')

    def diff(a, b):
        if f'{a} - {b}' not in boot.index:
            return '–'
        r = boot.loc[f'{a} - {b}']
        star = '*' if r['low'] > 0 or r['high'] < 0 else ''
        return f'{r["difference"]:+.2f} [{r["low"]:+.2f}, {r["high"]:+.2f}]{star}'

    table = {}
    for m in models:
        k = full[('OOS', m)]
        table[NAMES[m]] = {
            'Total return (%)': f'{k["Total return (%)"]:.2f}', 'Return p.a. (%)': f'{k["Annual return (%)"]:.2f}', 'Volatility (%)': f'{k["Volatility (%)"]:.2f}',
            'Max DD (%)': f'{k["Max drawdown (%)"]:.2f}', 'Sharpe': f'{k["Sharpe ratio"]:.2f}',
            'Rebal.': f'{k["Rebalancings"]:.0f}', 'Costs (USD)': usd(k['Trading costs (USD)']),
            'Final value (USD)': usd(k['Final value (USD)']),
            'Δ Sharpe vs. M0 [95 %]': '–' if m == 'M0' else diff(m, 'M0'),
            'Δ Sharpe vs. control [95 %]': (f'vs. {LABEL.get(CONTROL[m], CONTROL[m])}: ' + diff(m, CONTROL[m])
                                             if m in CONTROL else '–')}
    table = pd.DataFrame(table).T
    table.to_csv(RESULTS / 'final_table.csv', encoding='utf-8-sig')
    table_png(table, RESULTS / 'final_table.png',
              'Bold = best value. Every model starts the test with 100\'000 USD at 50/30/20. Δ Sharpe: '
              f'difference with 95 % interval from a paired block bootstrap (8-week blocks, {BOOT_DRAWS} draws);\n'
              '* = interval does not contain 0. Controls isolate the ML: Q2 vs. Q1+G (Q1 with the same 15 pp '
              'guardrail), Q3 vs. Q1 (same days), Q4 vs. Q3+G (Q3 with the same guardrail).\n'
              'Sharpe: excess return over 3-month US T-bills.')
    figure(runs, models)

    print(f'\n=== {PERIODS["OOS"]} ===')
    print(table.to_string())
    print('\nBootstrap (appendix):')
    print(boot.drop(columns=['low', 'high']).to_string(formatters={'difference': '{:+.2f}'.format, 'p-value': '{:.2f}'.format}))
    print(f'\nSaved: results/final_figure.png, results/final_table.png/csv, results/data/final_all_metrics.csv, '
          'results/data/final_bootstrap.csv, results/data/final_checks.txt')


if __name__ == '__main__':
    main()
