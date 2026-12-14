"""Appendix tests (Tables 6.5 to 6.9 and the random-seed check of Table 6.12).

All tests were run ONCE, after the main results, and did not change any main model.
To make sure that the tests use exactly the same data, engine and models as the thesis, this program
loads the six main programs from the same folder and only changes the setting that is being tested.
Run the main programs first (model0.py ... final_comparison.py), so that data/ exists.

    python3 appendix_tests.py            all tests (takes several minutes)
    python3 appendix_tests.py --only start2018,no_bitcoin
    python3 appendix_tests.py --demo     simulated prices, only to test the code

Tests (name -> table in the thesis)
  start2018    Table 6.5  Buy & Hold and Q1 started on 5 Jan 2018 instead of 2 Jan 2015
  q4_variants  Table 6.6  other feature sets for the Q4 timing model (selected only by the in-sample Sharpe)
  btc_run      Table 6.7  monthly rebalancing, but Bitcoin is not sold while it is above its 40-week average
  no_bitcoin   Table 6.8  the same programs with only S&P 500 and gold (62.5 / 37.5)
  version_b    Table 6.9  Q2 without guardrail and 13-week label, Q3 with +-20 pp tilt and 52-week momentum,
                          Q4 without guardrail, and a risk model for the Bitcoin weight
  seeds        Table 6.12   Q2, Q3 and Q4 with 20 random seeds of the Random Forest (42 and 0 ... 18)

Output: results/appendix/<test>.csv and results/appendix/appendix_report.txt
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

FOLDER = Path(__file__).resolve().parent
OUT = FOLDER / 'results' / 'appendix'
TESTS = ['start2018', 'q4_variants', 'btc_run', 'no_bitcoin', 'version_b', 'seeds']
NO_GUARDRAIL = 9.0          # a drift limit of 900 pp can never be reached = guardrail switched off
REPORT = []


def load(name):
    """A fresh, independent copy of one of the main programs (changing it does not affect other copies)."""
    spec = importlib.util.spec_from_file_location(f'{name}_{len(REPORT)}_{np.random.randint(1e9)}',
                                                  FOLDER / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def say(*lines):
    for line in lines:
        print(line)
        REPORT.append(str(line))


def save(table, name, title):
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / f'{name}.csv', encoding='utf-8-sig')
    say('', '=' * 100, title, '=' * 100, table.to_string(float_format=lambda x: f'{x:.2f}'))


# ---------------------------------------------------------------------
# Runs of the main models (same code as in the main programs)
# ---------------------------------------------------------------------
def run_q1(mod, prices, target=None):
    target = mod.BASE_WEIGHTS if target is None else target
    return {k: mod.simulate(p, mod.monthly_rule(target)) for k, p in mod.split_periods(prices).items()}


def run_q2(mod, prices, guardrail=True):
    market = mod.market_features(prices)
    targets = pd.DataFrame([mod.BASE_WEIGHTS] * len(prices), prices.index, mod.ASSETS)
    rows = mod.training_paths(prices, targets, mod.make_features(market), mod.HORIZON)
    models = mod.train_yearly(rows, mod.FEATURES, 'y', lambda: RandomForestClassifier(**mod.RF),
                              prices.index[-1].year)
    decide = mod.make_decide(models, market)
    return {k: mod.simulate(p, decide, guardrail) for k, p in mod.split_periods(prices).items()}


def run_q3(mod, prices, tilt=None):
    tilt = mod.TILT if tilt is None else tilt
    scores, rows, models = mod.ml_scores(prices)
    return {k: mod.simulate(p, mod.make_decide(scores, tilt)) for k, p in mod.split_periods(prices).items()}


def smooth(scores, weeks=4):
    """Average of the forecasts of the last `weeks` Fridays (only past forecasts are used)."""
    table = pd.DataFrame(scores).T.sort_index()
    table = table.rolling(weeks, min_periods=1).mean()
    return dict(zip(table.index, table.to_numpy()))


def run_q4(mod, prices, guardrail=True, smoothed=False):
    scores, _, _ = mod.ml_scores(prices)
    if smoothed:
        scores = smooth(scores)
    targets = mod.ml_targets(prices, scores)
    rows = mod.training_paths(prices, targets, mod.make_features(prices, targets), mod.HORIZON)
    models = mod.train_yearly(rows, mod.FEATURES, 'y', lambda: RandomForestClassifier(**mod.RF),
                              prices.index[-1].year)
    decide = mod.make_decide(models, prices, targets)
    return {k: mod.simulate(p, decide, guardrail) for k, p in mod.split_periods(prices).items()}, scores


def sharpes(mod, runs, rate):
    return {k: mod.sharpe(runs[k]['value'], rate) for k in ('IS', 'OOS', 'FS')}


def summary(mod, res, rate):
    m = mod.metrics(res['value'], rate, res['trades'])
    return {'Annual return (%)': m['Annual return (%)'], 'Sharpe': m['Sharpe ratio'],
            'Max drawdown (%)': m['Max drawdown (%)'], 'Rebalancings': m['Rebalancings']}


# ---------------------------------------------------------------------
# Table 6.5: other starting date
# ---------------------------------------------------------------------
def test_start2018(prices, rate):
    q1 = load('quadrant1')
    out = {}
    for label, start in [('2 Jan 2015 (this thesis)', prices.index[0]),
                         ('first Friday of 2018', prices.index[prices.index >= '2018-01-01'][0])]:
        p = prices.loc[start:]
        bh, mo = q1.buy_and_hold(p), q1.simulate(p, q1.monthly_rule())
        for name, res in [('Buy & Hold', bh), ('Q1 monthly', mo)]:
            out[(label + f' ({start.date()})', name)] = summary(q1, res, rate)
    save(pd.DataFrame(out).T, 'table_6_5_start2018',
         'Table 6.5: effect of the starting date (both runs end on the last Friday of the data)')


# ---------------------------------------------------------------------
# Table 6.6: variants of the Q4 timing model
# ---------------------------------------------------------------------
def q4_with_extra(prices, rate, extras, smoothed=False):
    """Q4 with additional features for the timing model (model 2). Model 1 is unchanged,
    except for 'smoothed' (forecasts averaged over 4 weeks before the rank tilt)."""
    mod = load('quadrant4')
    original = mod.make_features
    holder = {}
    btc = prices['Bitcoin']
    trend = (btc / btc.rolling(40).mean() - 1).to_numpy() * 100
    gold_vol = (prices['Gold'].pct_change().rolling(12).std() * np.sqrt(52) * 100).to_numpy()

    def make_features(p, targets):
        base = original(p, targets)
        dates = p.index

        def features(t, w):
            x = base(t, w)
            if x is None:
                return None
            if 'conviction' in extras:
                s = holder['scores'].get(dates[t])
                x['conviction'] = 0.0 if s is None else float(np.ptp(s)) * 100
            if 'btc_trend' in extras:
                if np.isnan(trend[t]):
                    return None
                x['btc_trend'] = trend[t]
            if 'gold_vol' in extras:
                x['gold_vol'] = gold_vol[t]
            return x
        return features

    mod.make_features = make_features
    mod.FEATURES = mod.FEATURES + list(extras)
    original_scores = mod.ml_scores

    def ml_scores(p):
        scores, rows, models = original_scores(p)
        holder['scores'] = smooth(scores) if smoothed else scores
        return scores, rows, models
    mod.ml_scores = ml_scores
    runs, _ = run_q4(mod, prices, smoothed=smoothed)
    return sharpes(mod, runs, rate)


def test_q4_variants(prices, rate):
    variants = [('Original (main result)', [], False),
                ('Smoothed forecasts (4-week average)', [], True),
                ('+ conviction of model 1', ['conviction'], False),
                ('+ Bitcoin trend feature', ['btc_trend'], False),
                ('Smoothing + conviction + trend', ['conviction', 'btc_trend'], True),
                ('Conviction + gold volatility', ['conviction', 'gold_vol'], False),
                ('Conviction + smoothing', ['conviction'], True)]
    out = {}
    for name, extras, smoothed in variants:
        print(f'  Q4 variant: {name} ...')
        s = q4_with_extra(prices, rate, extras, smoothed)
        out[name] = {'Sharpe IS': s['IS'], 'Sharpe OOS': s['OOS'], 'Sharpe FS': s['FS']}
    table = pd.DataFrame(out).T
    best = table['Sharpe IS'].idxmax()
    table['selected (best IS)'] = ['yes' if i == best else '' for i in table.index]
    save(table, 'table_6_6_q4_variants',
         'Table 6.6: variants of the Q4 timing model (selection only by the in-sample Sharpe)')
    say('Definitions: conviction = spread between the highest and lowest forecast of model 1 (pp); '
        'Bitcoin trend = price / 40-week average - 1; gold volatility = 12-week volatility of gold.')


# ---------------------------------------------------------------------
# Table 6.7: let Bitcoin run in uptrends
# ---------------------------------------------------------------------
def test_btc_run(prices, rate):
    q1 = load('quadrant1')
    btc = prices['Bitcoin']
    above = (btc > btc.rolling(40).mean()).to_dict()
    base = q1.BASE_WEIGHTS

    def decide(date, w):
        if not q1.last_friday_of_month(date):
            return base, False, np.nan
        if above.get(date, False) and w[2] > base[2]:
            # Bitcoin is above its 40-week average: keep its current (higher) weight,
            # bring S&P 500 and gold back to their ratio 50 : 30 within the rest
            rest = 1 - w[2]
            return np.array([rest * base[0] / (base[0] + base[1]), rest * base[1] / (base[0] + base[1]), w[2]]), \
                'monthly', np.nan
        return base, 'monthly', np.nan

    out = {'Buy & Hold': summary(q1, q1.buy_and_hold(prices), rate),
           'Q1 (monthly to 50/30/20)': summary(q1, q1.simulate(prices, q1.monthly_rule()), rate),
           'Bitcoin not sold above its 40-week average': summary(q1, q1.simulate(prices, decide), rate)}
    save(pd.DataFrame(out).T, 'table_6_7_btc_run',
         'Table 6.7: letting Bitcoin run in uptrends (monthly rebalancing, full sample)')


# ---------------------------------------------------------------------
# Table 6.8: portfolio without Bitcoin
# ---------------------------------------------------------------------
def without_bitcoin(mod):
    mod.TICKERS = {'SPY': 'S&P 500', 'GLD': 'Gold'}
    mod.ASSETS = ['S&P 500', 'Gold']
    mod.BASE_WEIGHTS = np.array([.625, .375])
    return mod


def test_no_bitcoin(prices, rate):
    fc = load('final_comparison')
    p2 = prices[['S&P 500', 'Gold']]
    results = {}
    for label, p, weights in [('With Bitcoin (50/30/20)', prices, None),
                              ('Without Bitcoin (62.5/37.5)', p2, True)]:
        q1 = load('quadrant1')
        q2 = load('quadrant2')
        q3 = load('quadrant3')
        if weights:
            for mod in (q1, q2, q3):
                without_bitcoin(mod)

            def make_features(market, q2=q2):
                m, cols = market.to_numpy(), list(market.columns)

                def features(t, w):
                    if np.isnan(m[t]).any():
                        return None
                    x = {'dev_gold': (w[1] - q2.BASE_WEIGHTS[1]) * 100}
                    x.update(zip(cols, m[t]))
                    return x
                return features
            q2.make_features = make_features
            q2.FEATURES = ['dev_gold', 'SPY_mom4', 'GLD_mom4', 'SPY_vol12', 'GLD_vol12']
        print(f'  {label} ...')
        runs = {'M0': {k: {'value': q1.buy_and_hold(x)['value']} for k, x in q1.split_periods(p).items()},
                'Q1': run_q1(q1, p), 'Q2': run_q2(q2, p), 'Q3': run_q3(q3, p)}
        sh = {m: sharpes(q1, r, rate) for m, r in runs.items()}
        col = {}
        for key in ('OOS', 'IS'):
            bh = q1.metrics(runs['M0'][key]['value'], rate)
            col[f'Buy & Hold: annual return {key} (%)'] = bh['Annual return (%)']
            col[f'Buy & Hold: max drawdown {key} (%)'] = bh['Max drawdown (%)']
        for name, a, b in [('rebalancing (Q1 - M0)', 'Q1', 'M0'), ('ML timing (Q2 - Q1)', 'Q2', 'Q1'),
                           ('ML weights (Q3 - Q1)', 'Q3', 'Q1')]:
            d, lo, hi, pval = fc.bootstrap_sharpe_diff(runs[a]['OOS']['value'], runs[b]['OOS']['value'], rate)
            col[f'Effect of {name}, Sharpe OOS'] = f'{d:+.2f}' + ('*' if lo > 0 or hi < 0 else '') + \
                f' [{lo:+.2f}, {hi:+.2f}]'
            col[f'Effect of {name}, Sharpe IS'] = f'{sh[a]["IS"] - sh[b]["IS"]:+.2f}'
        best = max(('Q1', 'Q2', 'Q3', 'M0'), key=lambda m: sh[m]['OOS'])
        col['Best model by Sharpe OOS'] = f'{best} ({sh[best]["OOS"]:.2f})'
        results[label] = col
    save(pd.DataFrame(results), 'table_6_8_no_bitcoin',
         'Table 6.8: portfolio with and without Bitcoin (* = 95 % bootstrap interval, 8-week blocks, '
         'does not contain 0)')


# ---------------------------------------------------------------------
# Table 6.9: version B and the risk model
# ---------------------------------------------------------------------
def risk_model(prices, rate, mod):
    """Bitcoin weight by forecast risk (idea of Moreira and Muir 2017).
    A Random Forest forecasts the volatility of Bitcoin over the next 13 weeks from past volatility and
    momentum. Weight of Bitcoin = 20 % x (median volatility in the training data / forecast), limited to
    10-30 %; S&P 500 and gold share the rest in the ratio 50 : 30. Monthly, same days as Q1, walk-forward
    with the same rules as the main models (retrained every January, only labels known by then)."""
    q3 = load('quadrant3')
    horizon = 13
    r = np.log(prices['Bitcoin']).diff()
    feats = pd.DataFrame({'vol4': r.rolling(4).std(), 'vol13': r.rolling(13).std(), 'vol26': r.rolling(26).std(),
                          'abs_mom4': prices['Bitcoin'].pct_change(4).abs(),
                          'mom13': prices['Bitcoin'].pct_change(13)}) * 1.0
    feats[['vol4', 'vol13', 'vol26']] *= np.sqrt(52)
    future = pd.Series(np.nan, index=prices.index)
    end = pd.Series(pd.NaT, index=prices.index)
    rv = r.to_numpy()
    for t in range(len(prices) - 1 - horizon):
        future.iloc[t] = np.std(rv[t + 2:t + 2 + horizon], ddof=1) * np.sqrt(52)   # weeks t+1 ... t+1+13
        end.iloc[t] = prices.index[t + 1 + horizon]
    rows = feats.assign(y=future, label_end=end).dropna(subset=list(feats.columns))
    cols = list(feats.columns)
    rf = dict(n_estimators=300, max_depth=4, min_samples_leaf=20, max_samples=0.5, random_state=42, n_jobs=1)
    models = q3.train_yearly(rows.dropna(subset=['y']), cols, 'y', lambda: RandomForestRegressor(**rf),
                             prices.index[-1].year, classification=False)
    reference = {y: float(np.median(rows.loc[rows['label_end'] < pd.Timestamp(f'{y}-01-01'), 'y']))
                 for y in models}
    years = q3.model_year(rows.index)
    forecast = pd.Series(np.nan, index=rows.index)
    for y, model in models.items():
        mask = years == y
        if mask.any():
            forecast[mask] = model.predict(rows.loc[mask, cols].to_numpy())
    base = mod.BASE_WEIGHTS

    def decide(date, w):
        if not mod.last_friday_of_month(date):
            return state['target'], False, np.nan
        f = forecast.get(date, np.nan)
        y = q3.model_year(date)
        if np.isnan(f) or y not in reference:
            state['target'] = base
        else:
            wb = float(np.clip(base[2] * reference[y] / f, 0.10, 0.30))
            rest = 1 - wb
            state['target'] = np.array([rest * base[0] / (base[0] + base[1]), rest * base[1] / (base[0] + base[1]), wb])
        return state['target'], 'monthly', np.nan

    out = {}
    for key, p in mod.split_periods(prices).items():
        state = {'target': base}
        out[key] = mod.simulate(p, decide)
    test = rows[(rows.index >= pd.Timestamp(mod.TEST_START))].dropna(subset=['y'])
    corr_model = np.corrcoef(forecast.loc[test.index], test['y'])[0, 1]
    corr_naive = np.corrcoef(test['vol13'], test['y'])[0, 1]
    return out, corr_model, corr_naive


def test_version_b(prices, rate):
    q1 = load('quadrant1')
    rows = {}

    def add(name, runs):
        oos, fs = (q1.metrics(runs[k]['value'], rate, runs[k]['trades']) for k in ('OOS', 'FS'))
        rows[name] = {'Annual return OOS (%)': oos['Annual return (%)'], 'Annual return FS (%)': fs['Annual return (%)'],
                      'Sharpe OOS': oos['Sharpe ratio'], 'Sharpe FS': fs['Sharpe ratio'],
                      'Max DD OOS (%)': oos['Max drawdown (%)'], 'Max DD FS (%)': fs['Max drawdown (%)']}

    print('  Q1, Q2, Q3, Q4 originals ...')
    add('Q1 (reference)', run_q1(q1, prices))
    add('Q2 original', run_q2(load('quadrant2'), prices))
    q2 = load('quadrant2')
    q2.HORIZON, q2.GUARDRAIL = 13, NO_GUARDRAIL
    print('  Q2 version B ...')
    add('Version B: Q2, no guardrail, 13-week label', run_q2(q2, prices, guardrail=False))

    add('Q3 original', run_q3(load('quadrant3'), prices))
    q3 = load('quadrant3')
    original_raw = q3.raw_features

    def raw_features(p):
        f = original_raw(p)
        f['mom_52w'] = p.pct_change(52)
        return f
    q3.raw_features = raw_features
    q3.FEATURES = q3.FEATURES + ['mom_52w']
    print('  Q3 version B ...')
    add('Version B: Q3, +-20 pp tilt, 52-week momentum added', run_q3(q3, prices, tilt=0.20))

    print('  Q4 original and version B ...')
    add('Q4 original', run_q4(load('quadrant4'), prices)[0])
    q4 = load('quadrant4')
    q4.GUARDRAIL = NO_GUARDRAIL
    add('Version B: Q4, no guardrail', run_q4(q4, prices, guardrail=False)[0])

    print('  risk model ...')
    runs, c_model, c_naive = risk_model(prices, rate, q1)
    add('Risk model (Bitcoin weight by forecast volatility)', runs)
    save(pd.DataFrame(rows).T, 'table_6_9_version_b',
         'Table 6.9: further tests run once after the main results (each version B next to its original)')
    say(f'Risk model: correlation of the forecast with the realised 13-week Bitcoin volatility out-of-sample '
        f'{c_model:.2f}, simple past 13-week volatility {c_naive:.2f}.')


# ---------------------------------------------------------------------
# Section 4.3: random seed
# ---------------------------------------------------------------------
def test_seeds(prices, rate):
    out = {}
    for seed in [42] + list(range(19)):          # 20 seeds: the main seed 42 and 0 ... 18
        print(f'  seed {seed} ...')
        q2, q3, q4 = load('quadrant2'), load('quadrant3'), load('quadrant4')
        q2.RF = {**q2.RF, 'random_state': seed}
        q3.RF = {**q3.RF, 'random_state': seed}
        q4.RF = {**q4.RF, 'random_state': seed}
        q4.Q3_RF = {**q4.Q3_RF, 'random_state': seed}
        row = {}
        for name, runs in [('Q2', run_q2(q2, prices)), ('Q3', run_q3(q3, prices)), ('Q4', run_q4(q4, prices)[0])]:
            s = sharpes(q2, runs, rate)
            row[f'{name} Sharpe OOS'], row[f'{name} Sharpe FS'] = s['OOS'], s['FS']
        out[f'seed {seed}' + (' (main)' if seed == 42 else '')] = row
    table = pd.DataFrame(out).T
    table.loc['range (max - min)'] = table.max() - table.min()
    save(table, 'seeds', 'Random seed of the Random Forest (Section 4.3): same models, only the seed changes')


def main():
    only = next((a.split('=', 1)[1] if '=' in a else sys.argv[sys.argv.index(a) + 1]
                 for a in sys.argv if a.startswith('--only')), None)
    tests = TESTS if only is None else [t.strip() for t in only.split(',')]
    base = load('quadrant1')
    prices, rate = base.load_data()
    say(f'Appendix tests – data fingerprint {base.INPUT.get("fingerprint")}, '
        f'{"SIMULATED (code test only)" if base.DEMO else "Yahoo Finance"}; '
        f'{prices.index[0].date()} to {prices.index[-1].date()}')
    for name in tests:
        print(f'\n>>> {name}')
        globals()[f'test_{name}'](prices, rate)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'appendix_report.txt').write_text('\n'.join(REPORT), encoding='utf-8')
    print(f'\nSaved in {OUT.relative_to(FOLDER)}')


if __name__ == '__main__':
    main()
