## Can Machine Learning Improve Rebalancing?

This repository belongs to my Maturitätsarbeit at Kantonsschule Hohe Promenade (2026/2027,
supervisor: Timo Schenk). It contains the programs I wrote for the practical part of the thesis.

## What the thesis is about

I start with a simple portfolio: 50% US stocks (S&P 500), 30% gold and 20% Bitcoin. Over time these
weights drift, because the three assets rise and fall at different speeds. Bitcoin in particular grew
so fast that, without any adjustment, it made up almost the whole portfolio.

Rebalancing means bringing the portfolio back to its intended weights. This involves two decisions:
**when** to rebalance and **to which weights**. In my thesis I tested whether machine learning
(a Random Forest) can make these decisions better than a simple fixed rule, and whether this beats
doing nothing at all (Buy-and-Hold).

## The programs

Each program is one model of the thesis and can be run on its own.

- **model0.py** is the benchmark: the portfolio is bought once and never touched (Buy-and-Hold).
- **quadrant1.py** rebalances the portfolio back to 50/30/20 every month, without machine learning.
- **quadrant2.py** keeps the weights at 50/30/20, but a Random Forest decides *when* rebalancing is worth it.
- **quadrant3.py** rebalances every month, but a Random Forest decides *which* asset gets more or less weight.
- **quadrant4.py** combines both: the model chooses the weights and the timing.
- **final_comparison.py** puts all models side by side and tests whether the differences are real or could be chance.
- **appendix_figures.py** and **appendix_tests.py** create the figures and extra tests in the appendix
  of the thesis, for example a portfolio without Bitcoin or a different starting year.

## The data

The folder `data` contains the weekly prices of the three assets from January 2015 to October 2026 and
a US interest rate, all downloaded from Yahoo Finance. The programs always use these saved prices, so
they produce exactly the same results as in the thesis.

## The results

The folder `results` contains everything the programs produced: the tables and figures shown in the
thesis and short reports with additional checks. Each file is named after the program that made it,
for example `quadrant3_table.png` comes from `quadrant3.py`.

## Running the programs yourself

You need Python and the packages listed in `requirements.txt`. Run the programs in the order above,
from `model0.py` to `appendix_tests.py`, because the later programs use the results of the earlier
ones. The results then appear in the `results` folder.
