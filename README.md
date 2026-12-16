# Can Machine Learning Improve Portfolio Rebalancing?

**Random Forests for Stocks, Gold and Bitcoin**

This repository belongs to my Maturitätsarbeit at Kantonsschule Hohe Promenade, Zürich (2026/2027,
supervisor: Timo Schenk). It contains all programs and data of the thesis.

## What the thesis is about

I start with a simple portfolio: 50% US stocks (S&P 500), 30% gold and 20% Bitcoin. Over time these
weights drift, because the three assets rise and fall at different speeds. Rebalancing means bringing
the portfolio back to its intended weights. This involves two decisions: **when** to rebalance and **to
which weights**. I tested whether a Random Forest can make these decisions better than a fixed monthly
rule, and whether this beats doing nothing at all (Buy-and-Hold).

## How to run the programs

Python and the packages in `requirements.txt` are needed (`pip install -r requirements.txt`).
Run the programs in this order, because the later ones use the results of the earlier ones:

| Step | Program | What it does |
|---|---|---|
| 1 | `model0.py` | Buy-and-Hold, the benchmark |
| 2 | `quadrant1.py` | fixed weights, monthly rebalancing, no machine learning |
| 3 | `quadrant2.py` | fixed weights, a Random Forest decides when to rebalance |
| 4 | `quadrant3.py` | monthly rebalancing, a Random Forest decides the weights |
| 5 | `quadrant4.py` | Random Forests decide both the weights and the timing |
| 6 | `final_comparison.py` | compares all models and tests the differences (bootstrap) |
| 7 | `quadrant3_luck_test.py` | compares Quadrant 3 with 200 random rankings |
| 8 | `appendix_figures.py` | figures that explain the Random Forest |
| 9 | `appendix_tests.py` | additional tests of the appendix (can take half an hour or more) |

A single test of step 9 can be run with, for example, `python appendix_tests.py --only start2018`.
All results are saved in the folder `results`, which is created automatically.

## Which output belongs to which table and figure

| Thesis | Program | Output in `results/` |
|---|---|---|
| Figure 3.1, Figure 3.2, Table 3.1 | `model0.py` | `model0_B_value.png`, `model0_A_weights.png`, `model0_table.png` |
| Figure 3.3, Table 3.2, Figure 3.4 | `quadrant1.py` | `quadrant1_A_weights.png`, `quadrant1_table.png`, `quadrant1_B_vs_bh.png` |
| Figure 3.5, Table 3.3, Figure 3.6 | `quadrant2.py` | `quadrant2_A_model.png`, `quadrant2_table.png`, `quadrant2_B_vs_bh.png` |
| Figure 3.7, Table 3.4, Figure 3.8 | `quadrant3.py` | `quadrant3_A_model.png`, `quadrant3_table.png`, `quadrant3_B_vs_bh.png` |
| Figure 3.9, Table 3.5, Figure 3.10 | `quadrant4.py` | `quadrant4_A_model.png`, `quadrant4_table.png`, `quadrant4_B_vs_bh.png` |
| Table 3.6, Figure 3.11 | `final_comparison.py` | `final_table.png`, `final_figure.png` |
| Section 4.4.1 (risk model, version without guardrail) | `appendix_tests.py` (`version_b`) | `appendix/section_4_4_1_version_b.csv` |
| Figure 6.1, Figure 6.2 | `appendix_figures.py` | `appendix/fig_6_1_split.png`, `appendix/fig_6_2_depth.png` |
| Tables 6.1 to 6.4 | – | settings and formulas, no calculation |
| Table 6.5 | `appendix_tests.py` (`start2018`) | `appendix/table_6_5_start2018.csv` |
| Table 6.6 | `appendix_tests.py` (`q4_variants`) | `appendix/table_6_6_q4_variants.csv` |
| Table 6.7 | `appendix_tests.py` (`btc_run`) | `appendix/table_6_7_btc_run.csv` |
| Table 6.8 | `appendix_tests.py` (`no_bitcoin`) | `appendix/table_6_8_no_bitcoin.csv` |
| Figure 6.3 | `quadrant3_luck_test.py` | `quadrant3_luck_test.png`, `data/quadrant3_luck_test.txt` |
| Table 6.9 | summary of Figure 6.3 and Tables 3.4, 6.10, 6.12, 6.13 | – |
| Table 6.10 | `final_comparison.py` | `data/final_bootstrap.csv` |
| Table 6.11 | `quadrant2.py`, `quadrant3.py`, `quadrant4.py` | `data/quadrant2_report.txt`, `data/quadrant3_report.txt`, `data/quadrant4_report.txt` |
| Table 6.12 | `appendix_tests.py` (`seeds`) | `appendix/table_6_12_seeds.csv`, all runs in `appendix/seeds.csv` |
| Table 6.13 | `quadrant3.py` | `data/quadrant3_robustness.csv` |

## The data

The folder `data` contains the weekly prices of the three assets from 2 January 2015 to 2 October 2026
and the yield of 13-week US Treasury bills, downloaded from Yahoo Finance. The programs use these saved
files, so that the results of the thesis can be reproduced.

## Use of AI

The programs were developed with the help of AI tools. Chapter 5 of the thesis describes how they were used.
