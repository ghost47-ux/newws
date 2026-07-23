#!/usr/bin/env python3
"""
ITER_16 Loss Analysis (automated for latest iteration)
"""
import os
import pandas as pd
import numpy as np
from collections import Counter

IS_CSV = "trading_engine/results/trades_ITER_16_LIMIT_ADJ_IS.csv"
HO_CSV = "trading_engine/results/trades_ITER_16_LIMIT_ADJ_HO.csv"

def load(path):
    df = pd.read_csv(path)
    df['win'] = df['win'].astype(bool)
    df['pnl'] = df['pnl'].astype(float)
    df['htf_slope'] = df['htf_slope'].astype(float)
    df['mfe'] = df['mfe'].astype(float)
    df['mae'] = df['mae'].astype(float)
    return df


def wr(df):
    if len(df) == 0: return 0.0
    return df['win'].mean() * 100


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    is_df = load(IS_CSV)
    print(f"IS trades: {len(is_df)}, WR={wr(is_df):.1f}%")
    losses = is_df[~is_df['win']]
    print(f"Total trades={len(is_df)}, wins={len(is_df)-len(losses)}, losses={len(losses)}")
    # Direction wrong count
    def direction_was_right(row):
        return row['mfe'] > abs(row['mae'])
    losses['dir_right'] = losses.apply(direction_was_right, axis=1)
    print(f"Direction RIGHT but lost: {losses['dir_right'].sum()} / {len(losses)}")
    # Top sub_classifiers for wrong-direction losses
    wrong = losses[~losses['dir_right']]
    print("Top sub_classifiers with wrong direction losses:")
    print(wrong['sub_classifier'].value_counts().head(10))

if __name__ == '__main__':
    main()
