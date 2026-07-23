#!/usr/bin/env python3
"""
ITER_10+ Comprehensive Loss Analysis
Analyzes remaining loss patterns in IS and HO trades from ITER_08 baseline.
Goal: find next systematic errors, not just filter.
"""

import sys
import os
sys.path.insert(0, '/home/runner/workspace/.pythonlibs/lib/python3.13/site-packages')

import pandas as pd
import numpy as np
from collections import Counter

IS_CSV = "trading_engine/results/trades_ITER_08_STOP_REASONING_IS.csv"
HO_CSV = "trading_engine/results/trades_ITER_08_STOP_REASONING_HO.csv"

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

def print_table(title, rows, cols, fmt=None):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print('='*70)
    if not rows:
        print("  (no data)")
        return
    df = pd.DataFrame(rows, columns=cols)
    print(df.to_string(index=False))

def section(title):
    print(f"\n{'#'*70}")
    print(f"# {title}")
    print('#'*70)

def analyze_by_group(trades, group_col, label):
    """WR and sample count by group."""
    rows = []
    for val, grp in trades.groupby(group_col):
        n = len(grp)
        w = grp['win'].sum()
        losses = grp[~grp['win']]
        avg_pnl = grp['pnl'].mean()
        avg_loss_pnl = losses['pnl'].mean() if len(losses) > 0 else 0
        rows.append({group_col: val, 'n': n, 'wins': w, 'losses': n-w,
                     'WR%': round(wr(grp), 1), 'avg_pnl': round(avg_pnl, 2),
                     'avg_loss_pnl': round(avg_loss_pnl, 2)})
    rows.sort(key=lambda r: r['n'], reverse=True)
    return rows

def direction_was_right(row):
    """Was direction correct? MFE > |MAE| implies market moved our way first."""
    return row['mfe'] > abs(row['mae'])

def analyze_dir_correctness(trades):
    """For losses: was the direction correct but timing/execution failed?"""
    losses = trades[~trades['win']].copy()
    losses['dir_right'] = losses.apply(direction_was_right, axis=1)
    dir_right = losses['dir_right'].sum()
    dir_wrong = (~losses['dir_right']).sum()
    return losses, dir_right, dir_wrong

def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    
    is_df = load(IS_CSV)
    ho_df = load(HO_CSV)
    
    # Filled trades only
    is_df = is_df[is_df['exec_status'].isin(['TP','SL','MAX_BARS'])]
    ho_df = ho_df[ho_df['exec_status'].isin(['TP','SL','MAX_BARS'])]
    
    print(f"\nIS trades: {len(is_df)}, WR={wr(is_df):.1f}%")
    print(f"HO trades: {len(ho_df)}, WR={wr(ho_df):.1f}%")
    
    for label, trades in [("IN-SAMPLE", is_df), ("HOLDOUT", ho_df)]:
        section(f"=== {label} LOSS ANALYSIS ===")
        
        losses = trades[~trades['win']].copy()
        wins   = trades[trades['win']].copy()
        
        print(f"\nTotal trades={len(trades)}, wins={len(wins)}, losses={len(losses)}")
        
        # 1. Direction correctness analysis
        losses['dir_right'] = losses.apply(direction_was_right, axis=1)
        dir_right_n = losses['dir_right'].sum()
        dir_wrong_n = (~losses['dir_right']).sum()
        print(f"\n[1] DIRECTION ANALYSIS OF LOSSES (n={len(losses)})")
        print(f"    Direction RIGHT (MFE>|MAE|) but still lost: {dir_right_n} ({100*dir_right_n/len(losses):.0f}%)")
        print(f"    Direction WRONG (|MAE|>MFE):                {dir_wrong_n} ({100*dir_wrong_n/len(losses):.0f}%)")
        
        # 2. Losses by HTF slope bucket
        print(f"\n[2] LOSSES BY HTF SLOPE BUCKET (direction × htf_slope)")
        trades['htf_bucket'] = pd.cut(trades['htf_slope'],
                                       bins=[0, 0.25, 0.40, 0.60, 0.75, 1.0],
                                       labels=['<0.25 (bear)', '0.25-0.40', '0.40-0.60', '0.60-0.75', '>0.75 (bull)'])
        for dir_ in ['LONG', 'SHORT']:
            sub = trades[trades['direction'] == dir_]
            print(f"\n  Direction={dir_} (n={len(sub)}, WR={wr(sub):.1f}%):")
            for bucket, grp in sub.groupby('htf_bucket', observed=True):
                print(f"    htf={bucket}: n={len(grp)}, WR={wr(grp):.1f}%, "
                      f"avg_pnl={grp['pnl'].mean():.2f}")
        
        # 3. Critical: LONG in bearish HTF and SHORT in bullish HTF
        print(f"\n[3] CONTRA-HTF DIRECTION LOSSES")
        contra_long  = trades[(trades['direction']=='LONG') & (trades['htf_slope'] < 0.35)]
        contra_short = trades[(trades['direction']=='SHORT') & (trades['htf_slope'] > 0.65)]
        print(f"  LONG with bearish HTF (<0.35): n={len(contra_long)}, WR={wr(contra_long):.1f}%, "
              f"avg_pnl={contra_long['pnl'].mean():.2f}")
        print(f"  SHORT with bullish HTF (>0.65): n={len(contra_short)}, WR={wr(contra_short):.1f}%, "
              f"avg_pnl={contra_short['pnl'].mean():.2f}")
        
        # Drill down: LONG + bearish HTF + sweep_reclaim=True (this was the known ITER_09 error)
        cl_reclaim = contra_long[contra_long['sweep_reclaim']==True]
        print(f"\n  Of those LONG+bearish_HTF, sweep_reclaim=True: n={len(cl_reclaim)}, WR={wr(cl_reclaim):.1f}%")
        cl_noreclaim = contra_long[contra_long['sweep_reclaim']==False]
        print(f"  Of those LONG+bearish_HTF, sweep_reclaim=False: n={len(cl_noreclaim)}, WR={wr(cl_noreclaim):.1f}%")
        
        # 4. Rejection label analysis
        print(f"\n[4] WR BY REJECTION LABEL × DIRECTION")
        for dir_ in ['LONG', 'SHORT']:
            sub = trades[trades['direction'] == dir_]
            print(f"\n  Direction={dir_}:")
            for rej_lbl, grp in sub.groupby('rejection_label'):
                if len(grp) < 3: continue
                print(f"    {rej_lbl:40s}: n={len(grp):3d}, WR={wr(grp):5.1f}%, avg_pnl={grp['pnl'].mean():7.2f}")
        
        # 5. STRONG_BULLISH_REJECTION → LONG (should be SHORT in many cases)
        sbr_long = trades[(trades['rejection_label']=='STRONG_BULLISH_REJECTION') & 
                           (trades['direction']=='LONG')]
        sbr_short = trades[(trades['rejection_label']=='STRONG_BULLISH_REJECTION') & 
                            (trades['direction']=='SHORT')]
        sbr_long_bearhtf = trades[(trades['rejection_label']=='STRONG_BULLISH_REJECTION') & 
                                    (trades['direction']=='LONG') & (trades['htf_slope'] < 0.40)]
        print(f"\n[5] STRONG_BULLISH_REJECTION ANALYSIS")
        print(f"  SBR→LONG:  n={len(sbr_long)},  WR={wr(sbr_long):.1f}%,  avg_pnl={sbr_long['pnl'].mean():.2f}")
        print(f"  SBR→SHORT: n={len(sbr_short)}, WR={wr(sbr_short):.1f}%, avg_pnl={sbr_short['pnl'].mean():.2f}")
        print(f"  SBR→LONG+bearish_HTF: n={len(sbr_long_bearhtf)}, WR={wr(sbr_long_bearhtf):.1f}%, "
              f"avg_pnl={sbr_long_bearhtf['pnl'].mean():.2f}")
        
        # Sub-analysis: SBR→LONG by sub_classifier
        if len(sbr_long) > 0:
            print(f"  SBR→LONG breakdown by sub_clf:")
            for sub_clf, grp in sbr_long.groupby('sub_classifier'):
                print(f"    {sub_clf:30s}: n={len(grp)}, WR={wr(grp):.1f}%, avg={grp['pnl'].mean():.2f}")
        
        # Also check STRONG_BEARISH_REJECTION → SHORT
        sbr2_short = trades[(trades['rejection_label']=='STRONG_BEARISH_REJECTION') & 
                             (trades['direction']=='SHORT')]
        sbr2_long  = trades[(trades['rejection_label']=='STRONG_BEARISH_REJECTION') & 
                              (trades['direction']=='LONG')]
        print(f"\n  STRONG_BEARISH_REJECTION→SHORT: n={len(sbr2_short)}, WR={wr(sbr2_short):.1f}%")
        print(f"  STRONG_BEARISH_REJECTION→LONG:  n={len(sbr2_long)}, WR={wr(sbr2_long):.1f}%")
        if len(sbr2_long) > 0:
            print(f"  [!] STRONG_BEARISH_REJECTION→LONG: these are likely wrong direction trades")
            for _, r in sbr2_long.iterrows():
                print(f"      htf={r['htf_slope']:.2f}, sub={r['sub_classifier']}, pnl={r['pnl']:.2f}, "
                      f"sweep={r['sweep_reclaim']}")

        # 6. Regime + Direction losses
        print(f"\n[6] LOSSES BY MAIN_REGIME × DIRECTION × SUB_CLF")
        grp_cols = ['main_regime', 'sub_classifier', 'direction']
        regime_dir_df = trades.groupby(grp_cols).agg(
            n=('pnl', 'count'),
            wins=('win', 'sum'),
            avg_pnl=('pnl', 'mean')
        ).reset_index()
        regime_dir_df['WR%'] = (regime_dir_df['wins'] / regime_dir_df['n'] * 100).round(1)
        regime_dir_df['avg_pnl'] = regime_dir_df['avg_pnl'].round(2)
        regime_dir_df = regime_dir_df.sort_values('WR%')
        print(regime_dir_df[regime_dir_df['n'] >= 3].to_string(index=False))
        
        # 7. Sweep + reclaim analysis
        print(f"\n[7] SWEEP+RECLAIM ANALYSIS")
        for reclaim in [True, False]:
            sub = trades[trades['sweep_reclaim'] == reclaim]
            print(f"  sweep_reclaim={reclaim}: n={len(sub)}, WR={wr(sub):.1f}%, avg_pnl={sub['pnl'].mean():.2f}")
            if reclaim and len(sub) > 0:
                for dir_, grp in sub.groupby('direction'):
                    print(f"    {dir_}: n={len(grp)}, WR={wr(grp):.1f}%, avg_pnl={grp['pnl'].mean():.2f}")
                    for ht_bucket, g2 in grp.groupby('htf_bucket', observed=True):
                        print(f"      htf={ht_bucket}: n={len(g2)}, WR={wr(g2):.1f}%, avg_pnl={g2['pnl'].mean():.2f}")
        
        # 8. MARKET execution type loss analysis
        print(f"\n[8] MARKET LOSSES DEEP DIVE")
        mkt = trades[trades['exec_type']=='MARKET']
        mkt_losses = mkt[~mkt['win']]
        print(f"  MARKET trades: n={len(mkt)}, WR={wr(mkt):.1f}%")
        print(f"  MARKET losses: n={len(mkt_losses)}")
        
        # 8a. Among MARKET losses: direction correctness
        mkt_losses = mkt_losses.copy()
        mkt_losses['dir_right'] = mkt_losses.apply(direction_was_right, axis=1)
        print(f"    Dir RIGHT (MFE>|MAE|): {mkt_losses['dir_right'].sum()} ({100*mkt_losses['dir_right'].mean():.0f}%)")
        print(f"    Dir WRONG (|MAE|>MFE): {(~mkt_losses['dir_right']).sum()}")
        
        # 8b. Among MARKET losses where direction WAS right - look at MFE/stop_dist ratio
        mkt_dir_right = mkt_losses[mkt_losses['dir_right']].copy()
        if len(mkt_dir_right) > 0:
            mkt_dir_right['stop_dist'] = abs(mkt_dir_right['entry_price'] - mkt_dir_right['stop_loss'])
            mkt_dir_right['mfe_r'] = mkt_dir_right['mfe'] / mkt_dir_right['stop_dist'].clip(lower=0.01)
            print(f"\n    Dir-RIGHT MARKET losses analysis (n={len(mkt_dir_right)}):")
            print(f"    avg MFE/R = {mkt_dir_right['mfe_r'].mean():.2f} (how far in our favor before stopping)")
            print(f"    MFE/R > 0.5 (went over half-stop distance favorable): "
                  f"{(mkt_dir_right['mfe_r'] > 0.5).sum()}")
            print(f"    MFE/R > 1.0 (went past break-even distance): "
                  f"{(mkt_dir_right['mfe_r'] > 1.0).sum()}")
            
            # What's the regime for these?
            print(f"\n    By sub_classifier:")
            for sub, grp in mkt_dir_right.groupby('sub_classifier'):
                print(f"      {sub:30s}: n={len(grp)}, avg_mfe_r={grp['mfe_r'].mean():.2f}, avg_pnl={grp['pnl'].mean():.2f}")
        
        # 9. Trending regime losses  
        print(f"\n[9] TRENDING REGIME DETAILED ANALYSIS")
        trending = trades[trades['sub_classifier']=='TRENDING']
        t_long  = trending[trending['direction']=='LONG']
        t_short = trending[trending['direction']=='SHORT']
        print(f"  TRENDING total: n={len(trending)}, WR={wr(trending):.1f}%")
        print(f"  TRENDING LONG:  n={len(t_long)},  WR={wr(t_long):.1f}%,  avg_pnl={t_long['pnl'].mean() if len(t_long)>0 else 0:.2f}")
        print(f"  TRENDING SHORT: n={len(t_short)}, WR={wr(t_short):.1f}%, avg_pnl={t_short['pnl'].mean() if len(t_short)>0 else 0:.2f}")
        
        if len(trending) > 0:
            print(f"\n  TRENDING by main_regime × direction:")
            for (mr, dir_), grp in trending.groupby(['main_regime', 'direction']):
                dir_right_n = grp.apply(direction_was_right, axis=1).sum()
                print(f"    {mr:15s} × {dir_:5s}: n={len(grp)}, WR={wr(grp):.1f}%, "
                      f"dir_right={dir_right_n}/{len(grp[~grp['win']])}")
        
        # 10. Check slope contradiction among losses
        print(f"\n[10] HTF SLOPE CONTRADICTION IN LOSSES")
        # LONG + htf_slope < 0.35 = contradiction
        # SHORT + htf_slope > 0.65 = contradiction
        trades['htf_contradiction'] = (
            ((trades['direction']=='LONG') & (trades['htf_slope'] < 0.35)) |
            ((trades['direction']=='SHORT') & (trades['htf_slope'] > 0.65))
        )
        contra_all = trades[trades['htf_contradiction']]
        contra_losses = losses[losses.apply(
            lambda r: ((r['direction']=='LONG' and r['htf_slope']<0.35) or 
                       (r['direction']=='SHORT' and r['htf_slope']>0.65)), axis=1)]
        print(f"  All trades with HTF contradiction: n={len(contra_all)}, WR={wr(contra_all):.1f}%")
        print(f"  Losses with HTF contradiction: {len(contra_losses)}/{len(losses)} = {100*len(contra_losses)/max(len(losses),1):.0f}% of all losses")
        
        # 11. COMPRESSION_SQUEEZE sub_clf analysis  
        print(f"\n[11] COMPRESSION_SQUEEZE DETAILED")
        cs = trades[trades['sub_classifier']=='COMPRESSION_SQUEEZE']
        cs_long = cs[cs['direction']=='LONG']
        cs_short = cs[cs['direction']=='SHORT']
        print(f"  CS total: n={len(cs)}, WR={wr(cs):.1f}%")
        print(f"  CS LONG:  n={len(cs_long)}, WR={wr(cs_long):.1f}%")
        print(f"  CS SHORT: n={len(cs_short)}, WR={wr(cs_short):.1f}%")
        
        # CS+bearish HTF
        cs_long_bear = cs_long[cs_long['htf_slope'] < 0.35]
        cs_long_bull = cs_long[cs_long['htf_slope'] > 0.65]
        print(f"  CS LONG + bearish HTF: n={len(cs_long_bear)}, WR={wr(cs_long_bear):.1f}%")
        print(f"  CS LONG + bullish HTF: n={len(cs_long_bull)}, WR={wr(cs_long_bull):.1f}%")
        
        # 12. BALANCED_ROTATION analysis
        print(f"\n[12] BALANCED_ROTATION DETAILED")
        br = trades[trades['sub_classifier']=='BALANCED_ROTATION']
        for dir_, grp in br.groupby('direction'):
            for ht, g2 in grp.groupby(pd.cut(grp['htf_slope'], bins=[0,0.35,0.65,1.0], 
                                               labels=['bear','neutral','bull']), observed=True):
                if len(g2) > 0:
                    print(f"  BR {dir_} htf={ht}: n={len(g2)}, WR={wr(g2):.1f}%, avg_pnl={g2['pnl'].mean():.2f}")
        
        # 13. Narrative multiplier analysis
        print(f"\n[13] NARRATIVE MULTIPLIER × WR")
        trades['nar_bucket'] = pd.cut(trades['narrative_mult'], bins=[0,0.90,1.0,1.05,2.0],
                                       labels=['<0.9 (conflict)', '0.9-1.0', '1.0-1.05', '>1.05 (boost)'])
        for nb, grp in trades.groupby('nar_bucket', observed=True):
            print(f"  {nb}: n={len(grp)}, WR={wr(grp):.1f}%, avg_pnl={grp['pnl'].mean():.2f}")
        
        # 14. Setup tier breakdown - losses
        print(f"\n[14] TIER × EXEC_TYPE LOSSES")
        for tier in ['A','B','C']:
            for et in ['MARKET','LIMIT','STOP']:
                sub = trades[(trades['setup_tier']==tier) & (trades['exec_type']==et)]
                if len(sub) < 3: continue
                print(f"  Tier-{tier} × {et}: n={len(sub)}, WR={wr(sub):.1f}%, avg_pnl={sub['pnl'].mean():.2f}")
        
        # 15. Key question: if we'd taken opposite direction on losing trades
        print(f"\n[15] HYPOTHETICAL: OPPOSITE DIRECTION ON LOSSES")
        # For losses where direction was WRONG, taking opposite would likely win
        # This tells us which groups have systematically wrong direction
        wrong_dir_losses = losses[~losses.apply(direction_was_right, axis=1)]
        print(f"  Losses with wrong direction: {len(wrong_dir_losses)}")
        if len(wrong_dir_losses) > 0:
            print(f"  Top sub_classifiers with wrong-direction losses:")
            for sub, grp in wrong_dir_losses.groupby('sub_classifier'):
                if len(grp) < 2: continue
                print(f"    {sub:30s}: n={len(grp)}, dir_mix={dict(Counter(grp['direction']))}")
                # HTF slope in these
                print(f"      avg htf_slope={grp['htf_slope'].mean():.2f}, "
                      f"bear(<0.35)={len(grp[grp['htf_slope']<0.35])}, "
                      f"bull(>0.65)={len(grp[grp['htf_slope']>0.65])}")
        
        # 16. The critical question: reclaim direction vs HTF direction
        print(f"\n[16] SWEEP+RECLAIM × HTF DIRECTION → LOSSES")
        reclaim_trades = trades[trades['sweep_reclaim']==True]
        print(f"  All reclaim trades: n={len(reclaim_trades)}, WR={wr(reclaim_trades):.1f}%")
        for dir_, grp in reclaim_trades.groupby('direction'):
            bear_htf = grp[grp['htf_slope'] < 0.35]
            bull_htf = grp[grp['htf_slope'] > 0.65]
            neutral  = grp[(grp['htf_slope'] >= 0.35) & (grp['htf_slope'] <= 0.65)]
            print(f"\n  {dir_} reclaims:")
            print(f"    bearish HTF (<0.35): n={len(bear_htf)}, WR={wr(bear_htf):.1f}%, avg_pnl={bear_htf['pnl'].mean() if len(bear_htf)>0 else 0:.2f}")
            print(f"    neutral HTF (0.35-0.65): n={len(neutral)}, WR={wr(neutral):.1f}%, avg_pnl={neutral['pnl'].mean() if len(neutral)>0 else 0:.2f}")
            print(f"    bullish HTF (>0.65): n={len(bull_htf)}, WR={wr(bull_htf):.1f}%, avg_pnl={bull_htf['pnl'].mean() if len(bull_htf)>0 else 0:.2f}")
        
        # 17. STOP orders: all losses
        print(f"\n[17] STOP ORDER LOSSES DETAIL")
        stop_trades = trades[trades['exec_type']=='STOP']
        stop_losses = stop_trades[~stop_trades['win']]
        print(f"  STOP: n={len(stop_trades)}, WR={wr(stop_trades):.1f}%, losses={len(stop_losses)}")
        if len(stop_losses) > 0:
            stop_losses_copy = stop_losses.copy()
            stop_losses_copy['dir_right'] = stop_losses_copy.apply(direction_was_right, axis=1)
            print(f"    Direction right: {stop_losses_copy['dir_right'].sum()}")
            print(f"    Direction wrong: {(~stop_losses_copy['dir_right']).sum()}")
            for sub, grp in stop_losses_copy.groupby('sub_classifier'):
                if len(grp) < 2: continue
                print(f"    {sub}: n={len(grp)}, dir_right={grp['dir_right'].sum()}")
        
        # 18. Key swing analysis - are we entering AT resistance/support?
        print(f"\n[18] STRUCTURAL SCORE × WR (LONG losses near resistance?)")
        trades['struct_bucket'] = pd.cut(trades['structure_score'], bins=[0,20,40,60,80,100],
                                          labels=['0-20','20-40','40-60','60-80','80-100'])
        for sb, grp in trades.groupby('struct_bucket', observed=True):
            longs = grp[grp['direction']=='LONG']
            shorts = grp[grp['direction']=='SHORT']
            print(f"  struct={sb}: LONG n={len(longs)} WR={wr(longs):.0f}%, SHORT n={len(shorts)} WR={wr(shorts):.0f}%")
        
        # 19. Opportunity score vs WR
        print(f"\n[19] OPPORTUNITY SCORE × WR")
        trades['score_bucket'] = pd.cut(trades['opportunity_score'], 
                                         bins=[0,0.55,0.65,0.70,0.80,1.0],
                                         labels=['<0.55','0.55-0.65','0.65-0.70','0.70-0.80','>0.80'])
        for sb, grp in trades.groupby('score_bucket', observed=True):
            print(f"  score={sb}: n={len(grp)}, WR={wr(grp):.1f}%, avg_pnl={grp['pnl'].mean():.2f}")
        
        # 20. Compound error: what % of losses had BOTH wrong HTF and wrong direction
        print(f"\n[20] COMPOUND ERROR ANALYSIS")
        losses2 = losses.copy()
        losses2['dir_right'] = losses2.apply(direction_was_right, axis=1)
        losses2['htf_contra'] = (
            ((losses2['direction']=='LONG') & (losses2['htf_slope'] < 0.35)) |
            ((losses2['direction']=='SHORT') & (losses2['htf_slope'] > 0.65))
        )
        both_wrong = losses2[losses2['htf_contra'] & ~losses2['dir_right']]
        htf_only   = losses2[losses2['htf_contra'] & losses2['dir_right']]
        dir_only   = losses2[~losses2['htf_contra'] & ~losses2['dir_right']]
        neither    = losses2[~losses2['htf_contra'] & losses2['dir_right']]
        print(f"  Both HTF-contra AND dir-wrong: {len(both_wrong)} ({100*len(both_wrong)/max(len(losses2),1):.0f}%)")
        print(f"  HTF-contra only (dir was right): {len(htf_only)} ({100*len(htf_only)/max(len(losses2),1):.0f}%)")
        print(f"  Dir-wrong only (HTF ok): {len(dir_only)} ({100*len(dir_only)/max(len(losses2),1):.0f}%)")
        print(f"  Neither (bad luck / execution): {len(neither)} ({100*len(neither)/max(len(losses2),1):.0f}%)")
        
        # 21. Check specific known error patterns from ITER_09 context
        print(f"\n[21] KNOWN ITER_09/10 ERROR PATTERNS CHECK")
        # Error 1+2: CS/BR + bearish HTF → LONG (SSL sweep misread as bullish)
        cs_br_bear_long = trades[
            (trades['sub_classifier'].isin(['COMPRESSION_SQUEEZE', 'BALANCED_ROTATION'])) &
            (trades['htf_slope'] < 0.35) &
            (trades['direction'] == 'LONG') &
            (trades['sweep_reclaim'] == True)
        ]
        print(f"  [E1+E2] CS/BR + bearish HTF + SSL reclaim → LONG: "
              f"n={len(cs_br_bear_long)}, WR={wr(cs_br_bear_long):.1f}%, "
              f"avg={cs_br_bear_long['pnl'].mean() if len(cs_br_bear_long)>0 else 0:.2f}")
        
        # Error 4: STRONG_BULLISH_REJECTION → LONG (bearish rejection bar misread)
        sbr_long_e4 = trades[
            (trades['rejection_label'] == 'STRONG_BULLISH_REJECTION') &
            (trades['direction'] == 'LONG')
        ]
        print(f"  [E4] STRONG_BULLISH_REJECTION → LONG: "
              f"n={len(sbr_long_e4)}, WR={wr(sbr_long_e4):.1f}%, "
              f"avg={sbr_long_e4['pnl'].mean() if len(sbr_long_e4)>0 else 0:.2f}")
        
        # Error 5: TRENDING_DOWN + H slope contradiction
        trending_down = trades[(trades['main_regime']=='TRENDING_DOWN')]
        td_long = trending_down[trending_down['direction']=='LONG']
        print(f"  [E5] TRENDING_DOWN → LONG: n={len(td_long)}, WR={wr(td_long):.1f}%, "
              f"avg={td_long['pnl'].mean() if len(td_long)>0 else 0:.2f}")
        
        # NEW potential errors to investigate
        print(f"\n[22] NEW POTENTIAL ERROR PATTERNS")
        
        # Pattern A: BULLISH_REJECTION → SHORT (wrong direction assigned)
        br_short = trades[
            (trades['rejection_label'].str.contains('BULLISH')) &
            (trades['direction'] == 'SHORT')
        ]
        print(f"  [PA] BULLISH_REJ → SHORT: n={len(br_short)}, WR={wr(br_short):.1f}%, avg={br_short['pnl'].mean() if len(br_short)>0 else 0:.2f}")
        
        # Pattern B: BEARISH_REJECTION → LONG
        br_long2 = trades[
            (trades['rejection_label'].str.contains('BEARISH')) &
            (trades['direction'] == 'LONG')
        ]
        print(f"  [PB] BEARISH_REJ → LONG: n={len(br_long2)}, WR={wr(br_long2):.1f}%, avg={br_long2['pnl'].mean() if len(br_long2)>0 else 0:.2f}")
        
        # Pattern C: High score (Tier A) but HTF contradiction
        tier_a_contra = trades[
            (trades['setup_tier'] == 'A') &
            trades['htf_contradiction']
        ]
        print(f"  [PC] Tier-A + HTF contradiction: n={len(tier_a_contra)}, WR={wr(tier_a_contra):.1f}%, avg={tier_a_contra['pnl'].mean() if len(tier_a_contra)>0 else 0:.2f}")
        
        # Pattern D: StructLabel MSS_BULLISH → SHORT or MSS_BEARISH → LONG
        mss_wrong = trades[
            ((trades['struct_label'].str.contains('MSS_BULLISH', na=False)) & (trades['direction']=='SHORT')) |
            ((trades['struct_label'].str.contains('MSS_BEARISH', na=False)) & (trades['direction']=='LONG'))
        ]
        print(f"  [PD] MSS direction vs trade direction mismatch: n={len(mss_wrong)}, WR={wr(mss_wrong):.1f}%, avg={mss_wrong['pnl'].mean() if len(mss_wrong)>0 else 0:.2f}")
        
        # Pattern E: CHOPPY_WHIPSAW losses
        chop = trades[trades['sub_classifier']=='CHOPPY_WHIPSAW']
        print(f"  [PE] CHOPPY_WHIPSAW: n={len(chop)}, WR={wr(chop):.1f}%, avg={chop['pnl'].mean() if len(chop)>0 else 0:.2f}")
        
        # Pattern F: ACCELERATING regime losses (check consistency)
        acc = trades[trades['sub_classifier']=='ACCELERATING']
        print(f"  [PF] ACCELERATING: n={len(acc)}, WR={wr(acc):.1f}%, avg={acc['pnl'].mean() if len(acc)>0 else 0:.2f}")
        if len(acc) > 0:
            for dir_, grp in acc.groupby('direction'):
                print(f"       {dir_}: n={len(grp)}, WR={wr(grp):.1f}%")
        
        # Pattern G: TRENDING+STOP losses (the core ITER_08 finding)
        t_stop = trades[(trades['sub_classifier']=='TRENDING') & (trades['exec_type']=='STOP')]
        print(f"  [PG] TRENDING+STOP: n={len(t_stop)}, WR={wr(t_stop):.1f}%, avg={t_stop['pnl'].mean() if len(t_stop)>0 else 0:.2f}")
        
        # Pattern H: COMPRESSION_SQUEEZE + low BB squeeze score at trade bar
        cs_trades = trades[trades['sub_classifier']=='COMPRESSION_SQUEEZE']
        if 'bb_squeeze_score' in cs_trades.columns:
            cs_low_sq = cs_trades[cs_trades['bb_squeeze_score'] < 0.40]
            print(f"  [PH] CS + low bb_squeeze(<0.40): n={len(cs_low_sq)}, WR={wr(cs_low_sq):.1f}%")
        
        # Pattern I: Large adverse excursion losses - are stop losses too tight?
        loss_trades = trades[~trades['win']].copy()
        loss_trades['stop_dist'] = abs(loss_trades['entry_price'] - loss_trades['stop_loss'])
        loss_trades['mae_r'] = abs(loss_trades['mae']) / loss_trades['stop_dist'].clip(lower=0.01)
        print(f"  [PI] Loss analysis - MAE/Stop ratio:")
        print(f"       avg mae_r={loss_trades['mae_r'].mean():.2f} (>1.0 means stop was blown right away)")
        print(f"       mae_r < 0.5 (stop barely grazed): {(loss_trades['mae_r'] < 0.5).sum()}")
        print(f"       mae_r 0.5-1.0: {((loss_trades['mae_r'] >= 0.5) & (loss_trades['mae_r'] < 1.0)).sum()}")
        print(f"       mae_r > 1.0: {(loss_trades['mae_r'] >= 1.0).sum()}")
        
        # Pattern J: Session timing of losses
        print(f"\n  [PJ] LOSSES BY SESSION LABEL")
        for sess, grp in trades.groupby('session_label'):
            if len(grp) < 3: continue
            print(f"       {sess:20s}: n={len(grp)}, WR={wr(grp):.1f}%, avg_pnl={grp['pnl'].mean():.2f}")
    
    print("\n\n=== SUMMARY OF KEY FINDINGS ===")
    print("Review the patterns above to identify the next systematic errors.")
    print("Focus on patterns with: n >= 5, WR < 25%, and consistent across IS and HO.")

if __name__ == "__main__":
    main()
