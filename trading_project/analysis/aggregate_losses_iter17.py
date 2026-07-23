import pandas as pd
import os

RESULTS = os.path.join(os.path.dirname(__file__), '..', 'trading_engine', 'results')
TRADES_CSV = os.path.join(RESULTS, 'trades_ITER_17_FIX_FLIP_IS.csv')


def main():
    df = pd.read_csv(TRADES_CSV, parse_dates=['bar_time', 'trade_date'])
    df['win'] = df['win'].astype(bool)

    losses = df[~df['win']].copy()

    # Aggregate by sub_classifier and exec_type
    agg = (
        losses.groupby(['sub_classifier', 'exec_type'])
        .agg(count=('win', 'size'), mfe_pos=('mfe', lambda x: (x > 0).sum()), mae_pos=('mae', lambda x: (x > 0).sum()))
        .reset_index()
        .sort_values('count', ascending=False)
    )

    agg.to_csv(os.path.join(RESULTS, 'loss_aggregates_ITER_17.csv'), index=False)

    # Extract COMPRESSION_SQUEEZE losses where MFE > 0 (price touched profit before losing)
    cs_timing = losses[(losses['sub_classifier'] == 'COMPRESSION_SQUEEZE') & (losses['mfe'] > 0)].copy()
    cs_timing.to_csv(os.path.join(RESULTS, 'compression_timing_losses_ITER_17.csv'), index=False)

    # Print top groups
    print('Top loss groups by sub_classifier and exec_type:')
    print(agg.head(20).to_string(index=False))
    print(f"Total losses: {len(losses)}; COMPRESSION_SQUEEZE timing-losses: {len(cs_timing)}")


if __name__ == '__main__':
    main()
