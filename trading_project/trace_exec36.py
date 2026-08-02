"""Trace execution planner decisions for the 3 remaining ITER_36 losses."""
import pandas as pd
from trading_engine.backtest import prepare_data
from trading_engine.opportunity import select_daily_trade
from trading_engine.execution import ExecutionPlanner

df, htf = prepare_data('2024-07-21', '2024-10-16')
if 'datetime' not in df.columns:
    df = df.reset_index()
df['_dt'] = pd.to_datetime(df['datetime'])
df['_date'] = df['_dt'].dt.date

planner = ExecutionPlanner()

for day_str in ['2024-09-24', '2024-10-04', '2024-10-05']:
    day = df[df['_date'] == pd.Timestamp(day_str).date()]
    if day.empty:
        print(f'{day_str}: no bars')
        continue
    # replicate micro harness session window
    session = day[(day['_dt'].dt.hour >= 6) & (day['_dt'].dt.hour < 20)]
    if session.empty:
        session = day
    day_htf = float(htf.iloc[session.index].median())
    trade = select_daily_trade(df, htf, session.index, day_htf, day_str)
    if trade is None:
        print(f'{day_str}: NO TRADE')
        continue
    i = trade['bar_idx']
    plan = planner.plan(trade, df)
    det = trade.get('detail', {})
    print(f'===== {day_str} dir={trade["direction"]} bar={i} '
          f'bar_time={df["datetime"].iloc[i]}')
    print(f'  struct={det.get("struct_label")} mom={det.get("momentum_label")} '
          f'sweep={det.get("sweep_type")} reclaim={det.get("sweep_reclaim")}')
    print(f'  rej_l={det.get("rejection_long",0):.2f} rej_s={det.get("rejection_short",0):.2f} '
          f'acc_l={det.get("acceptance_long",0):.2f} acc_s={det.get("acceptance_short",0):.2f} '
          f'exp_l={det.get("expansion_long",0):.2f} exp_s={det.get("expansion_short",0):.2f}')
    print(f'  htf={trade.get("htf_slope",0.5):.3f} timing={trade.get("timing",0.5)} '
          f'tier={trade.get("setup_tier")} sub={trade.get("sub_classifier")} '
          f'sweep_reclaim={trade.get("sweep_reclaim",False)} exhaustion_flipped={trade.get("exhaustion_flipped",False)}')
    print(f'  LIMIT={plan.limit_score:.4f} MARKET={plan.market_score:.4f} STOP={plan.stop_score:.4f} '
          f'-> {plan.execution_type} r={plan.retracement_prob:.3f} c={plan.continuation_prob:.3f}')
    print(f'  entry={plan.entry_price:.2f} zone=[{plan.entry_zone_bot:.2f},{plan.entry_zone_top:.2f}] '
          f'sl={plan.stop_loss:.2f} tp={plan.take_profit:.2f}')
    print(f'  reasoning: {plan.reasoning[:220]}')
    print()
