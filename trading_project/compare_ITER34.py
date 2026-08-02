import json

def load(p):
    return [json.loads(l) for l in open(p, encoding='utf-8')]

old = {r['trade_date']: r for r in load('C:/Users/DELL/AppData/Local/Temp/micro_BEFORE_ITER34.jsonl')}
new = {r['trade_date']: r for r in load('trading_engine/results/micro_backtest_2024-08-26_to_2024-09-18.jsonl')}

print('%-10s | %-5s %-6s %-8s %8s | %-5s %-6s %-8s %8s | note' % (
    'date', 'dir', 'exec', 'outcome', 'pnl', 'dir', 'exec', 'outcome', 'pnl'))
for d in sorted(set(old) | set(new)):
    o = old.get(d)
    n = new.get(d)
    if o is None:
        print('%-10s | SKIPPED NEW DAY        %-8s %8s | day was not traded before' % (d, n['simulation']['outcome'], round(n['simulation']['pnl'], 2)))
        continue
    if n is None:
        print('%-10s | %-5s %-6s %-8s %8s | DAY REMOVED (truncated-session guard)' % (
            d, o['direction'], o['execution_plan']['execution_type'], o['simulation']['outcome'], round(o['simulation']['pnl'], 2)))
        continue
    oo, no = o['simulation']['outcome'], n['simulation']['outcome']
    op, np_ = round(o['simulation']['pnl'], 2), round(n['simulation']['pnl'], 2)
    note = ''
    if oo != no or op != np_:
        note = '<-- CHANGED'
    elif o['direction'] != n['direction']:
        note = '<-- DIR CHANGE'
    print('%-10s | %-5s %-6s %-8s %8s | %-5s %-6s %-8s %8s | %s' % (
        d, o['direction'], o['execution_plan']['execution_type'], oo, op,
        n['direction'], n['execution_plan']['execution_type'], no, np_, note))

# Summary
def stats(recs):
    outcomes = {}
    pnl = 0.0
    for r in recs:
        s = r['simulation']
        outcomes[s['outcome']] = outcomes.get(s['outcome'], 0) + 1
        pnl += s.get('pnl', 0)
    return outcomes, round(pnl, 2)

print()
print('OLD:', stats(old.values()))
print('NEW:', stats(new.values()))
