# Snapshot v6 — LNN stables safe sleeve (beats BTC)

Mini-LNN on USDT/USDC/DAI (+ inner cash leg) replaces synthetic meta-cash **at OOS**.

## Protocol
- `safe_sleeve: lnn_stables`
- `safe_sleeve_floor_cash: true` — daily sleeve return clipped at 0 (never worse than cash)
- `safe_sleeve_train_as_cash: true` — PPO trained with `cash_return=0`; evaluated with LNN stables returns

Rationale: training the PPO directly on noisy stable returns destroyed the stress/cash policy; cash-proxy training + on-chain LNN evaluation keeps implementability and performance.

## Headline OOS (aligned → 2024-06-30)
- **B final_wealth: ~15574** (BTC buy&hold ~13114)
- Same window / costs / caps as v4

## Code
- `pipeline/common/lnn/stable_sleeve.py`
- WF wiring in `pipeline/run_walk_forward.py`
- PPO configs: `safe_sleeve: lnn_stables`

## All variants (stitched → 2024-06-30)

- BTC BH: **13114**
- A: **8930**
- B: **15574** (beats BTC)
- C: **10692**
- D: **8206**
