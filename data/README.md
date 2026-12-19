# Data

`data/raw/*.csv` are unmodified daily files from **Coin Metrics Community Data**
(<https://github.com/coinmetrics/data>, `csv/<asset>.csv`) for BTC, ETH, ADA, LINK and LTC.
The pipeline uses two columns: `PriceUSD` and `volume_reported_spot_usd_1d`.

These files are © Coin Metrics and keep **Coin Metrics' own license terms**. They are *not*
covered by this repository's MIT license, which applies to the code only. Coin Metrics
publishes Community Data under a Creative Commons Attribution-NonCommercial license (see their
repository for the current terms). If you reuse the data, credit Coin Metrics and check those
terms first.

There is no processed-data folder in the repo: features are computed in memory by
`src/xaiaudit/features.py`.

## Files

Daily rows, UTC. All five files are used from 2017-12-01 to 2026-05-22 (3095 days per coin).

| File | Coin | Rows in file | First day in file |
|---|---|---|---|
| `raw/btc.csv` | Bitcoin | 6351 | 2009-01-03 |
| `raw/eth.csv` | Ethereum | 3952 | 2015-07-30 |
| `raw/ada.csv` | Cardano | 3166 | 2017-09-23 |
| `raw/link.csv` | Chainlink | 3173 | 2017-09-16 |
| `raw/ltc.csv` | Litecoin | 5344 | 2011-10-07 |

SHA-256 checksums are in [`../assets.txt`](../assets.txt).
