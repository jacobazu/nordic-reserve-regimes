# Nordic reserve capacity prices, a day ahead (WIP)

Forecasts of 30 aFRR, mFRR and FCR capacity prices in the Nordic price areas, from yesterday's price to regime
switching, a lasso benchmark and pretrained models. Judged on forecast scores and on what a forecast is worth to a
battery.

[Dashboard](https://jacobazu.github.io/nordic-reserve-regimes/). Every model is saved the evening before the auctions,
never changed, and judged once on 1 Jun 2027 ([rules](RULES.md)).

Work in progress.

Data from [Energi Data Service](https://www.energidataservice.dk) (Energinet), used under "Conditions for use of
Danish public-sector data".
Finnish FCR prices, bids and volumes from [Fingrid's open data](https://data.fingrid.fi) (CC BY 4.0). Offered FCR
volumes from [Svenska kraftnät's Mimer](https://mimer.svk.se). The data itself is not in the repo.
