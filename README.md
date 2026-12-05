# Nordic reserve capacity prices: day-ahead forecasts and price falls (WIP)

Forecasts of 30 aFRR, mFRR and FCR capacity prices in the Nordic price areas, from yesterday's price to regime
switching, a lasso benchmark and pretrained models. Judged on forecast scores and on what a forecast is worth to a
battery. And the falls: when 33 weekly price series fell since 2023, how far and how fast, and whether a drop that
lasts can be told from one that passes. What times them: battery counts against what is bought, and prices
against what a battery gives up in the day-ahead market, with Britain, the Baltic states and Germany beside them.

[Results](https://jacobazu.github.io/nordic-reserve-regimes/): the backtest, 1 May to 25 Nov 2026
([rules](RULES.md)), and the falls.

Work in progress.

Data from [Energi Data Service](https://www.energidataservice.dk) (Energinet), used under "Conditions for use of
Danish public-sector data".
Finnish FCR prices, bids and volumes from [Fingrid's open data](https://data.fingrid.fi) (CC BY 4.0). Offered FCR
volumes from [Svenska kraftnät's Mimer](https://mimer.svk.se). For the timing: Svenska kraftnät's battery counts and
mFRR capacity market, [NESO](https://www.neso.energy/data-portal), the UK [planning database](https://www.gov.uk/government/publications/renewable-energy-planning-database-quarterly-extract),
the Baltic grid operators' capacity market results on [ENTSO-E](https://transparency.entsoe.eu), [regelleistung.net](https://www.regelleistung.net),
the German [market register](https://www.marktstammdatenregister.de), day-ahead prices from [ENTSO-E](https://transparency.entsoe.eu)
and [Elexon](https://bmrs.elexon.co.uk). The data itself is not in the repo.
