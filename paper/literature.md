# Literature (first pass, 27 Nov 2026)

[N] = only abstract or metadata read so far. [M] = details from catalogue records. Read in full before citing.

## Forecasting reserve capacity prices
- Kraft, Keles, Fichtner (2020). Modeling of frequency containment reserve prices with econometrics and artificial
  intelligence. J. Forecasting 39(8), 1179-1197. doi:10.1002/for.2693. German FCR, SARIMAX vs neural nets.
- Bezold, Baur, Sauer (2025). ML-based bidding price prediction for pay-as-bid ancillary services markets: the
  German control reserve market. Int. J. Electr. Power Energy Syst. 173, 111269. doi:10.1016/j.ijepes.2025.111269.
  arXiv 2503.17214. [N]
- Hameed, Pollitt, Kattuman, Traeholt (2022). Frequency markets and the problem of predictability. EPRG WP 2220,
  doi:10.17863/CAM.93378. Week-ahead GAMs, FCR-N in DK, FI, NO 2019-21. Closest Nordic work. [N]
- Giovanelli, Sierla, Ichise, Vyatkin (2018). Exploiting artificial neural networks for the prediction of ancillary
  energy market prices. Energies 11(7), 1906. doi:10.3390/en11071906. Finnish FCR-N. [N]
- Saleh et al. (2026). Forecasting Finnish aFRR energy reserve market prices using deep learning and tree-based
  models. Energy and AI 24, 100724. doi:10.1016/j.egyai.2026.100724. Energy, not capacity. [N]
- Zarnikau et al. (2019). Electricity market prices for day-ahead ancillary services and energy: Texas. J. Energy
  Markets 12(1), 43-74. doi:10.21314/JEM.2018.188. Explains, does not forecast. [N]
- Narajewski (2022). Probabilistic forecasting of German electricity imbalance prices. Energies 15(14), 4976. [N]

## Regime switching and spikes
- Huisman, Mahieu (2003). Regime jumps in electricity prices. Energy Econ. 25(5), 425-434. [N]
- Weron, Bierbrauer, Truck (2004). Modeling electricity prices: jump diffusion and regime switching. Physica A
  336(1), 39-48. [N]
- Mount, Ning, Cai (2006). Predicting price spikes in electricity markets using a regime-switching model with
  time-varying parameters. Energy Econ. 28(1), 62-80. doi:10.1016/j.eneco.2005.09.008. TVTP precedent. [N]
- Kosater, Mosler (2006). Can Markov regime-switching models improve power-price forecasts? Applied Energy 83(9),
  943-958. [N]
- Misiorek, Truck, Weron (2006). Point and interval forecasting of spot electricity prices: linear vs. non-linear
  time series models. Stud. Nonlinear Dyn. Econom. 10(3). doi:10.2202/1558-3708.1362. MS weak on point forecasts. [N]
- Janczura, Weron (2010). An empirical comparison of alternate regime-switching models for electricity spot prices.
  Energy Econ. 32(5), 1059-1073. [N]
- Bordignon, Bunn, Lisi, Nan (2013). Combining day-ahead forecasts for British electricity prices. Energy Econ. 35,
  88-103. doi:10.1016/j.eneco.2011.12.001. [N]

## Probabilistic forecasting and evaluation
- Nowotarski, Weron (2018). Recent advances in electricity price forecasting: a review of probabilistic
  forecasting. RSER 81, 1548-1568. doi:10.1016/j.rser.2017.05.234. [M]
- Lago, Marcjasz, De Schutter, Weron (2021). Forecasting day-ahead electricity prices: a review of state-of-the-art
  algorithms, best practices and an open-access benchmark. Applied Energy 293, 116983.
  doi:10.1016/j.apenergy.2021.116983. LEAR. [M]
- Uniejewski, Weron (2021). Regularized quantile regression averaging for probabilistic electricity price
  forecasting. Energy Econ. 95. [N]
- Marcjasz, Narajewski, Weron, Ziel (2023). Distributional neural networks for electricity price forecasting.
  Energy Econ. 125, 106843. doi:10.1016/j.eneco.2023.106843. [N]
- Berrisch, Ziel (2023). CRPS learning. J. Econometrics 237, 105221. doi:10.1016/j.jeconom.2021.11.008. [N]
- Diebold, Mariano (1995); Hansen, Lunde, Nason (2011) model confidence set; Diebold, Lee, Weinbach (1994) TVTP.

## Batteries: revenue and the value of forecasts
- Mirzaei Alavijeh et al. (2025). Profit benchmarking and degradation analysis for revenue stacking of batteries in
  Sweden's day-ahead and FCR markets. Applied Energy 381, 125151. doi:10.1016/j.apenergy.2024.125151.
- Hameed, Traeholt (2025). Optimal BESS scheduling for multi-market participation in the Nordics. arXiv 2506.02837.
- Hameed, Traeholt, Hashemi (2023). Investigating the participation of BESS in the Nordic ancillary services
  markets from a business perspective. J. Energy Storage 58, 106464. doi:10.1016/j.est.2022.106464. [N]
- Kath, Ziel (2018). The value of forecasts. Energy Econ. 76, 411-423. doi:10.1016/j.eneco.2018.10.005. [N]
- Falezza (2026). When forecast accuracy fails: rank correlation and decision quality in multi-market battery
  storage optimization. arXiv 2604.12082. [N]
- Kortmann, Sanders, Ulbig (2026). Data-driven sequential market optimization for front-of-the-meter BESS. arXiv
  2607.24075. [N]

## Batteries and reserve prices
- Rangarajan, Foley, Truck (2023). Assessing the impact of battery storage on Australian electricity markets.
  Energy Econ. 120, 106601. doi:10.1016/j.eneco.2023.106601. Diff-in-diff on FCAS. The template. [N]
- Gilmore, Nolan, Simshauser (2024). The levelised cost of FCAS in Australia's NEM. Energy Journal 45(1). [N]
- van Marwijk Kooij. Assessing the effect of battery storage on European electricity balancing markets. TU Delft
  MSc thesis. Abstract only.
- Ahouad, Sunjaq, Wikner, Thiringer (2024). Economic assessment of BESS for frequency regulation in the Nordic
  power systems. EEM 2024. doi:10.1109/EEM60825.2024.10608974.
- Energinet, Fingrid, Statnett, Svenska kraftnat (Apr 2025). Batteries in the Nordic reserve markets. (Source of
  the battery MW series.)

## The gap
No peer-reviewed day-ahead probabilistic forecast of Nordic reserve capacity prices across products; no test of
regime switching against LEAR with DM and MCS on these markets; no valuation of such forecasts by battery money;
no estimate linking the FCR-D fall to battery entry. Referees will expect Kraft et al. (2020), Lago et al. (2021)
and Hameed et al. (2022); then Bezold et al. (2025) and Rangarajan et al. (2023).
