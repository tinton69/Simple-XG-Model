[README.md](https://github.com/user-attachments/files/36454304/README.md)# Simple-XG-Model

A simple expected goals (xG) model built with logistic regression. xG is the probability that a shot becomes a goal, estimated from where and how the shot was taken.

## Features

| Feature | Meaning |
|---|---|
| `dist` | Distance from the shot to the centre of the goal (yards) |
| `angle` | Angle the goal mouth covers from the shot location (radians) |
| `header` | 1 if the shot was a header, otherwise 0 |
| `open_play` | 1 if the shot came from open play, otherwise 0 |
| `pressure` | 1 if the shooter was under pressure, otherwise 0 |

## Data

`shots_all.csv` contains 1,756 shots from [StatsBomb open data](https://github.com/statsbomb/open-data), taken from the **Bayer Leverkusen matches only** (34 matches in each of the 2015/16 and 2023/24 Bundesliga seasons). It is not the full Bundesliga.

Penalties are removed before modelling, which leaves 1,738 shots and 184 goals (10.6%).

## How to run

```
pip install pandas numpy scikit-learn matplotlib
python analyse.py
```

Run it from the folder that contains `shots_all.csv`. The script prints goal rates by distance and body part, cross-validated scores for several models, and the fitted coefficients. It also saves a plot, `xg_analysis.png`.

## Results

Scores come from stratified 5-fold cross-validation. Lower log-loss and Brier score are better; higher AUC is better.

| Model | Log-loss | Brier | AUC |
|---|---|---|---|
| Constant (average goal rate) | 0.3378 | 0.0947 | 0.500 |
| Distance only | 0.3092 | 0.0880 | 0.721 |
| Distance + angle | 0.3058 | 0.0869 | 0.722 |
| Full model (5 features) | 0.2970 | 0.0846 | 0.754 |
| StatsBomb xG (benchmark) | 0.2739 | 0.0776 | 0.792 |

Findings:

- Goal rate falls with distance: 50% for shots within 6 yards, about 6% from 18 to 25 yards, and 3% beyond 25 yards.
- Distance is the best single feature. It gives about 70% of the improvement over the constant model.
- Distance and angle overlap (correlation about -0.72), so adding angle helps only a little. The header flag adds more.
- Headers come from closer range (average 9.9 yards, against 20.1 for foot shots) but score less often than that distance alone would suggest.
- The model is behind StatsBomb's own xG, which uses richer data such as defender positions.

## Limitations

- Only Leverkusen matches, so the shots reflect one team and its opponents.
- Only 184 goals, so the estimates are noisy.
- No defender or goalkeeper positions.
- Header is a yes/no flag; left and right foot are not separated.

## Credit

Data: [StatsBomb open data](https://github.com/statsbomb/open-data). Please follow StatsBomb's licence and attribution terms if you reuse it.
