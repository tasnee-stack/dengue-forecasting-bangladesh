# Results

All numbers come from the notebook runs in Google Colab (seed 42). Test months: Nov 2020 – Dec 2022 (26 months).
MSE and R² are on the log(1 + cases) scale; RMSE and MAE are in case counts.

## Run A: climate only (`USE_PAST_CASES = False`)

Hill climbing tried 908 settings (about 58 s).

| Restart | Start MSE | Top MSE | Steps |
|---|---:|---:|---:|
| 1 | 12.5906 | 4.6326 | 7 |
| 2 | 15.9798 | 5.3963 | 10 |
| 3 | 10.3880 | 6.0342 | 3 |
| 4 | 8.9614 | 4.6741 | 4 |
| 5 | 14.2717 | 4.2924 | 10 |
| 6 | 10.7373 | 5.3963 | 8 |
| 7 | 8.4392 | 6.0342 | 6 |
| 8 | 13.7546 | 8.3457 | 4 |
| 9 | 13.3475 | 6.0342 | 10 |
| 10 | 20.7880 | 4.2924 | 10 |

- Chosen: max_temp_lag0, max_temp_lag2, humidity_lag2; degree 1; learning rate 0.1
- Validation MSE 4.2924 (hand-picked 12.8872)

| Model | MSE (log) | RMSE | MAE | R² |
|---|---:|---:|---:|---:|
| Always-average | 12.949 | 6640.2 | 3447.2 | −0.963 |
| Hand-picked | 7.565 | 6556.3 | 3359.1 | −0.147 |
| Hill climbing | 7.093 | 6562.1 | 3429.1 | −0.075 |

Outbreak alert (threshold 232): TP 4, FP 1, FN 11, TN 10. Accuracy 0.54, precision 0.80, recall 0.27.

## Run B: climate + past cases (`USE_PAST_CASES = True`, final)

Hill climbing tried 1,196 settings (79.0 s).

- Chosen: min_temp_lag0, min_temp_lag2, humidity_lag0, humidity_lag1, humidity_lag2, rainfall_lag2, past_cases_lag0; degree 4; learning rate 0.01
- Validation MSE 0.5244

| Model | MSE (log) | RMSE | MAE | R² |
|---|---:|---:|---:|---:|
| Always-average | 12.949 | 6640.2 | 3447.2 | −0.963 |
| Hand-picked | 7.565 | 6556.3 | 3359.1 | −0.147 |
| Hill climbing | 0.616 | 2558.2 | 1124.8 | 0.907 |

Outbreak alert (threshold 232): TP 13, FP 1, FN 2, TN 10. Accuracy 0.88, precision 0.93, recall 0.87, F1 0.90.

## Gradient descent check

Linear model, 2,000 epochs: mini-batch GD training MSE 2.51979 vs exact least squares 2.51964.

## Figures

- `figures/monthly_cases.png`: monthly cases 2008–2022
- `figures/actual_vs_predicted.png`: Run B, test months
- `figures/hill_climbing.png`: Run B, validation MSE along each restart
- `figures/learning_curve.png`: Run B, training MSE over 300 epochs
- `figures/weather_only_actual_vs_predicted.png`: Run A, test months
