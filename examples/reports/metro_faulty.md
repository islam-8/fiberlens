# Acceptance report: Metro A-B 24.35 km acceptance

**Verdict: FAIL**  (bidirectional measurement)

| status | count |
|---|---|
| PASS | 12 |
| FAIL | 5 |
| MARGINAL | 0 |
| UNVERIFIED | 0 |
| INFO | 0 |

| check | status | detail |
|---|---|---|
| link length | PASS | measured 24349.8 m vs design 24350.0 m (error -0.2 m, tolerance +/-60.0 m) |
| span loss | FAIL | 7.64 +/- 0.03 dB vs limit 6.60 dB |
| fibre attenuation A->B | PASS | worst of 8 sections: 0.205 +/- 0.000 dB/km (206-2384 m) vs limit 0.250 dB/km |
| fibre attenuation B->A | PASS | worst of 9 sections: 0.205 +/- 0.000 dB/km (54-2470 m) vs limit 0.250 dB/km |
| ODF-A loss | PASS | 0.285 +/- 0.017 dB at 149.9 m vs limit 0.500 dB |
| ODF-A reflectance | PASS | -53.1 +/- 1.0 dB vs limit -45.0 dB |
| FS-01 loss | PASS | 0.031 +/- 0.002 dB at 2410.0 m vs limit 0.100 dB |
| FS-02 loss | PASS | 0.049 +/- 0.002 dB at 4824.3 m vs limit 0.100 dB |
| FS-03 loss | PASS | 0.021 +/- 0.002 dB at 7239.2 m vs limit 0.100 dB |
| FS-04 loss | FAIL | 0.310 +/- 0.001 dB at 9659.7 m vs limit 0.100 dB |
| ODF-MID loss | FAIL | 0.949 +/- 0.002 dB at 12149.9 m vs limit 0.500 dB |
| ODF-MID reflectance | FAIL | -34.0 +/- 1.0 dB vs limit -45.0 dB [receiver saturated: true reflectance is higher] |
| FS-05 loss | PASS | 0.039 +/- 0.001 dB at 14591.6 m vs limit 0.100 dB |
| FS-06 loss | PASS | 0.050 +/- 0.002 dB at 17008.9 m vs limit 0.100 dB |
| FS-07 loss | PASS | 0.030 +/- 0.002 dB at 19431.8 m vs limit 0.100 dB |
| FS-08 loss | PASS | 0.071 +/- 0.002 dB at 21847.7 m vs limit 0.100 dB |
| unexpected event at 16199.9 m | FAIL | loss 0.849 +/- 0.002 dB (threshold 0.10 dB) |
