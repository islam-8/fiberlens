# FiberLens validation report

| id | requirement | observed | limit | status |
|---|---|---|---|---|
| R-FA-1 | False mid-span events per 100 km of event-free fibre | 0 | <= 0.5 | PASS |
| R-FA-2 | Far end located within 2 pulse widths when >= 8 dB of dynamic range remains | 1 | >= 0.95 | PASS |
| R-DET-1 | P(detect) of events with apparent loss >= 0.15 dB (SNR margin >= 8 dB) | 0.999 | >= 0.95 | PASS |
| R-DET-2 | P(detect) of events with apparent loss >= 0.50 dB | 1 | >= 0.99 | PASS |
| R-DET-3 | P(detect) of connectors with reflectance >= -55 dB (SNR margin >= 8 dB) | 1 | >= 0.95 | PASS |
| R-DET-4 | False events per 100 km on links that contain real events | 0.03322 | <= 0.5 | PASS |
| R-ACC-1 | Loss bias (SNR margin >= 8 dB), dB | -0.00012 | abs<= 0.01 | PASS |
| R-ACC-2 | Loss RMS error, dB | 0.003891 | <= 0.03 | PASS |
| R-ACC-3 | Loss absolute error, 95th percentile, dB | 0.006439 | <= 0.06 | PASS |
| R-ACC-4 | Fraction of losses within the reported 1-sigma (nominal 0.68; optimistic or useless if outside) | 0.8014 | between [0.6, 0.9] | PASS |
| R-ACC-5 | Fraction of losses within the reported 2-sigma (nominal 0.95) | 0.9516 | >= 0.92 | PASS |
| R-ACC-5b | Fraction of losses within the reported 3-sigma (nominal 0.997) | 0.9825 | >= 0.97 | PASS |
| R-ACC-6 | Event position error, 95th percentile, in pulse widths | 0.1623 | <= 0.75 | PASS |
| R-ACC-7 | Reflectance error (unsaturated, R < -38 dB), 95th percentile, dB | 0.2805 | <= 1.0 | PASS |
| R-ACC-8 | Far-end position error, 95th percentile, in pulse widths | 0.0519 | <= 0.75 | PASS |
| R-ACC-9 | Fraction of traces with the far end found (SNR margin >= 8 dB) | 0.996 | >= 0.95 | PASS |
| R-ACC-10 | Span-loss error, 95th percentile, dB | 0.01142 | <= 0.1 | PASS |
| R-ACC-11 | Mean fibre-attenuation error, 95th percentile, dB/km | 0.002162 | <= 0.01 | PASS |
| R-BI-1 | Fraction of splices that receive a bidirectional loss | 0.999 | >= 0.9 | PASS |
| R-BI-2 | Bidirectional splice-loss RMS error, dB | 0.002127 | <= 0.02 | PASS |
| R-BI-3 | RMS-error improvement over unidirectional measurement | 37.77 | >= 3.0 | PASS |
| R-BI-4 | Back-scatter-step (MFD-mismatch) estimate RMS error, dB | 0.002125 | <= 0.03 | PASS |
| R-RES-1 | Two 0.3 dB splices >= 8 pulse widths apart are resolved and measured (+/-0.1 dB) | 1 | >= 0.9 | PASS |
| R-RES-2 | Two reflective connectors >= 8 pulse widths apart are resolved and measured | 1 | >= 0.9 | PASS |
| R-RES-3 | A splice >= 16 pulse widths after a saturating reflection is measured correctly | 0.975 | >= 0.9 | PASS |
| R-RES-4 | Unresolved or mis-measured event pairs (spacing >= 3 pulse widths) that carry NO warning flag | 0.00625 | <= 0.02 | PASS |
| R-GH-1 | Traces in which an in-fibre ghost is reported as a real event without a ghost flag | 0.02676 | <= 0.1 | PASS |
| R-GH-2 | Far end found despite strong reflections and ghosts | 1 | >= 0.95 | PASS |
| R-VER-1 | Healthy links wrongly rejected (verdict FAIL) | 0 | <= 0.02 | PASS |
| R-VER-2 | Defective links rejected (verdict FAIL) | 1 | >= 0.95 | PASS |
| R-VER-3 | Healthy links that receive a clean PASS (remainder INCONCLUSIVE) | 0.8533 | >= 0.6 | PASS |

experiments run: bidirectional, detection, false_alarm, ghosts, resolution, verdicts
**Overall: PASS**
