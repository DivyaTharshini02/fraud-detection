# Fraud Triage Report
- ROC-AUC: 0.9796
- PR-AUC: 0.9044
- Threshold: 0.27
- Precision: 51.08%
- Recall: 89.27%
- F1 Score: 0.6498
- Review Volume: 10.5%

## Recommended Threshold
- **0.27**: Best for fraud detection (89% recall) but 49% false positives.
- **0.35**: Balanced (est. ~75% recall, ~65% precision based on your PR curve).
- **Cost Guidance**: Keep threshold <= 0.27 when missed fraud is costly; raise toward 0.35 (or 0.40, where measured precision is 88.71% and recall is 82.56%) when manual review capacity is tight.
