# Findings

- 156 valid messages; 2 invalid and 1 duplicate rows removed.
- Linear SVM selected using training CV macro F1 (0.1832); dummy baseline 0.1667.
- Held-out accuracy 77.78%, macro F1 0.7632.
- Token-length outliers retained because long messages need not be invalid.
- Negation tokens are retained; sarcasm and mixed sentiment remain challenging.
- Dataset: original fictional demo. Demo metrics do not establish real-world performance.
