# FaceGuard results

Total labelled attempts: 23
Identity threshold (cosine): 0.363
AI anti-spoofing threshold (mean real probability): 0.30

| Presentation | Attempts | Identity check passed | Head turns passed | AI check passed | ACCESS GRANTED | Median identity score | Median AI real score | Median time (s) |
|---|---|---|---|---|---|---|---|---|
| Genuine (Zubair, live) | 9 | 100% | 100% | 100% | **100%** | 0.849 | 0.63 | 7.1 |
| Photo on phone screen | 4 | 100% | 0% | 0% | **0%** | 0.749 | 0.00 | 5.6 |
| Video replay on screen | 10 | 100% | 80% | 0% | **0%** | 0.728 | 0.00 | 10.4 |

## Error rates

- FNMR (genuine rejected by identity check): 0%
- BPCER, head turns (genuine failing the turns): 0%
- BPCER, AI check (genuine judged fake): 0%
- Genuine attempts granted access: 100%
- Photo on phone screen: IAPMR (fools identity alone) 100%, APCER head turns 0%, APCER AI check 0%, fools full system 0%
- Video replay on screen: IAPMR (fools identity alone) 100%, APCER head turns 80%, APCER AI check 0%, fools full system 0%
- All attacks: identity alone unlocked 100%, identity + head turns 57%, full FaceGuard 0%

## AI anti-spoofing score (real vs attack)

- Live attempts: 9, attack attempts: 14
- AUC: 1.000, d-prime: 7.42
- EER: 0.0% at threshold 0.47

## Why attempts were denied

- Photo on phone screen: face lost (4)
- Video replay on screen: AI check: looks like a screen or photo (real 0.00) (8), turned the wrong way (asked RIGHT) (1), more than one face (1)
