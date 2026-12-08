# EXP-008 generated results
Metrics are acc/wF1/macro-F1 on the aligned 2,610-row MELD test set.
## Main comparison
| method | acc | wF1 | macro-F1 |
|---|---:|---:|---:|
| AMB-DSGDN | 67.55 | 66.00 | 48.60 |
| DiGemo | 67.47 | 66.11 | 49.48 |
| MV5 text-view majority | 68.01 | 66.91 | 51.20 |

## Transition against DiGemo
- newly correct: 46
- newly wrong: 32
- net correct utterances: 14

## Correct-count distribution over AMB/DiG/TXT/CAT
{
  "0": 716,
  "1": 100,
  "2": 68,
  "3": 98,
  "4": 1628
}

## Text-view redundancy
| left   | right   |   prediction_agreement |   error_jaccard |
|:-------|:--------|-----------------------:|----------------:|
| AMB    | DiG     |                  0.909 |           0.814 |
| AMB    | TXT     |                  0.909 |           0.841 |
| AMB    | CAT     |                  0.924 |           0.853 |
| AMB    | A_t     |                  0.77  |           0.615 |
| AMB    | D_t     |                  0.907 |           0.812 |
| DiG    | TXT     |                  0.911 |           0.845 |
| DiG    | CAT     |                  0.915 |           0.827 |
| DiG    | A_t     |                  0.755 |           0.596 |
| DiG    | D_t     |                  0.942 |           0.882 |
| TXT    | CAT     |                  0.938 |           0.883 |
| TXT    | A_t     |                  0.746 |           0.594 |
| TXT    | D_t     |                  0.909 |           0.839 |
| CAT    | A_t     |                  0.756 |           0.6   |
| CAT    | D_t     |                  0.908 |           0.819 |
| A_t    | D_t     |                  0.76  |           0.609 |

## Length failure analysis
| length_bin   |   n |   mv5_acc |   AMB_acc |   DiG_acc |   TXT_acc |   CAT_acc |   all_primary_wrong_frac |   neutral_frac |
|:-------------|----:|----------:|----------:|----------:|----------:|----------:|-------------------------:|---------------:|
| 1-2          | 502 |     0.759 |     0.761 |     0.747 |     0.735 |     0.753 |                    0.203 |          0.498 |
| 3-5          | 624 |     0.71  |     0.707 |     0.707 |     0.71  |     0.712 |                    0.247 |          0.474 |
| 6-10         | 704 |     0.665 |     0.662 |     0.661 |     0.67  |     0.658 |                    0.29  |          0.497 |
| 11-20        | 637 |     0.626 |     0.617 |     0.62  |     0.622 |     0.626 |                    0.327 |          0.457 |
| 21+          | 143 |     0.587 |     0.566 |     0.594 |     0.559 |     0.517 |                    0.336 |          0.483 |

## Dialogue bootstrap, MV5 minus comparator
| comparison    | metric   |   q2.5 |   median |   q97.5 |   frac_positive |
|:--------------|:---------|-------:|---------:|--------:|----------------:|
| MV5_minus_DiG | wf1      |  0.049 |    0.793 |   1.58  |           0.981 |
| MV5_minus_DiG | macro_f1 |  0.066 |    1.687 |   3.592 |           0.977 |
| MV5_minus_DiG | acc      | -0.168 |    0.537 |   1.265 |           0.925 |
| MV5_minus_AMB | wf1      |  0.062 |    0.898 |   1.762 |           0.984 |
| MV5_minus_AMB | macro_f1 |  1.018 |    2.582 |   4.43  |           1     |
| MV5_minus_AMB | acc      | -0.334 |    0.456 |   1.245 |           0.855 |

## Weak-modality rescue
| rule                            |   overrides |   rescued |   broken |    acc |    wf1 |   macro_f1 |
|:--------------------------------|------------:|----------:|---------:|-------:|-------:|-----------:|
| low_consensus_2_of_3_weak_agree |          79 |        15 |       20 | 67.816 | 66.684 |     50.387 |
| low_consensus_3_of_3_weak_agree |          29 |         6 |        6 | 68.008 | 66.898 |     50.795 |

## Vote reliability
|   votes |    n |    acc |   share_of_errors |
|--------:|-----:|-------:|------------------:|
|       2 |   36 | 27.778 |             3.114 |
|       3 |  222 | 44.144 |            14.85  |
|       4 |  548 | 53.285 |            30.659 |
|       5 | 1804 | 76.22  |            51.377 |

## Top remaining MV5 confusions
|                         |   count |
|:------------------------|--------:|
| ('joy', 'neutral')      |      97 |
| ('anger', 'neutral')    |      78 |
| ('sadness', 'neutral')  |      74 |
| ('neutral', 'joy')      |      66 |
| ('surprise', 'neutral') |      43 |
| ('neutral', 'anger')    |      42 |
| ('neutral', 'surprise') |      37 |
| ('anger', 'surprise')   |      37 |
| ('surprise', 'anger')   |      34 |
| ('sadness', 'anger')    |      29 |
| ('surprise', 'joy')     |      27 |
| ('neutral', 'sadness')  |      25 |
| ('joy', 'surprise')     |      25 |
| ('disgust', 'neutral')  |      23 |
| ('fear', 'neutral')     |      22 |

## Top all-primary-wrong confusions
|                         |   count |
|:------------------------|--------:|
| ('joy', 'neutral')      |      92 |
| ('sadness', 'neutral')  |      71 |
| ('anger', 'neutral')    |      70 |
| ('neutral', 'joy')      |      46 |
| ('surprise', 'neutral') |      42 |
| ('neutral', 'anger')    |      35 |
| ('surprise', 'anger')   |      32 |
| ('sadness', 'anger')    |      28 |
| ('surprise', 'joy')     |      26 |
| ('anger', 'surprise')   |      25 |
| ('neutral', 'surprise') |      23 |
| ('disgust', 'neutral')  |      23 |
| ('joy', 'surprise')     |      20 |
| ('fear', 'neutral')     |      20 |
| ('neutral', 'sadness')  |      17 |

## Final-epoch robustness
- AMB_final: 66.97/65.64/48.22
- DiG_final: 66.48/65.15/47.21
- MV5_final: 67.09/66.10/50.01
