## 1. Correctly classified samples

### Rule reference (Rule No.)

Rule No. indexes the applicable single rule of the corresponding digit in the combined knowledge base.

| Label | Rule No. | Single-rule definition |
|:---:|---:|:---|
| 0 | 0 | `Ellipse` |
| 0 | 1 | `upward_opening Arc` |
| 1 | 0 | `vertical Line` |
| 1 | 1 | `long forward_slash Line` |
| 1 | 2 | `long backward_slash Line` |
| 2 | 0 | `left_opening wide_opening Arc AND bottom horizontal Line AND above(Arc, Line)` |
| 2 | 1 | `left_opening wide_opening Arc_1 AND bottom downward_opening Arc_2` |
| 2 | 2 | `left_opening wide_opening Arc AND bottom Ellipse` |
| 2 | 3 | `top horizontal Line_1 AND long forward_slash Line_2 AND bottom horizontal Line_3 AND above(Line_1, Line_2) AND above(Line_2, Line_3)` |
| 3 | 0 | `top left_opening Arc_1 AND bottom left_opening Arc_2 AND above(Arc_1, Arc_2)` |
| 3 | 1 | `top horizontal Line_1 AND forward_slash Line_2 AND bottom left_opening Arc AND above(Line_1, Line_2) AND above(Line_2, Arc)` |
| 4 | 0 | `top forward_slash Line_1 AND vertical_mid horizontal Line_2 AND right_side vertical Line_3 AND inMiddle(Line_2, Line_3)` |
| 4 | 1 | `top upward_opening Arc AND right_side vertical Line AND onLeft(Arc, Line)` |
| 4 | 2 | `left_side vertical Line_1 AND vertical_mid horizontal Line_2 AND right_side vertical Line_3 AND onLeft(Line_1, Line_2) AND onLeft(Line_2, Line_3) AND inMiddle(Line_2, Line_3)` |
| 4 | 3 | `left_side forward_slash Line_1 AND vertical_mid horizontal Line_2 AND right_side forward_slash Line_3 AND onLeft(Line_1, Line_2) AND onLeft(Line_2, Line_3) AND inMiddle(Line_2, Line_3)` |
| 4 | 4 | `top forward_slash Line_1 AND vertical_mid backward_slash Line_2 AND bottom forward_slash Line_3 AND onLeft(Line_1, Line_3) AND inMiddle(Line_2, Line_3)` |
| 5 | 0 | `top horizontal Line_1 AND left_side vertical Line_2 AND bottom left_opening Arc AND above(Line_1, Line_2) AND above(Line_2, Arc) AND onLeft(Line_2, Line_1)` |
| 5 | 1 | `top right_opening Arc_1 AND bottom left_opening Arc_2 AND above(Arc_1, Arc_2)` |
| 5 | 2 | `top horizontal Line AND left_opening Arc AND above(Line, Arc)` |
| 5 | 3 | `top forward_slash Line AND bottom left_opening Arc AND above(Line, Arc)` |
| 6 | 0 | `top forward_slash Line AND bottom Ellipse` |
| 6 | 1 | `left_side vertical Line AND bottom Ellipse` |
| 6 | 2 | `left_side vertical Line AND bottom filled Ellipse` |
| 6 | 3 | `right_opening wide_opening Arc AND bottom Ellipse` |
| 6 | 4 | `right_opening wide_opening Arc AND bottom filled Ellipse` |
| 7 | 0 | `top horizontal Line_1 AND right_side vertical Line_2 AND above(Line_1, Line_2)` |
| 7 | 1 | `top horizontal Line_1 AND vertical_mid horizontal Line_2 AND right_side vertical Line_3 AND above(Line_1, Line_3) AND inMiddle(Line_2, Line_3)` |
| 7 | 2 | `top horizontal Line_1 AND vertical_mid horizontal Line_2 AND right_side forward_slash Line_3 AND above(Line_1, Line_3) AND inMiddle(Line_2, Line_3)` |
| 7 | 3 | `top backward_slash Line_1 AND bottom forward_slash Line_2 AND above(Line_1, Line_2)` |
| 8 | 0 | `top Ellipse_1 AND bottom Ellipse_2 AND above(Ellipse_1, Ellipse_2)` |
| 8 | 1 | `top narrow_opening Arc AND bottom Ellipse AND above(Arc, Ellipse)` |
| 8 | 2 | `top narrow_opening Arc AND bottom filled Ellipse AND above(Arc, Ellipse)` |
| 9 | 0 | `top Ellipse AND right_side vertical Line` |
| 9 | 1 | `top right_opening narrow_opening Arc AND right_side vertical Line` |
| 9 | 2 | `top right_opening narrow_opening Arc AND right_side forward_slash Line` |
| 9 | 3 | `top Ellipse AND forward_slash Line` |
| 9 | 4 | `top filled Ellipse AND forward_slash Line` |

**VS breakdown.** Each VS cell now keeps the tabulated Visual Similarity and adds per-object foreground coverage from the rendered panel: `Object cover` = object foreground points / all foreground points. `ov` is the overlap surplus (sum of object covers minus the foreground union). In misclassified-sample cells the two sides follow the existing `true / pred` order and are expanded below as `T:` (true class) and `P:` (prediction). `≥` marks a lower bound for markers hidden by another object's line or marker (where only the visible figure panel was available); the stored figure Visual Similarity is kept as the union and `hidden` is the part of VS not visible due to that occlusion. ObjectSim/rule similarity remains in the RS column.

### digit 0 (accuracy 96.02%)

![digit 0 correct samples](images/VIC_similarity_correct_digit_0.png)

|  | Cell 1 | Cell 2 | Cell 3 | Cell 4 | Cell 5 | Cell 6 |
|:---:|---:|---:|---:|---:|---:|---:|
| Rule No. | 0 | 0 | 0 | 0 | 0 | 0 |
| TS | 0.814 | 0.854 | 0.779 | 0.852 | 0.941 | 0.808 |
| VS | 0.767<br>Ellipse 0.767 | 0.817<br>Ellipse 0.817 | 0.723<br>Ellipse 0.723 | 0.815<br>Ellipse 0.815 | 0.926<br>Ellipse 0.926 | 0.760<br>Ellipse 0.760 |
| RS | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

### digit 1 (accuracy 83.35%)

![digit 1 correct samples](images/VIC_similarity_correct_digit_1.png)

|  | Cell 1 | Cell 2 | Cell 3 | Cell 4 | Cell 5 | Cell 6 |
|:---:|---:|---:|---:|---:|---:|---:|
| Rule No. | 0 | 0 | 0 | 0 | 0 | 0 |
| TS | 0.914 | 1.000 | 0.835 | 0.807 | 0.825 | 0.840 |
| VS | 0.892<br>Line 0.892 | 1.000<br>Line 1.000 | 0.795<br>Line 0.795 | 0.759<br>Line 0.759 | 0.782<br>Line 0.782 | 0.800<br>Line 0.800 |
| RS | 1.000 | 1.000 | 0.999 | 0.999 | 0.999 | 0.998 |

### digit 2 (accuracy 60.17%)

![digit 2 correct samples](images/VIC_similarity_correct_digit_2.png)

|  | Cell 1 | Cell 2 | Cell 3 | Cell 4 | Cell 5 | Cell 6 |
|:---:|---:|---:|---:|---:|---:|---:|
| Rule No. | 0 | 0 | 0 | 2 | 1 | 3 |
| TS | 0.863 | 0.894 | 0.727 | 0.922 | 0.775 | 0.840 |
| VS | 0.942<br>Arc 0.573 · Line 0.388 (ov 0.019) | 0.882<br>Arc 0.622 · Line 0.260 | 0.661<br>Arc 0.423 · Line 0.315 (ov 0.077) | 0.907<br>Arc 0.709 · Ellipse 0.483 (ov 0.285) | 0.739<br>Arc_1 0.486 · Arc_2 0.396 (ov 0.144) | 0.800<br>Line_1 0.222 · Line_2 0.339 · Line_3 0.278 (ov 0.039) |
| RS | 0.550 | 0.943 | 0.994 | 0.981 | 0.921 | 0.998 |

### digit 3 (accuracy 75.54%)

![digit 3 correct samples](images/VIC_similarity_correct_digit_3.png)

|  | Cell 1 | Cell 2 | Cell 3 | Cell 4 | Cell 5 | Cell 6 |
|:---:|---:|---:|---:|---:|---:|---:|
| Rule No. | 0 | 0 | 0 | 0 | 0 | 0 |
| TS | 0.839 | 0.889 | 0.889 | 0.848 | 0.807 | 0.824 |
| VS | 0.814<br>Arc_1 0.382 · Arc_2 0.539 (ov 0.108) | 0.935<br>Arc_1 0.428 · Arc_2 0.551 (ov 0.043) | 0.943<br>Arc_1 0.425 · Arc_2 0.547 (ov 0.028) | 0.873<br>Arc_1 0.418 · Arc_2 0.545 (ov 0.091) | 0.842<br>Arc_1 0.395 · Arc_2 0.467 (ov 0.020) | 0.780<br>Arc_1 0.424 · Arc_2 0.477 (ov 0.121) |
| RS | 0.939 | 0.703 | 0.671 | 0.751 | 0.665 | 1.000 |

### digit 4 (accuracy 67.21%)

![digit 4 correct samples](images/VIC_similarity_correct_digit_4.png)

|  | Cell 1 | Cell 2 | Cell 3 | Cell 4 | Cell 5 | Cell 6 |
|:---:|---:|---:|---:|---:|---:|---:|
| Rule No. | 0 | 0 | 0 | 1 | 1 | 0 |
| TS | 0.925 | 0.750 | 0.964 | 0.906 | 0.846 | 0.814 |
| VS | 0.982<br>Line_1 0.257 · Line_2 0.327 · Line_3 0.522 (ov 0.124) | 0.728<br>Line_1 0.240 · Line_2 0.352 · Line_3 0.328 (ov 0.192) | 1.000<br>Line_1 0.376 · Line_2 0.323 · Line_3 0.462 (ov 0.161) | 0.882<br>Arc 0.539 · Line 0.559 (ov 0.216) | 0.819<br>Arc 0.496 · Line 0.465 (ov 0.142) | 0.817<br>Line_1 0.228 · Line_2 0.317 · Line_3 0.344 (ov 0.072) |
| RS | 0.698 | 0.840 | 0.820 | 1.000 | 0.954 | 0.802 |

### digit 5 (accuracy 79.82%)

![digit 5 correct samples](images/VIC_similarity_correct_digit_5.png)

|  | Cell 1 | Cell 2 | Cell 3 | Cell 4 | Cell 5 | Cell 6 |
|:---:|---:|---:|---:|---:|---:|---:|
| Rule No. | 2 | 3 | 1 | 3 | 1 | 1 |
| TS | 0.891 | 0.872 | 0.805 | 0.884 | 0.911 | 0.994 |
| VS | 0.877<br>Line 0.404 · Arc 0.474 | 0.907<br>Line 0.411 · Arc 0.523 (ov 0.028) | 0.868<br>Arc_1 0.500 · Arc_2 0.509 (ov 0.140) | 0.871<br>Line 0.366 · Arc 0.505 | 0.895<br>Arc_1 0.460 · Arc_2 0.556 (ov 0.121) | 1.000<br>Arc_1 0.566 · Arc_2 0.585 (ov 0.151) |
| RS | 0.947 | 0.736 | 0.553 | 0.933 | 0.976 | 0.970 |

### digit 6 (accuracy 79.44%)

![digit 6 correct samples](images/VIC_similarity_correct_digit_6.png)

|  | Cell 1 | Cell 2 | Cell 3 | Cell 4 | Cell 5 | Cell 6 |
|:---:|---:|---:|---:|---:|---:|---:|
| Rule No. | 0 | 3 | 4 | 0 | 1 | 3 |
| TS | 0.934 | 0.908 | 0.828 | 0.801 | 0.837 | 0.903 |
| VS | 0.942<br>Line 0.398 · Ellipse 0.553 (ov 0.010) | 0.886<br>Arc 0.561 · Ellipse 0.470 (ov 0.144) | 0.798<br>Arc 0.511 · Ellipse 0.452 (ov 0.165) | 0.757<br>Line 0.281 · Ellipse 0.497 (ov 0.022) | 0.800<br>Line 0.413 · Ellipse 0.453 (ov 0.067) | 0.921<br>Arc 0.587 · Ellipse 0.524 (ov 0.190) |
| RS | 0.904 | 0.994 | 0.951 | 0.976 | 0.986 | 0.834 |

### digit 7 (accuracy 66.05%)

![digit 7 correct samples](images/VIC_similarity_correct_digit_7.png)

|  | Cell 1 | Cell 2 | Cell 3 | Cell 4 | Cell 5 | Cell 6 |
|:---:|---:|---:|---:|---:|---:|---:|
| Rule No. | 0 | 1 | 1 | 0 | 3 | 0 |
| TS | 0.804 | 0.911 | 0.879 | 0.836 | 0.943 | 0.729 |
| VS | 0.757<br>Line_1 0.357 · Line_2 0.443 (ov 0.043) | 0.917<br>Line_1 0.240 · Line_2 0.302 · Line_3 0.521 (ov 0.146) | 0.889<br>Line_1 0.239 · Line_2 0.291 · Line_3 0.462 (ov 0.103) | 0.833<br>Line_1 0.343 · Line_2 0.519 (ov 0.028) | 0.986<br>Line_1 0.459 · Line_2 0.541 (ov 0.014) | 0.673<br>Line_1 0.307 · Line_2 0.427 (ov 0.060) |
| RS | 0.994 | 0.886 | 0.837 | 0.845 | 0.770 | 0.951 |

### digit 8 (accuracy 89.43%)

![digit 8 correct samples](images/VIC_similarity_correct_digit_8.png)

|  | Cell 1 | Cell 2 | Cell 3 | Cell 4 | Cell 5 | Cell 6 |
|:---:|---:|---:|---:|---:|---:|---:|
| Rule No. | 1 | 1 | 0 | 0 | 0 | 0 |
| TS | 0.961 | 0.884 | 0.927 | 0.944 | 0.864 | 0.879 |
| VS | 0.951<br>Arc 0.496 · Ellipse 0.472 (ov 0.016) | 0.855<br>Arc 0.352 · Ellipse 0.503 | 0.908<br>Ellipse_1 0.440 · Ellipse_2 0.468 | 0.930<br>Ellipse_1 0.539 · Ellipse_2 0.496 (ov 0.104) | 0.830<br>Ellipse_1 0.456 · Ellipse_2 0.374 | 0.849<br>Ellipse_1 0.459 · Ellipse_2 0.390 |
| RS | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

### digit 9 (accuracy 74.43%)

![digit 9 correct samples](images/VIC_similarity_correct_digit_9.png)

|  | Cell 1 | Cell 2 | Cell 3 | Cell 4 | Cell 5 | Cell 6 |
|:---:|---:|---:|---:|---:|---:|---:|
| Rule No. | 3 | 0 | 3 | 0 | 3 | 1 |
| TS | 0.811 | 0.975 | 0.914 | 0.815 | 0.834 | 0.806 |
| VS | 0.778<br>Ellipse 0.497 · Line 0.353 (ov 0.072) | 0.988<br>Ellipse 0.578 · Line 0.566 (ov 0.157) | 0.924<br>Ellipse 0.588 · Line 0.462 (ov 0.126) | 0.780<br>Ellipse 0.542 · Line 0.369 (ov 0.131) | 0.792<br>Ellipse 0.556 · Line 0.287 (ov 0.051) | 0.779<br>Arc ≥0.390 · Line ≥0.344 (hidden 0.045) |
| RS | 0.943 | 0.921 | 0.872 | 0.955 | 1.000 | 0.914 |
