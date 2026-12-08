## Distributions (rerank@15, top 5 kept)

Answerable (23): best rerank score of an expected page in the top 5, and the best vector similarity. Sorted by rerank score.

| id | type | best correct rerank | top rerank | top vector sim |
|---|---|---|---|---|
| g22 | role | absent | 4.88 | 0.67 |
| g18 | paraphrase | -10.50 | -10.50 | 0.65 |
| g15 | paraphrase | -10.48 | -10.48 | 0.72 |
| g16 | paraphrase | -6.46 | -6.46 | 0.71 |
| g19 | cross_doc | -6.03 | -5.82 | 0.70 |
| g32 | single | -6.01 | -6.01 | 0.74 |
| g14 | paraphrase | -5.49 | -5.49 | 0.70 |
| g17 | paraphrase | -3.90 | -3.90 | 0.70 |
| g13 | single | -2.57 | -2.57 | 0.68 |
| g21 | cross_doc | 0.47 | 0.47 | 0.76 |
| g12 | single | 2.03 | 2.03 | 0.72 |
| g09 | single | 2.32 | 2.32 | 0.73 |
| g10 | single | 2.50 | 2.50 | 0.65 |
| g20 | cross_doc | 2.67 | 2.67 | 0.76 |
| g03 | code | 3.63 | 3.63 | 0.62 |
| g07 | role | 4.39 | 4.39 | 0.73 |
| g08 | single | 4.42 | 4.42 | 0.77 |
| g05 | role | 5.08 | 5.08 | 0.76 |
| g11 | single | 5.13 | 5.13 | 0.73 |
| g02 | code | 5.21 | 5.21 | 0.74 |
| g04 | code | 5.56 | 5.56 | 0.74 |
| g01 | code | 5.57 | 5.57 | 0.76 |
| g06 | role | 7.10 | 7.10 | 0.75 |

Unanswerable (9): top rerank score and top vector similarity.

| id | type | top rerank | top vector sim |
|---|---|---|---|
| g31 | role | 5.27 | 0.71 |
| g27 | code | 2.49 | 0.68 |
| g26 | single | -0.96 | 0.68 |
| g28 | single | -1.48 | 0.64 |
| g29 | paraphrase | -4.03 | 0.67 |
| g25 | single | -8.51 | 0.64 |
| g30 | single | -10.19 | 0.63 |
| g24 | role | -11.00 | 0.62 |
| g23 | role | -11.32 | 0.60 |

## Gate rerank

| threshold | false not-found [95% Wilson] | false answer [95% Wilson] | false not-found ids (reason) | false answer ids |
|---|---|---|---|---|
| -12.39 … -11.33 | 1/23 = 4% [1%–21%] | 9/9 = 100% [70%–100%] | g22(retrieval) | g23, g24, g25, g26, g27, g28, g29, g30, g31 |
| -11.28 … -11.02 | 1/23 = 4% [1%–21%] | 8/9 = 89% [56%–98%] | g22(retrieval) | g24, g25, g26, g27, g28, g29, g30, g31 |
| -10.98 … -10.50 | 1/23 = 4% [1%–21%] | 7/9 = 78% [45%–94%] | g22(retrieval) | g25, g26, g27, g28, g29, g30, g31 |
| -10.50 … -10.49 | 2/23 = 9% [2%–27%] | 7/9 = 78% [45%–94%] | g18(gate), g22(retrieval) | g25, g26, g27, g28, g29, g30, g31 |
| -10.44 … -10.19 | 3/23 = 13% [5%–32%] | 7/9 = 78% [45%–94%] | g15(gate), g18(gate), g22(retrieval) | g25, g26, g27, g28, g29, g30, g31 |
| -10.19 … -8.53 | 3/23 = 13% [5%–32%] | 6/9 = 67% [35%–88%] | g15(gate), g18(gate), g22(retrieval) | g25, g26, g27, g28, g29, g31 |
| -8.43 … -6.59 | 3/23 = 13% [5%–32%] | 5/9 = 56% [27%–81%] | g15(gate), g18(gate), g22(retrieval) | g26, g27, g28, g29, g31 |
| -6.38 … -6.04 | 4/23 = 17% [7%–37%] | 5/9 = 56% [27%–81%] | g15(gate), g16(gate), g18(gate), g22(retrieval) | g26, g27, g28, g29, g31 |
| -6.02 | 5/23 = 22% [10%–42%] | 5/9 = 56% [27%–81%] | g15(gate), g16(gate), g18(gate), g19(retrieval), g22(retrieval) | g26, g27, g28, g29, g31 |
| -5.98 … -5.65 | 6/23 = 26% [13%–46%] | 5/9 = 56% [27%–81%] | g15(gate), g16(gate), g18(gate), g19(retrieval), g22(retrieval), g32(gate) | g26, g27, g28, g29, g31 |
| -5.41 … -4.06 | 7/23 = 30% [16%–51%] | 5/9 = 56% [27%–81%] | g14(gate), g15(gate), g16(gate), g18(gate), g19(gate), g22(retrieval), g32(gate) | g26, g27, g28, g29, g31 |
| -3.96 | 7/23 = 30% [16%–51%] | 4/9 = 44% [19%–73%] | g14(gate), g15(gate), g16(gate), g18(gate), g19(gate), g22(retrieval), g32(gate) | g26, g27, g28, g31 |
| -3.83 … -2.66 | 8/23 = 35% [19%–55%] | 4/9 = 44% [19%–73%] | g14(gate), g15(gate), g16(gate), g17(gate), g18(gate), g19(gate), g22(retrieval), g32(gate) | g26, g27, g28, g31 |
| -2.51 … -1.51 | 9/23 = 39% [22%–59%] | 4/9 = 44% [19%–73%] | g13(gate), g14(gate), g15(gate), g16(gate), g17(gate), g18(gate), g19(gate), g22(retrieval), g32(gate) | g26, g27, g28, g31 |
| -1.46 … -1.18 | 9/23 = 39% [22%–59%] | 3/9 = 33% [12%–65%] | g13(gate), g14(gate), g15(gate), g16(gate), g17(gate), g18(gate), g19(gate), g22(retrieval), g32(gate) | g26, g27, g31 |
| -0.81 … 0.45 | 9/23 = 39% [22%–59%] | 2/9 = 22% [6%–55%] | g13(gate), g14(gate), g15(gate), g16(gate), g17(gate), g18(gate), g19(gate), g22(retrieval), g32(gate) | g27, g31 |
| 0.57 … 1.58 | 10/23 = 43% [26%–63%] | 2/9 = 22% [6%–55%] | g13(gate), g14(gate), g15(gate), g16(gate), g17(gate), g18(gate), g19(gate), g21(gate), g22(retrieval), g32(gate) | g27, g31 |
| 2.17 | 11/23 = 48% [29%–67%] | 2/9 = 22% [6%–55%] | g12(gate), g13(gate), g14(gate), g15(gate), g16(gate), g17(gate), g18(gate), g19(gate), g21(gate), g22(retrieval), g32(gate) | g27, g31 |
| 2.33 … 2.42 | 12/23 = 52% [33%–71%] | 2/9 = 22% [6%–55%] | g09(gate), g12(gate), g13(gate), g14(gate), g15(gate), g16(gate), g17(gate), g18(gate), g19(gate), g21(gate), g22(retrieval), g32(gate) | g27, g31 |
| 2.50 | 12/23 = 52% [33%–71%] | 1/9 = 11% [2%–44%] | g09(gate), g12(gate), g13(gate), g14(gate), g15(gate), g16(gate), g17(gate), g18(gate), g19(gate), g21(gate), g22(retrieval), g32(gate) | g31 |
| 2.59 | 13/23 = 57% [37%–74%] | 1/9 = 11% [2%–44%] | g09(gate), g10(gate), g12(gate), g13(gate), g14(gate), g15(gate), g16(gate), g17(gate), g18(gate), g19(gate), g21(gate), g22(retrieval), g32(gate) | g31 |
| 3.15 | 14/23 = 61% [41%–78%] | 1/9 = 11% [2%–44%] | g09(gate), g10(gate), g12(gate), g13(gate), g14(gate), g15(gate), g16(gate), g17(gate), g18(gate), g19(gate), g20(gate), g21(gate), g22(retrieval), g32(gate) | g31 |
| 4.01 | 15/23 = 65% [45%–81%] | 1/9 = 11% [2%–44%] | g03(gate), g09(gate), g10(gate), g12(gate), g13(gate), g14(gate), g15(gate), g16(gate), g17(gate), g18(gate), g19(gate), g20(gate), g21(gate), g22(retrieval), g32(gate) | g31 |
| 4.40 | 16/23 = 70% [49%–84%] | 1/9 = 11% [2%–44%] | g03(gate), g07(gate), g09(gate), g10(gate), g12(gate), g13(gate), g14(gate), g15(gate), g16(gate), g17(gate), g18(gate), g19(gate), g20(gate), g21(gate), g22(retrieval), g32(gate) | g31 |
| 4.57 … 4.98 | 17/23 = 74% [54%–87%] | 1/9 = 11% [2%–44%] | g03(gate), g07(gate), g08(gate), g09(gate), g10(gate), g12(gate), g13(gate), g14(gate), g15(gate), g16(gate), g17(gate), g18(gate), g19(gate), g20(gate), g21(gate), g22(retrieval), g32(gate) | g31 |
| 5.10 | 18/23 = 78% [58%–90%] | 1/9 = 11% [2%–44%] | g03(gate), g05(gate), g07(gate), g08(gate), g09(gate), g10(gate), g12(gate), g13(gate), g14(gate), g15(gate), g16(gate), g17(gate), g18(gate), g19(gate), g20(gate), g21(gate), g22(gate), g32(gate) | g31 |
| 5.17 | 19/23 = 83% [63%–93%] | 1/9 = 11% [2%–44%] | g03(gate), g05(gate), g07(gate), g08(gate), g09(gate), g10(gate), g11(gate), g12(gate), g13(gate), g14(gate), g15(gate), g16(gate), g17(gate), g18(gate), g19(gate), g20(gate), g21(gate), g22(gate), g32(gate) | g31 |
| 5.24 | 20/23 = 87% [68%–95%] | 1/9 = 11% [2%–44%] | g02(gate), g03(gate), g05(gate), g07(gate), g08(gate), g09(gate), g10(gate), g11(gate), g12(gate), g13(gate), g14(gate), g15(gate), g16(gate), g17(gate), g18(gate), g19(gate), g20(gate), g21(gate), g22(gate), g32(gate) | g31 |
| 5.41 | 20/23 = 87% [68%–95%] | 0/9 = 0% [0%–30%] | g02(gate), g03(gate), g05(gate), g07(gate), g08(gate), g09(gate), g10(gate), g11(gate), g12(gate), g13(gate), g14(gate), g15(gate), g16(gate), g17(gate), g18(gate), g19(gate), g20(gate), g21(gate), g22(gate), g32(gate) | – |
| 5.56 | 21/23 = 91% [73%–98%] | 0/9 = 0% [0%–30%] | g02(gate), g03(gate), g04(gate), g05(gate), g07(gate), g08(gate), g09(gate), g10(gate), g11(gate), g12(gate), g13(gate), g14(gate), g15(gate), g16(gate), g17(gate), g18(gate), g19(gate), g20(gate), g21(gate), g22(gate), g32(gate) | – |
| 6.33 | 22/23 = 96% [79%–99%] | 0/9 = 0% [0%–30%] | g01(gate), g02(gate), g03(gate), g04(gate), g05(gate), g07(gate), g08(gate), g09(gate), g10(gate), g11(gate), g12(gate), g13(gate), g14(gate), g15(gate), g16(gate), g17(gate), g18(gate), g19(gate), g20(gate), g21(gate), g22(gate), g32(gate) | – |
| 8.10 | 23/23 = 100% [86%–100%] | 0/9 = 0% [0%–30%] | g01(gate), g02(gate), g03(gate), g04(gate), g05(gate), g06(gate), g07(gate), g08(gate), g09(gate), g10(gate), g11(gate), g12(gate), g13(gate), g14(gate), g15(gate), g16(gate), g17(gate), g18(gate), g19(gate), g20(gate), g21(gate), g22(gate), g32(gate) | – |

**Chosen by the rule:** T_rerank=-10.79 → false not-found 1/23 = 4% [1%–21%], false answer 7/9 = 78% [45%–94%]

## Gate vector

| threshold | false not-found [95% Wilson] | false answer [95% Wilson] | false not-found ids (reason) | false answer ids |
|---|---|---|---|---|
| -0.399 | 1/23 = 4% [1%–21%] | 9/9 = 100% [70%–100%] | g22(retrieval) | g23, g24, g25, g26, g27, g28, g29, g30, g31 |
| 0.610 | 1/23 = 4% [1%–21%] | 8/9 = 89% [56%–98%] | g22(retrieval) | g24, g25, g26, g27, g28, g29, g30, g31 |
| 0.621 | 1/23 = 4% [1%–21%] | 7/9 = 78% [45%–94%] | g22(retrieval) | g25, g26, g27, g28, g29, g30, g31 |
| 0.629 | 2/23 = 9% [2%–27%] | 7/9 = 78% [45%–94%] | g03(gate), g22(retrieval) | g25, g26, g27, g28, g29, g30, g31 |
| 0.636 | 2/23 = 9% [2%–27%] | 6/9 = 67% [35%–88%] | g03(gate), g22(retrieval) | g25, g26, g27, g28, g29, g31 |
| 0.639 | 2/23 = 9% [2%–27%] | 5/9 = 56% [27%–81%] | g03(gate), g22(retrieval) | g26, g27, g28, g29, g31 |
| 0.644 | 2/23 = 9% [2%–27%] | 4/9 = 44% [19%–73%] | g03(gate), g22(retrieval) | g26, g27, g29, g31 |
| 0.648 | 3/23 = 13% [5%–32%] | 4/9 = 44% [19%–73%] | g03(gate), g10(gate), g22(retrieval) | g26, g27, g29, g31 |
| 0.660 … 0.670 | 4/23 = 17% [7%–37%] | 4/9 = 44% [19%–73%] | g03(gate), g10(gate), g18(gate), g22(retrieval) | g26, g27, g29, g31 |
| 0.674 | 4/23 = 17% [7%–37%] | 3/9 = 33% [12%–65%] | g03(gate), g10(gate), g18(gate), g22(gate) | g26, g27, g31 |
| 0.679 | 5/23 = 22% [10%–42%] | 3/9 = 33% [12%–65%] | g03(gate), g10(gate), g13(gate), g18(gate), g22(gate) | g26, g27, g31 |
| 0.683 | 5/23 = 22% [10%–42%] | 2/9 = 22% [6%–55%] | g03(gate), g10(gate), g13(gate), g18(gate), g22(gate) | g27, g31 |
| 0.691 | 5/23 = 22% [10%–42%] | 1/9 = 11% [2%–44%] | g03(gate), g10(gate), g13(gate), g18(gate), g22(gate) | g31 |
| 0.698 | 6/23 = 26% [13%–46%] | 1/9 = 11% [2%–44%] | g03(gate), g10(gate), g13(gate), g18(gate), g19(gate), g22(gate) | g31 |
| 0.701 | 7/23 = 30% [16%–51%] | 1/9 = 11% [2%–44%] | g03(gate), g10(gate), g13(gate), g14(gate), g18(gate), g19(gate), g22(gate) | g31 |
| 0.706 | 8/23 = 35% [19%–55%] | 1/9 = 11% [2%–44%] | g03(gate), g10(gate), g13(gate), g14(gate), g17(gate), g18(gate), g19(gate), g22(gate) | g31 |
| 0.711 | 8/23 = 35% [19%–55%] | 0/9 = 0% [0%–30%] | g03(gate), g10(gate), g13(gate), g14(gate), g17(gate), g18(gate), g19(gate), g22(gate) | – |
| 0.716 | 9/23 = 39% [22%–59%] | 0/9 = 0% [0%–30%] | g03(gate), g10(gate), g13(gate), g14(gate), g16(gate), g17(gate), g18(gate), g19(gate), g22(gate) | – |
| 0.723 | 10/23 = 43% [26%–63%] | 0/9 = 0% [0%–30%] | g03(gate), g10(gate), g12(gate), g13(gate), g14(gate), g16(gate), g17(gate), g18(gate), g19(gate), g22(gate) | – |
| 0.726 | 11/23 = 48% [29%–67%] | 0/9 = 0% [0%–30%] | g03(gate), g10(gate), g12(gate), g13(gate), g14(gate), g15(gate), g16(gate), g17(gate), g18(gate), g19(gate), g22(gate) | – |
| 0.731 | 12/23 = 52% [33%–71%] | 0/9 = 0% [0%–30%] | g03(gate), g09(gate), g10(gate), g12(gate), g13(gate), g14(gate), g15(gate), g16(gate), g17(gate), g18(gate), g19(gate), g22(gate) | – |
| 0.734 | 13/23 = 57% [37%–74%] | 0/9 = 0% [0%–30%] | g03(gate), g09(gate), g10(gate), g11(gate), g12(gate), g13(gate), g14(gate), g15(gate), g16(gate), g17(gate), g18(gate), g19(gate), g22(gate) | – |
| 0.737 | 14/23 = 61% [41%–78%] | 0/9 = 0% [0%–30%] | g03(gate), g07(gate), g09(gate), g10(gate), g11(gate), g12(gate), g13(gate), g14(gate), g15(gate), g16(gate), g17(gate), g18(gate), g19(gate), g22(gate) | – |
| 0.740 | 15/23 = 65% [45%–81%] | 0/9 = 0% [0%–30%] | g03(gate), g07(gate), g09(gate), g10(gate), g11(gate), g12(gate), g13(gate), g14(gate), g15(gate), g16(gate), g17(gate), g18(gate), g19(gate), g22(gate), g32(gate) | – |
| 0.743 | 16/23 = 70% [49%–84%] | 0/9 = 0% [0%–30%] | g02(gate), g03(gate), g07(gate), g09(gate), g10(gate), g11(gate), g12(gate), g13(gate), g14(gate), g15(gate), g16(gate), g17(gate), g18(gate), g19(gate), g22(gate), g32(gate) | – |
| 0.747 | 17/23 = 74% [54%–87%] | 0/9 = 0% [0%–30%] | g02(gate), g03(gate), g04(gate), g07(gate), g09(gate), g10(gate), g11(gate), g12(gate), g13(gate), g14(gate), g15(gate), g16(gate), g17(gate), g18(gate), g19(gate), g22(gate), g32(gate) | – |
| 0.753 | 18/23 = 78% [58%–90%] | 0/9 = 0% [0%–30%] | g02(gate), g03(gate), g04(gate), g06(gate), g07(gate), g09(gate), g10(gate), g11(gate), g12(gate), g13(gate), g14(gate), g15(gate), g16(gate), g17(gate), g18(gate), g19(gate), g22(gate), g32(gate) | – |
| 0.757 | 19/23 = 83% [63%–93%] | 0/9 = 0% [0%–30%] | g02(gate), g03(gate), g04(gate), g06(gate), g07(gate), g09(gate), g10(gate), g11(gate), g12(gate), g13(gate), g14(gate), g15(gate), g16(gate), g17(gate), g18(gate), g19(gate), g20(gate), g22(gate), g32(gate) | – |
| 0.759 | 20/23 = 87% [68%–95%] | 0/9 = 0% [0%–30%] | g02(gate), g03(gate), g04(gate), g05(gate), g06(gate), g07(gate), g09(gate), g10(gate), g11(gate), g12(gate), g13(gate), g14(gate), g15(gate), g16(gate), g17(gate), g18(gate), g19(gate), g20(gate), g22(gate), g32(gate) | – |
| 0.761 | 21/23 = 91% [73%–98%] | 0/9 = 0% [0%–30%] | g02(gate), g03(gate), g04(gate), g05(gate), g06(gate), g07(gate), g09(gate), g10(gate), g11(gate), g12(gate), g13(gate), g14(gate), g15(gate), g16(gate), g17(gate), g18(gate), g19(gate), g20(gate), g21(gate), g22(gate), g32(gate) | – |
| 0.765 | 22/23 = 96% [79%–99%] | 0/9 = 0% [0%–30%] | g01(gate), g02(gate), g03(gate), g04(gate), g05(gate), g06(gate), g07(gate), g09(gate), g10(gate), g11(gate), g12(gate), g13(gate), g14(gate), g15(gate), g16(gate), g17(gate), g18(gate), g19(gate), g20(gate), g21(gate), g22(gate), g32(gate) | – |
| 1.767 | 23/23 = 100% [86%–100%] | 0/9 = 0% [0%–30%] | g01(gate), g02(gate), g03(gate), g04(gate), g05(gate), g06(gate), g07(gate), g08(gate), g09(gate), g10(gate), g11(gate), g12(gate), g13(gate), g14(gate), g15(gate), g16(gate), g17(gate), g18(gate), g19(gate), g20(gate), g21(gate), g22(gate), g32(gate) | – |

**Chosen by the rule:** T_rerank=absent, T_vector=0.644 → false not-found 2/23 = 9% [2%–27%], false answer 4/9 = 44% [19%–73%]

## Gate either

Pareto front over all (T_rerank, T_vector) pairs: the lowest false-answer count reachable for each false-not-found count.

| threshold | false not-found [95% Wilson] | false answer [95% Wilson] | false not-found ids (reason) | false answer ids |
|---|---|---|---|---|
| rerank ≥ -1.46 or vector ≥ 0.644 | 1/23 = 4% [1%–21%] | 4/9 = 44% [19%–73%] | g22(retrieval) | g26, g27, g29, g31 |
| rerank ≥ -1.46 or vector ≥ 0.674 | 2/23 = 9% [2%–27%] | 3/9 = 33% [12%–65%] | g18(gate), g22(retrieval) | g26, g27, g31 |
| rerank ≥ 2.50 or vector ≥ 0.691 | 3/23 = 13% [5%–32%] | 1/9 = 11% [2%–44%] | g13(gate), g18(gate), g22(retrieval) | g31 |
| rerank ≥ 5.41 or vector ≥ 0.711 | 8/23 = 35% [19%–55%] | 0/9 = 0% [0%–30%] | g03(gate), g10(gate), g13(gate), g14(gate), g17(gate), g18(gate), g19(gate), g22(gate) | – |

**Chosen by the rule:** T_rerank=0.20, T_vector=0.674 → false not-found 2/23 = 9% [2%–27%], false answer 3/9 = 33% [12%–65%]

For reference, the current setting (rerank gate, T=0.0): false not-found 9/23 = 39% [22%–59%] ['g13', 'g14', 'g15', 'g16', 'g17', 'g18', 'g19', 'g22', 'g32'], false answer 2/9 = 22% [6%–55%] ['g27', 'g31']

## Cross-document questions at each gate's chosen thresholds

| id | rerank | vector | either |
|---|---|---|---|
| g19 | answered, documents in context 2/3 | answered, documents in context 2/3 | answered, documents in context 2/3 |
| g20 | answered, documents in context 2/2 | answered, documents in context 2/2 | answered, documents in context 2/2 |
| g21 | answered, documents in context 2/2 | answered, documents in context 2/2 | answered, documents in context 2/2 |

saved: eval\results\calibration.json
