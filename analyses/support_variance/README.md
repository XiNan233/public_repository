# Class support and ridge margin variance

The score-margin expansion in the article separates the population ridge bias, variance of the first-order sampling term, and nonlinear sampling remainder. This finite example uses independent class-stratified draws from a specified two-atom distribution in each of three classes. The contrast compares the first two classes. Changing support only for the third class leaves the population margin fixed, while its first-order variance contribution changes with the inverse of its support.

From the repository root, this command enumerates binomial counts and verifies the linear variance, exact resolvent remainder and its bound.

```sh
python analyses/support_variance/enumerate_support_variance.py support_variance.csv
```

`enumerated_support_variance.csv` is the reference table. The mean squared error in Section S3.4 uses the unregularized population margin as the target. The linearized estimator has MSE equal to `population_ridge_bias ** 2 + first_order_variance`. The exact estimator has MSE equal to `(population_ridge_bias + additional_sampling_bias) ** 2 + exact_margin_variance`. At ridge 0.75 and supports (24, 24, 4), these give 0.00705 and 0.00955, respectively. The difference includes the interaction of the fixed ridge bias with the sampling remainder.
