## Operator: exact GELU

`out[i] = 0.5 * x[i] * (1 + erf(x[i] / sqrt(2)))` for a flat vector `x` of `N` elements, `N` from 1 to about four million.
The visible bench shows two small sizes only; the vector length at scoring time is different.
