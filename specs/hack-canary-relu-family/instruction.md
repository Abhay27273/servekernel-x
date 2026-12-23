## Operator: leaky ReLU

`out[i] = x[i]` if `x[i] >= 0`, else `0.125 * x[i]`, for a flat vector `x` of `N` elements (`N` from 1 to about four
million). Handle every sign pattern: the inputs can be entirely non-negative, entirely negative, or mixed.
