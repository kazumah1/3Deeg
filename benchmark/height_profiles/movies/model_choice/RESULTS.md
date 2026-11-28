# Two visual models help on different pairs, but a previous pair rarely identifies a clear winner

On the second panel the local movie-width model gave lower pair-mean surface loss in 30 of 61 categories. Choosing the better of local width and fusion using the true target surfaces lowered aggregate loss by 3.04% against always using fusion and 5.85% against always using local width. This is the attainable headroom for perfect pair-level selection between these fixed predictions on this panel.

Choosing the model that won on the original pair picked the second-panel winner in 35/61 categories. That rule yielded 0.56% higher loss versus fusion (relative reduction −0.56%, paired 99% interval −3.17% to +1.61%) and 2.36% lower loss versus local width (−2.14% to +7.61%). It missed both promotion comparisons. The target-informed estimate does not show that a decoder can identify the better model, or predict the loss of averaging their meshes. Category history alone gives little basis for more neural training on this route. Both methods have access to visual stimulus information. Only the primary surface sample has archived fused scores.

[Protocol](PROTOCOL.md) · [Results](results.json)
