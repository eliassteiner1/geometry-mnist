# 3d-mnist


## open:

- mvp knot data generation works. scrambling also seems to be about right. mlp and transformer with just point positions have no chance at learning it.

- giving a cnn or a transformer the pairwise(!) gauss terms (nxn matrix) makes the dataset veery learnable, both score aroun 98-99% accuracy. but these are really strong priors and it would be interesting to see which models can actually discover it

- more interesting: giving a transformer just a "row" of distances for each token (point) the distances are euclidean distances to points along the chain. entry 0 is always 0, entry 1 is still very predictable, and then the further the index, the further the point along the chain. this achieves arouuund 50%. a lot of the actual per pair info gets collapsed every time in a transformer; it exists in the attention mtx and then gets "summed up" as the values are linearly combined with the softmax outcomes. 


## data issues

- for models that get the gauss terms, the mixing could be stronger to make it more difficult (but for now it's a good baseline)

- this also showed soome issues with the data: around 1% of samples are actually labelled wrong. strands crossed while simulating. -> definitely add alexander polynomial check at the end of generation. 

- with a stratifiedd split by runs -> test set is a few runs from start to end, the test accuracy is sliightly higher on the initial samples of the run. that means there is some correlation in the initial samples of a run, because they all start out the same. longer burn-in would help for sure. maybe long burn in, then check, then multiply a moderate amount of times and then run from this start.