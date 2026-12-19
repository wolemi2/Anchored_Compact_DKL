# Data

Nine UCI regression data sets as plain-text matrices (inputs in the columns listed in
`splits/<name>/index_features.txt`, target in `index_target.txt`).

| File | Data set | N | d |
|---|---|---|---|
| bostonHousing.txt | Boston housing | 506 | 13 |
| concrete.txt | Concrete compressive strength | 1,030 | 8 |
| energy.txt | Energy efficiency | 768 | 8 |
| kin8nm.txt | Kin8nm | 8,192 | 8 |
| naval-propulsion-plant.txt | Naval propulsion plant | 11,934 | 16 |
| power-plant.txt | Combined cycle power plant | 9,568 | 4 |
| protein-tertiary-structure.txt | Protein tertiary structure | 45,730 | 9 |
| wine-quality-red.txt | Wine quality (red) | 1,599 | 11 |
| yacht.txt | Yacht hydrodynamics | 308 | 6 |

## Partitions

`splits/<name>/index_train_k.txt` and `index_test_k.txt` are the fixed random 90/10 train/test
partitions of Hernández-Lobato and Adams (2015), as distributed by Gal and Ghahramani (2016) at
https://github.com/yaringal/DropoutUncertaintyExps (20 per data set, 5 for protein).

In the paper, partitions 0-2 (and 3-5) were used for development and partitions 6-8 only for the
reported test results. Protein has only five published partitions, so `index_*_6.txt` to
`index_*_8.txt` for protein are new random 90/10 partitions drawn with NumPy seeds 2027, 2028 and 2029.

## Sources and licences

The data sets come from the UCI Machine Learning Repository (Dua and Graff, https://archive.ics.uci.edu),
where each is distributed under the Creative Commons Attribution 4.0 licence. Please cite the original
donors listed on each UCI page, together with:

- J. M. Hernández-Lobato and R. P. Adams. Probabilistic backpropagation for scalable learning of Bayesian
  neural networks. ICML 2015.
- Y. Gal and Z. Ghahramani. Dropout as a Bayesian approximation. ICML 2016.
