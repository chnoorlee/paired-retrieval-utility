# Post hoc matched-size control

The six refitted policy comparisons in fbda16a are known, including the
decrease from 254 to 245 for both BM25 policies after dropping examples
sharing a designated test fact. The additional filter changes the size
and composition of the training and calibration sets together.

Use the corrected frozen inputs. For 400 repetitions draw 3,350 out of
4,912 training and 358 out of 499 calibration rows, uniformly without
replacement within each stem-filtered split. Sort each subset in original
row order. Use NumPy default_rng([20261216, 2, zero_based_repetition])
for the two draws, training first. Share subsets across retrievers
and label schemes. Refit both controllers for BM25, dense and fusion
with the same scaler, penalty and temperature fitting as before.
Select 250 searches per policy on the same 500 questions, with original
tie order. Release decision masks and report the mean, central 95%
range and number of repetitions at or below each fact-filtered count,
alongside the paired difference for the two schemes per retriever.
These are subsampling summaries conditional on the data. They do not
provide a test for training leakage or new evidence on unseen questions.
