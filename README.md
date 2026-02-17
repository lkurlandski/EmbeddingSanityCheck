# EmbeddingSanityCheck
PyTorch's nn.Embedding class seems slower than expected. This is a very quick sanity check.

## Usage

```
bash main.sh
```

## Experiment

We measure the time for Embedding forward and Embedding backward across different Python, PyTorch, and CUDA versions. We compare the time to train a toy model on a uniform byte distribution and a natural byte distribution, i.e., one similar to the byte distribution in real malware samples (see distribution.json).

We found no substantial differences between Python/PyTorch version. There are some differences between PyTorch versions, but these are most likely due to kernels getting renamed. The grouped averages are displayed below.

![Image](./results.png "Image")

The full data table is available in allres.csv.
