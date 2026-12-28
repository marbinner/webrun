# Image classification in Webrun

Press **P**, select **Image classification** and choose an image classifier.
Each starts with 512 training images and a small ReLU network. In **Data**
try a different resolution with the same data seed. In **Validation images**,
select an example and move through the run with the arrow keys. The thumbnail
shows original pixels. The class prediction uses the resolution in **Run setup**.

## Source and split

Each file ships as a static asset. A worker fetches it on first use.
Synthetic runs require none of these downloads.

| Dataset | Original pixels | Download | Source |
| --- | --- | ---: | --- |
| MNIST | 28 × 28 grayscale | 4.0 MB | [LeCun, Cortes and Burges](https://www.tensorflow.org/datasets/catalog/mnist) |
| Fashion-MNIST | 28 × 28 grayscale | 4.0 MB | [Zalando Research](https://github.com/zalandoresearch/fashion-mnist) · [MIT license](../public/datasets/fashion-license.txt) |
| CIFAR-10 | 32 × 32 RGB | 15.7 MB | [Krizhevsky, Nair and Hinton](https://www.cs.toronto.edu/~kriz/cifar.html) |

Webrun uses small subsets of the official training splits. Keep the official test
sets separate if you later benchmark a model. Validation accuracy here describes
only the held-out subset in this experiment.

1. Take the first 510 examples per class in source order. For CIFAR-10 use
   the first 10,000-image training batch. Store unsigned bytes in image, row,
   column, channel order. The class is the image index modulo 10.
2. The first 410 images of each class form the training pool. The other 100
   form a disjoint validation pool. Shuffle within each class with the
   data seed for training and the data seed plus 79,219 for validation.
   Interleave classes in label order. The two sample counts are `size`
   and `min(size, 1000)`. The maximum training setting is 4,096.
3. Keep native pixels or average non-overlapping 2 × 2 or 4 × 4 blocks.
   Compute a mean and population standard deviation for each channel across
   the selected training pixels. Use those same statistics for validation
   and for any extra examples used in the timing lab. Synthetic noise is off.
4. Dense layers consume flattened inputs. The 1D CNN convolves along image
   rows, the RNN reads one row at a time from top to bottom and the
   transformer uses one token per row. A custom graph must
   finish with ten logits, for instance `out = dense(h, 10)`.

**Cross-entropy** uses a stable log-softmax. **MSE** averages squared errors
between softmax probabilities and one-hot targets across ten classes.
**Half-squared** sums half the squared logit errors against a centered
one-hot vector (subtract 0.1 from each component). Each objective then
averages over the examples. Accuracy uses the largest logit.

## Rebuild the packs

Run from the repository root with Node.js, curl and tar available. The
[packer](../scripts/datasets.mjs) checks the five source digests and prints
the SHA-256 digest of each generated file. The source archives stay outside
the repository. No download step is needed for a normal build.

```bash
dir=$(mktemp -d)
curl -fLsS https://cave.cs.toronto.edu/kriz/cifar-10-binary.tar.gz \
  -o "$dir/cifar-10-binary.tar.gz"
for file in train-images-idx3-ubyte.gz train-labels-idx1-ubyte.gz
do
  curl -fLsS "https://storage.googleapis.com/cvdf-datasets/mnist/$file" \
    -o "$dir/mnist-$file"
  curl -fLsS "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/$file" \
    -o "$dir/fashion-$file"
done
node scripts/datasets.mjs "$dir"
git diff --exit-code -- public/datasets
```
