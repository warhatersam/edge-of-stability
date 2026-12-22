# Edge of stability

How sharp does the loss get during training? I tested this with two-hidden-layer networks on the first 5,000 CIFAR-10 training images, using full-batch updates and squared loss. I measured sharpness as the largest Hessian eigenvalue, using Hessian-vector products instead of forming the Hessian.

### Gradient descent with momentum

![Training loss and sharpness over 8,000 updates for four momentum settings](results/fig7_Polyak.png)

*Left: training loss. Right: sharpness, with predicted stability thresholds shown as dashed lines. All four runs use tanh and a learning rate of 0.01.*

Sharpness rose toward the threshold in all four runs. At step 8,000, it was about 211, 249, 308, and 381 for momentum coefficients 0, 0.2, 0.5, and 0.9, against predicted thresholds of 200, 240, 300, and 380. The higher-momentum runs also reached lower training loss in this comparison.

### Changing the activation and learning rate

![Sharpness trajectories for ELU, ReLU, and tanh networks across learning rates](results/fig71_top_row.png)

*Full-batch gradient descent without momentum. Each dashed line is the stability threshold, 2 divided by the learning rate, for the curve of the same color.*

The same pattern appeared across ELU, ReLU, and tanh: smaller learning rates generally let sharpness climb higher before leveling off. The curves did not sit exactly on the dashed lines. At the setting with a threshold of 100, for example, the median of the last ten measurements was 105.2 for ELU and 104.9 for tanh. The three panels use different training horizons.

### Run

```sh
pip install -r requirements.txt
python run_Polyak.py --figure 7
python run_Polyak.py --figure 7.1
```

The first run downloads [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) unless a local cache exists. Full runs are slow; add `--steps 2` for a shorter check. The notebook includes the experiments and saved plots.

Started as PHY359 coursework at U of T, following [Cohen et al. (2021)](https://arxiv.org/abs/2103.00065). These are my runs, with NumPy initialization and fixed training horizons rather than the paper's stopping rule.
