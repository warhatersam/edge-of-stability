# Edge of stability

I tracked training loss and curvature in two-hidden-layer networks trained on 5,000 CIFAR-10 images. I compared full-batch GD with Polyak momentum, then varied the learning rate for tanh, ReLU and ELU networks.

Sharpness is the largest Hessian eigenvalue, estimated with Hessian-vector products without constructing the Hessian. In the saved momentum runs, sharpness rose and leveled off near the predicted stability threshold.

![Training loss and sharpness for different momentum values](results/fig7_Polyak.png)

```sh
pip install -r requirements.txt
python run_Polyak.py --figure 7
python run_Polyak.py --figure 7.1
```

The first run downloads CIFAR-10 unless a local cache exists. Full runs are slow; add `--steps 2` for a short check. The notebook includes the experiments and saved plots.

Based on PHY359 coursework at U of T, following [Cohen et al. (2021)](https://arxiv.org/abs/2103.00065).
