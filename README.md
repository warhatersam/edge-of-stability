# Edge of stability

Reproducing some of the experiments in [Cohen et al. (2021)](https://arxiv.org/abs/2103.00065). A fully connected network (3072 → 200 → 200 → 10) trained on the first 5,000 CIFAR-10 images with MSE loss.

## Calculating sharpness

Sharpness is the largest eigenvalue of the Hessian of the training loss,

$$H_{ij}(\theta)=\frac{\partial^2 L(\theta)}{\partial\theta_i\partial\theta_j}.$$

The parameter vector θ includes all weights and biases, so H is an n × n matrix, where n is the number of parameters. Constructing and storing H is expensive. Instead, I implemented a function that calculates the product of H with a vector and used SciPy's `eigsh` to estimate the largest eigenvalue without explicitly constructing the Hessian.

## Gradient descent with Polyak momentum

![Training loss and sharpness over 8,000 updates](results/fig7_Polyak.png)

Gradient descent with learning rate η = 0.01 and Polyak momentum μ = 0, 0.2, 0.5 and 0.9. The dashed lines mark the maximum stable sharpness (MSS),

$$S_{\mathrm{crit}}=\frac{2(1+\mu)}{\eta}.$$

The sharpness in all cases rises and plateaus around the MSS. At step 8,000, the measured values are about 211, 249, 308 and 381, compared with theoretical thresholds of 200, 240, 300 and 380 respectively.

## ELU, ReLU and tanh

![Sharpness at different learning rates](results/fig71_top_row.png)

Vanilla full-batch GD with different learning rates and activation functions. The dashed lines mark the MSS, 2/η. With a smaller learning rate, the sharpness rises to a higher value. The curves oscillate or level off near the corresponding thresholds; the panels use different training horizons.

## Code

~~~sh
pip install -r requirements.txt
python run_Polyak.py --figure 7
python run_Polyak.py --figure 7.1
~~~

The first run downloads [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) unless the local cache exists. [edge_of_stability.ipynb](edge_of_stability.ipynb) contains the experiments and saved plots. The runs use NumPy initialization and fixed training horizons rather than the paper's stopping rule.

PHY359, University of Toronto.
