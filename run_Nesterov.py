"""Optional Nesterov Figure 7 curves (HW2 only requires GD and Polyak)."""
import argparse
from Nesterov import Network
from measurements import momentum_figure

learning_rate = 0.01
momenta = [0., 0.2, 0.5, 0.9]
steps = 8000
record_every = 100
seed = 0

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=steps)
    args = parser.parse_args()
    momentum_figure(Network, "Nesterov", momenta, learning_rate,
                    args.steps, record_every, seed)
