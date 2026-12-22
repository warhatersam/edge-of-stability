"""Run Figure 7 (GD + Polyak), or set figure='7.1' for its top row."""
import argparse
from Polyak import Network
from measurements import momentum_figure, architecture_figure

figure = "7.1"
learning_rate = 0.01
momenta = [0., 0.2, 0.5, 0.9]  # zero gives vanilla GD
steps = 8000
record_every = 100
seed = 0

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--figure", choices=["7", "7.1"], default=figure)
    parser.add_argument("--steps", type=int, default=None,
                        help="Optional shorter run; default uses each figure's horizon")
    args = parser.parse_args()
    if args.figure == "7":
        momentum_figure(Network, "Polyak", momenta, learning_rate,
                        steps if args.steps is None else args.steps, record_every, seed)
    else:
        architecture_figure(Network, record_every, seed, step_limit=args.steps)
