"""Shared CIFAR loading, sharpness measurement, and experiment plots."""
from pathlib import Path
import hashlib
import tarfile
import urllib.request
import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh


def load_data():
    """First 5k CIFAR-10 examples, with channel statistics from all 50k train images."""
    folder = Path(__file__).resolve().parent / "data"
    folder.mkdir(exist_ok=True)
    cache = folder / "cifar10_first5000.npz"
    if cache.exists():
        with np.load(cache) as d:
            return d["X"], d["Y"]
    archive = folder / "cifar-10-binary.tar.gz"
    if not archive.exists():
        print("Downloading CIFAR-10 binary archive (about 162 MB)...", flush=True)
        temporary = archive.with_suffix(".download")
        urllib.request.urlretrieve(
            "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz", temporary)
        temporary.replace(archive)
    digest = hashlib.md5()
    with archive.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != "c32a1d4ab5d03f1284b67883e8d87530":
        raise ValueError("CIFAR archive checksum mismatch; remove it and download again")
    sums, squares = np.zeros(3), np.zeros(3)
    first = None
    # Read only known members, without extracting files or unpickling objects.
    with tarfile.open(archive, "r:gz") as tar:
        for i in range(1, 6):
            member = f"cifar-10-batches-bin/data_batch_{i}.bin"
            with tar.extractfile(member) as stream:
                rows = np.frombuffer(stream.read(), dtype=np.uint8).reshape(10000, 3073)
            pixels = rows[:, 1:].reshape(10000, 3, 1024).astype(np.float64) / 255
            sums += pixels.sum(axis=(0, 2))
            squares += (pixels ** 2).sum(axis=(0, 2))
            if i == 1:
                first = rows[:5000].copy()
    mean = sums / (50000 * 1024)
    std = np.sqrt(squares / (50000 * 1024) - mean ** 2)
    pixels = first[:, 1:].reshape(5000, 3, 1024).astype(np.float64) / 255
    X = ((pixels - mean[None, :, None]) / std[None, :, None]).reshape(5000, 3072).T
    Y = np.eye(10)[first[:, 0]].T
    np.savez(cache, X=X, Y=Y, channel_mean=mean, channel_std=std)
    return X, Y


def calculate_sharpness(net, data, tolerance=1e-3):
    """Largest ALGEBRAIC Hessian eigenvalue, not largest absolute eigenvalue."""
    count = sum(p.size for p in net.parameters())
    operator = LinearOperator((count, count), dtype=np.float64,
                              matvec=lambda v: net.hessian_vector_product(data, v))
    v0 = np.random.default_rng(17).normal(size=count)
    values, vectors = eigsh(operator, k=1, which="LA", tol=tolerance,
                           maxiter=300, ncv=min(20, count), v0=v0)
    value, vector = float(values[0]), vectors[:, 0]
    residual = np.linalg.norm(operator @ vector - value * vector)
    if residual > 10 * tolerance * max(1, abs(value)):
        raise RuntimeError(f"Sharpness eigenpair failed residual check: {residual}")
    return value


def train(net, data, learning_rate, momentum, steps, record_every, output_path):
    """Full data every update. Loss/sharpness refer to the SAME current weights."""
    recorded_steps, losses, sharpness = [], [], []
    for current_step in range(steps + 1):
        loss = net.calculate_loss(data)
        if not np.isfinite(loss):
            raise FloatingPointError(f"Loss diverged at step {current_step}")
        losses.append(loss)
        if current_step % record_every == 0 or current_step == steps:
            value = calculate_sharpness(net, data)
            recorded_steps.append(current_step)
            sharpness.append(value)
            print(f"step {current_step}, loss {loss:.6g}, sharpness {value:.6g}", flush=True)
            np.savez(output_path, loss_steps=np.arange(len(losses)), loss=losses,
                     sharpness_steps=recorded_steps, sharpness=sharpness,
                     learning_rate=learning_rate, momentum=momentum, activation=net.activation)
        if current_step < steps:
            net.update_parameters(data, learning_rate, momentum)
    return np.arange(len(losses)), np.array(losses), np.array(recorded_steps), np.array(sharpness)


def momentum_figure(Network, algorithm, momenta, learning_rate, steps, record_every, seed):
    import matplotlib.pyplot as plt
    data = load_data()
    output = Path(__file__).resolve().parent / "results"
    output.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for momentum in momenta:
        net = Network([3072, 200, 200, 10], activation="tanh", seed=seed)
        label = "Vanilla GD" if momentum == 0 else f"{algorithm}, momentum={momentum}"
        print(label, flush=True)
        history = train(net, data, learning_rate, momentum, steps, record_every,
                        output / f"fig7_{algorithm}_{momentum}.npz")
        t, loss, ts, sharpness = history
        line, = axes[0].plot(t, loss, label=label)
        axes[1].plot(ts, sharpness, color=line.get_color(), label=label)
        mss = 2 * (1 + momentum) / learning_rate
        if algorithm == "Nesterov":
            mss /= 1 + 2 * momentum
        axes[1].axhline(mss, color=line.get_color(), linestyle="--")
    for ax in axes:
        ax.set_xlabel("Training steps")
        ax.legend()
    axes[0].set_ylabel("Training loss")
    axes[1].set_ylabel("Sharpness")
    fig.tight_layout()
    fig.savefig(output / f"fig7_{algorithm}.png", dpi=150)
    plt.show()


def architecture_figure(Network, record_every, seed, step_limit=None):
    import matplotlib.pyplot as plt
    data = load_data()
    output = Path(__file__).resolve().parent / "results"
    output.mkdir(exist_ok=True)
    # From square-loss legends in Appendix J (Figs 29, 33, 41).
    settings = [("elu", [100, 200, 300, 400, 500], 20000),
                ("relu", [30, 60, 90, 120, 150], 5000),
                ("tanh", [100, 200, 300, 400], 18000)]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (activation, thresholds, steps) in zip(axes, settings):
        if step_limit is not None:
            steps = step_limit
        for threshold in thresholds:
            learning_rate = 2 / threshold
            net = Network([3072, 200, 200, 10], activation=activation, seed=seed)
            print(f"Fig7.1 {activation}, eta=2/{threshold}", flush=True)
            _, _, ts, sharpness = train(
                net, data, learning_rate, 0., steps, record_every,
                output / f"fig71_{activation}_{threshold}.npz")
            line, = ax.plot(ts, sharpness, label=f"eta=2/{threshold}")
            ax.axhline(threshold, color=line.get_color(), linestyle="--", linewidth=.8)
        ax.set_title(f"Fully-connected {activation}")
        ax.set_xlabel("Training steps")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Sharpness")
    fig.tight_layout()
    fig.savefig(output / "fig71_top_row.png", dpi=150)
    plt.show()
