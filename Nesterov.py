"""Adapted from SDG_with_momentum.py for the paper's full-batch experiments."""
import numpy as np


class Network:
    def __init__(self, sizes, activation="tanh", seed=0):
        self.sizes = sizes
        self.activation = activation
        self.weights = []
        self.biases = []
        self.v_weights = []
        self.v_biases = []
        rng = np.random.default_rng(seed)
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            # Paper Appendix I.1: PyTorch's uniform initialization, including biases.
            limit = 1 / np.sqrt(n_in)
            W = rng.uniform(-limit, limit, (n_out, n_in))
            b = rng.uniform(-limit, limit, (n_out, 1))
            self.weights.append(W)
            self.biases.append(b)
            self.v_weights.append(np.zeros_like(W))
            self.v_biases.append(np.zeros_like(b))

    def activation_values(self, z):
        """Activation, first derivative, and second derivative."""
        if self.activation == "tanh":
            a = np.tanh(z)
            first = 1 - a ** 2
            return a, first, -2 * a * first
        if self.activation == "relu":
            return np.maximum(z, 0), (z > 0).astype(float), np.zeros_like(z)
        if self.activation == "elu":
            negative_exp = np.exp(np.minimum(z, 0))
            return (np.where(z > 0, z, negative_exp - 1),
                    np.where(z > 0, 1., negative_exp),
                    np.where(z > 0, 0., negative_exp))
        raise ValueError("activation must be tanh, relu, or elu")

    def feedforward(self, x):
        self.activation_for_each_layer = [x]
        self.z_for_each_layer = []
        for i in range(len(self.weights)):
            z = self.weights[i] @ self.activation_for_each_layer[-1] + self.biases[i]
            a = z if i == len(self.weights) - 1 else self.activation_values(z)[0]
            self.z_for_each_layer.append(z)
            self.activation_for_each_layer.append(a)
        return self.activation_for_each_layer[-1]

    def calculate_avg_loss_and_gradient(self, data):
        # data=(X,Y): examples are columns. Same backprop as your original,
        # using matrix operations instead of a Python loop over 5,000 images.
        X, Y = data
        difference = self.feedforward(X) - Y
        count = X.shape[1]
        # Paper's loss is 1/(2P) sum_examples sum_classes (z-y)^2.
        loss = .5 * np.sum(difference ** 2) / count
        delta = difference / count
        avg_w_grad = [None] * len(self.weights)
        avg_b_grad = [None] * len(self.biases)
        for i in range(len(self.weights) - 1, -1, -1):
            avg_w_grad[i] = delta @ self.activation_for_each_layer[i].T
            avg_b_grad[i] = delta.sum(axis=1, keepdims=True)
            if i > 0:
                derivative = self.activation_values(self.z_for_each_layer[i - 1])[1]
                delta = (self.weights[i].T @ delta) * derivative
        return loss, avg_w_grad, avg_b_grad

    def calculate_loss(self, data):
        X, Y = data
        return .5 * np.sum((self.feedforward(X) - Y) ** 2) / X.shape[1]

    def parameters(self):
        return self.weights + self.biases

    def hessian_vector_product(self, data, vector):
        """Exact directional derivative of backprop; includes ALL W and b.

        No finite differences, Gauss-Newton approximation, or dense Hessian.
        ReLU uses derivative zero at its kink, as common autodiff systems do.
        """
        X, Y = data
        length = len(self.weights)
        directions = []
        start = 0
        for parameter in self.parameters():
            directions.append(vector[start:start + parameter.size].reshape(parameter.shape))
            start += parameter.size
        dw, db = directions[:length], directions[length:]
        self.feedforward(X)
        a = self.activation_for_each_layer
        z = self.z_for_each_layer
        da = [np.zeros_like(X)]
        dz = []
        for i in range(length):
            directional_z = dw[i] @ a[i] + self.weights[i] @ da[i] + db[i]
            dz.append(directional_z)
            da.append(directional_z if i == length - 1 else
                      self.activation_values(z[i])[1] * directional_z)
        delta = (a[-1] - Y) / X.shape[1]
        ddelta = da[-1] / X.shape[1]
        hw, hb = [None] * length, [None] * length
        for i in range(length - 1, -1, -1):
            hw[i] = ddelta @ a[i].T + delta @ da[i].T
            hb[i] = ddelta.sum(axis=1, keepdims=True)
            if i > 0:
                _, first, second = self.activation_values(z[i - 1])
                back = self.weights[i].T @ delta
                dback = dw[i].T @ delta + self.weights[i].T @ ddelta
                ddelta = dback * first + back * second * dz[i - 1]
                delta = back * first
        return np.concatenate([p.ravel() for p in hw + hb])

    def update_parameters(self, batch, learning_rate, momentum):
        # Nesterov: evaluate gradients at theta + momentum * velocity.
        original_weights = [w.copy() for w in self.weights]
        original_biases = [b.copy() for b in self.biases]
        try:
            for i in range(len(self.weights)):
                self.weights[i] += momentum * self.v_weights[i]
                self.biases[i] += momentum * self.v_biases[i]
            avg_loss, avg_w_grad, avg_b_grad = self.calculate_avg_loss_and_gradient(batch)
        finally:
            for i in range(len(self.weights)):
                self.weights[i][...] = original_weights[i]
                self.biases[i][...] = original_biases[i]
        for i in range(len(self.weights)):
            self.v_weights[i] = momentum * self.v_weights[i] - learning_rate * avg_w_grad[i]
            self.weights[i] += self.v_weights[i]
            self.v_biases[i] = momentum * self.v_biases[i] - learning_rate * avg_b_grad[i]
            self.biases[i] += self.v_biases[i]
        return avg_loss
