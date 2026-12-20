"""Gradient descent lab: feature scaling, learning rate and L2 regularisation.

All data is SYNTHETIC (made up by this script) with a fixed random seed.
Target formula:  y = 6 + 4 * distance_km + 0.002 * value_rupees + noise
where distance is 1 to 10, value is 200 to 2000 and noise has std dev 2.5.

Run:  python3 demo.py      (needs numpy and matplotlib)
"""
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")  # draw to a file, no window needed
import matplotlib.pyplot as plt

SEED = 7
LR = 0.1            # the same learning rate is tried on both versions of the data
MAX_ITERS = 100_000
# "Converged" means the loss is within TOL of the best loss any straight line can
# reach (found exactly with least squares). This is equally strict for scaled and
# unscaled data. A "loss barely changed" test would wrongly pass a very slow run.
TOL = 1e-4


def make_data(rng, n, n_noise=0):
    """Return features and target. Noise columns have no link to the target."""
    distance = rng.uniform(1, 10, n)
    value = rng.uniform(200, 2000, n)
    y = 6 + 4 * distance + 0.002 * value + rng.normal(0, 2.5, n)
    noise = rng.normal(0, 1, (n, n_noise))
    return np.column_stack([distance, value, noise]), y


def add_bias(X):
    return np.column_stack([np.ones(len(X)), X])  # column of 1s for the intercept


def mse(X, y, w):
    return np.mean((X @ w - y) ** 2)


def gradient_descent(X, y, lr, max_iters=MAX_ITERS):
    """Plain full-batch gradient descent starting from all zeros."""
    best = mse(X, y, np.linalg.lstsq(X, y, rcond=None)[0])
    w = np.zeros(X.shape[1])
    losses = [mse(X, y, w)]
    status = "hit cap"
    for _ in range(max_iters):
        gradient = 2 / len(y) * X.T @ (X @ w - y)
        w = w - lr * gradient
        loss = mse(X, y, w)
        # Guard: stop before the numbers overflow into inf or NaN.
        if not np.isfinite(loss) or loss > 1e12:
            losses.append(loss)
            status = "DIVERGED"
            break
        losses.append(loss)
        if loss - best < TOL:
            status = "converged"
            break
    return {"losses": np.array(losses), "status": status,
            "iters": len(losses) - 1, "best": best}


def ridge_closed_form(X, y, lam):
    """Minimise mean((Xw + b - y)^2) + lam * sum(w^2). The intercept b is not penalised.

    X must already be standardised (each column has mean 0).
    """
    n, d = X.shape
    b = y.mean()
    w = np.linalg.solve(X.T @ X / n + lam * np.eye(d), X.T @ (y - b) / n)
    return w, b


def scaling_experiment(rng):
    X, y = make_data(rng, 200)
    X_std = (X - X.mean(axis=0)) / X.std(axis=0)  # mean 0, std dev 1
    raw, std = add_bias(X), add_bias(X_std)
    # On unscaled data LR is far too big, so also give it a safe step size:
    # 1 / (largest curvature of the loss).
    safe_lr = 1 / np.linalg.eigvalsh(2 / len(y) * raw.T @ raw).max()
    runs = [
        ("standardised", LR, gradient_descent(std, y, LR)),
        ("unscaled, same lr", LR, gradient_descent(raw, y, LR)),
        ("unscaled, safe lr", safe_lr, gradient_descent(raw, y, safe_lr)),
    ]
    print("\n1) FEATURE SCALING (200 synthetic rows)")
    print(f"   Converged = loss within {TOL} of the least-squares minimum. "
          f"Cap: {MAX_ITERS:,} iterations.")
    print(f"   {'run':<20}{'lr':>10}{'status':>12}{'iterations':>12}"
          f"{'final loss':>13}{'best loss':>11}")
    for name, lr, r in runs:
        print(f"   {name:<20}{lr:>10.2e}{r['status']:>12}{r['iters']:>12,}"
              f"{r['losses'][-1]:>13.4g}{r['best']:>11.4f}")
    return std, y, {name: r for name, _, r in runs}


def divergence_experiment(std, y):
    lr = 1.1  # on standardised data, anything above about 1.0 overshoots
    r = gradient_descent(std, y, lr, max_iters=200)
    print(f"\n2) LEARNING RATE TOO HIGH (standardised data, lr={lr})")
    for i, loss in enumerate(r["losses"][:6]):
        print(f"   iteration {i}: loss = {loss:,.1f}")
    print(f"   Status: {r['status']} after {r['iters']} iterations "
          f"(guard stops once loss passes 1e12).")
    return r


def regularisation_experiment(rng):
    n_noise = 40
    X, y = make_data(rng, 60, n_noise)           # few rows, many useless columns
    X_test, y_test = make_data(rng, 2000, n_noise)  # fresh rows never trained on
    mean, sd = X.mean(axis=0), X.std(axis=0)
    X, X_test = (X - mean) / sd, (X_test - mean) / sd  # use TRAINING statistics
    print(f"\n3) L2 REGULARISATION (ridge, closed form; 60 rows, 2 real + {n_noise} noise features)")
    print(f"   {'lambda':>8}{'weight norm':>14}{'max |noise w|':>16}"
          f"{'train RMSE':>13}{'test RMSE':>12}")
    test_scores = {}
    for lam in [0, 0.01, 0.03, 0.1, 0.3, 1, 10]:
        w, b = ridge_closed_form(X, y, lam)
        train = np.sqrt(np.mean((X @ w + b - y) ** 2))
        test = np.sqrt(np.mean((X_test @ w + b - y_test) ** 2))
        print(f"   {lam:>8g}{np.linalg.norm(w):>14.2f}{np.abs(w[2:]).max():>16.2f}"
              f"{train:>13.2f}{test:>12.2f}")
        test_scores[lam] = test
    print(f"   Lowest test RMSE in this list: lambda = {min(test_scores, key=test_scores.get):g}")


def draw_chart(runs, diverged, path):
    bg, gold, text = "#111111", "#d4af37", "#f2f2f2"
    blue, red = "#5aa9e6", "#ff6b5e"
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 7.2), dpi=100)
    fig.patch.set_facecolor(bg)

    def plot(ax, run, color, label, style="-"):
        steps = np.arange(1, len(run["losses"]) + 1)  # start at 1 for the log axis
        ax.plot(steps, run["losses"], color=color, linewidth=3, linestyle=style, label=label)

    good, slow = runs["standardised"], runs["unscaled, safe lr"]
    plot(axes[0], good, gold, f"standardised: done in {good['iters']} steps")
    plot(axes[0], slow, blue, f"unscaled, safe lr: {slow['status']} at {slow['iters']:,}")
    axes[0].set_xscale("log")
    axes[0].set_title("Feature scaling", color=text, fontsize=18)

    wild = runs["unscaled, same lr"]
    plot(axes[1], diverged, red, "standardised, lr = 1.1")
    plot(axes[1], wild, blue, f"unscaled, lr = {LR}", "--")
    plot(axes[1], {"losses": good["losses"][:len(diverged["losses"])]}, gold,
         f"standardised, lr = {LR}")
    axes[1].set_title("Learning rate too high", color=text, fontsize=18)

    for ax in axes:
        ax.set_facecolor(bg)
        ax.set_yscale("log")
        ax.set_xlabel("iteration + 1", color=text, fontsize=15)
        ax.set_ylabel("loss (mean squared error, log scale)", color=text, fontsize=15)
        ax.tick_params(colors=text, which="both", labelsize=13)
        ax.grid(color="#333333", linewidth=0.8)
        for spine in ax.spines.values():
            spine.set_color("#555555")
        # Legend sits under each panel so it never covers a curve.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False,
                  labelcolor=text, fontsize=14)
    fig.suptitle("Gradient descent lab (synthetic data)", color=gold, fontsize=24)
    fig.tight_layout(w_pad=3)
    fig.savefig(path, facecolor=bg)
    plt.close(fig)


def main():
    rng = np.random.default_rng(SEED)
    print(f"SYNTHETIC data, seed {SEED}. y = 6 + 4*distance_km + 0.002*value_rupees + noise(sd 2.5)")
    std, y, runs = scaling_experiment(rng)
    diverged = divergence_experiment(std, y)
    regularisation_experiment(rng)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.png")
    draw_chart(runs, diverged, path)
    print(f"\nChart saved to {path}")


if __name__ == "__main__":
    main()
