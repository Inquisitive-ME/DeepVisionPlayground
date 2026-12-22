import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment


def generate_random_data(num_preds=5, num_targets=5, seed=None):
    """Generate random 2D points for predictions and targets."""
    if seed is not None:
        np.random.seed(seed)

    pred_centers = np.random.rand(num_preds, 2) * 10  # Predictions (cx, cy)
    target_centers = np.random.rand(num_targets, 2) * 10  # Targets (cx, cy)

    return pred_centers, target_centers


def compute_cost_matrix(pred_centers, target_centers, add_noise=False):
    """Compute cost matrix based on Euclidean distance, optionally adding noise."""
    cost_matrix = np.linalg.norm(pred_centers[:, None, :] - target_centers[None, :, :], axis=-1)
    if add_noise:
        noise = np.random.rand(*cost_matrix.shape) * 2  # Small noise factor
        cost_matrix += noise

    return cost_matrix


def visualize_matching(pred_centers, target_centers, pred_indices, gt_indices, title="Matching Result"):
    """Plot the matching between predictions and targets."""
    plt.figure(figsize=(6, 6))
    plt.scatter(pred_centers[:, 0], pred_centers[:, 1], color='blue', label="Predictions", s=100, marker="o")
    plt.scatter(target_centers[:, 0], target_centers[:, 1], color='red', label="Targets", s=100, marker="x")

    # Draw lines connecting matched points
    for i, j in zip(pred_indices, gt_indices):
        plt.plot([pred_centers[i, 0], target_centers[j, 0]],
                 [pred_centers[i, 1], target_centers[j, 1]],
                 linestyle="--", color="gray")

        plt.text(pred_centers[i, 0], pred_centers[i, 1], f"P{i}", fontsize=12, color="blue", verticalalignment="bottom")
        plt.text(target_centers[j, 0], target_centers[j, 1], f"T{j}", fontsize=12, color="red", verticalalignment="top")

    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()


# 🔥 Example Matching Trials
for trial in range(3):
    print(f"\n🔥 Trial {trial + 1} 🔥")

    # Generate random predictions and targets
    pred_centers, target_centers = generate_random_data(num_preds=6, num_targets=5, seed=trial)

    print("\nPredictions:")
    print(pred_centers)

    print("\nTargets:")
    print(target_centers)

    # Compute cost matrix
    cost_matrix = compute_cost_matrix(pred_centers, target_centers, add_noise=True)
    print("\nCost Matrix (Lower is better):")
    print(cost_matrix)

    # Solve optimal assignment using Hungarian algorithm
    pred_indices, gt_indices = linear_sum_assignment(cost_matrix)

    print("\nMatched Pairs (Prediction -> Target):")
    for p_idx, t_idx in zip(pred_indices, gt_indices):
        print(f"Prediction {p_idx} -> Target {t_idx}")

    # Visualize the matching
    visualize_matching(pred_centers, target_centers, pred_indices, gt_indices, title=f"Matching Trial {trial + 1}")
