import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from models.types import ModelType
from utils.coord_loss import coord_losses


class CenterPredictionLoss(nn.Module):
    def __init__(self,
                 model_type: ModelType,
                 lambda_conf: float = 1.0,
                 lambda_class: float = 1.0,
                 class_match_weight: float = 0.1,
                 conf_match_weight: float = 0.0,
                 coord_error: str = "",
                 image_size: tuple[int, int] = (256, 256),
                 ):
        """``coord_error`` is an error function from ``utils.coord_loss``. Without it, positions
        are scored by Smooth-L1 on the 0-1 scale, which counts for very little next to the rest."""
        super().__init__()
        self.coord_error = coord_error
        self.image_size = image_size
        self.lambda_conf = lambda_conf
        self.lambda_class = lambda_class
        # Weight of the class term INSIDE the Hungarian matching cost — kept
        # separate from lambda_class (which weights the supervised class loss).
        # Centers are normalized to [0, 1], so the geometric cdist between
        # distinct objects is ~0.1 while the class cost (-prob) spans ~1.0.
        # If the class term were weighted at lambda_class=1.0 it would dominate
        # matching and flip spatially-correct assignments; a small weight lets
        # class only break ties between near-coincident objects.
        self.class_match_weight = class_match_weight
        # The same for the confidence. At 0, two answers at the same shape can take turns: neither ever learns that
        # it is the spare one, and both stay fairly sure. With a small weight, the surer one keeps the shape.
        self.conf_match_weight = conf_match_weight
        self.model_type = model_type

    def forward(self, pred, target_centers, target_classes=None):
        """
        pred: Tensor (batch, max_objects, 3 [+num_classes]) -> (cx, cy, p, [class_logits])
        target_centers: List of tensors [(num_objects, 2), ...] -> (cx, cy) per image
        target_classes: List of long tensors [(num_objects,), ...] (no padding) per image
        """
        batch_size, max_objects, _ = pred.shape
        device = pred.device
        centers, confs = pred[..., :2], pred[..., 2]
        with_class = self.model_type is ModelType.center_localization_and_class_id and target_classes is not None

        # The targets of all images in one list, and which image each belongs to.
        counts = torch.tensor([len(t) for t in target_centers], device=device)
        truth = torch.cat([t.to(device) for t in target_centers]).to(centers.dtype).reshape(-1, 2)
        image = torch.repeat_interleave(torch.arange(batch_size, device=device), counts)

        # Which output answers for which target. The cost is geometric, unless conf_match_weight is set.
        cost = (centers[image] - truth[:, None]).norm(dim=-1)  # (targets, max_objects)
        cost = cost - self.conf_match_weight * confs[image]
        if with_class:
            names = torch.cat([c.to(device) for c in target_classes]).long()
            # Lower cost for predictions that already place mass on the
            # correct class (DETR-style class cost: -prob[target]).
            probs = F.softmax(pred[..., 3:], dim=-1)[image]  # (targets, max_objects, classes)
            cost = cost - self.class_match_weight * probs.gather(
                2, names[:, None, None].expand(-1, max_objects, 1)).squeeze(2)
        costs = cost.detach().cpu().numpy()  # once for the whole batch: every copy makes the GPU wait
        output, target = [], []
        start = 0
        for count in counts.tolist():
            targets, outputs = linear_sum_assignment(costs[start:start + count])
            target.append(targets + start)
            output.append(outputs)
            start += count
        t_idx = torch.as_tensor(np.concatenate(target), dtype=torch.long, device=device)
        o_idx = torch.as_tensor(np.concatenate(output), dtype=torch.long, device=device)
        i_idx = image[t_idx]
        matched = torch.zeros_like(confs, dtype=torch.bool)
        matched[i_idx, o_idx] = True
        # Every image counts the same, however many shapes it has: average within, then across.
        share = 1 / matched.sum(dim=1).clamp_min(1)[i_idx]

        if self.coord_error:
            coord = coord_losses(self.coord_error, centers[i_idx, o_idx], truth[t_idx], self.image_size)
        else:
            # Smooth-L1 (Huber) instead of MSE: when matching is noisy
            # early in training a few wildly wrong pairs get matched
            # together, and MSE squares those errors and dominates the
            # gradient. Smooth-L1 is linear in the tail, so a wrong pair
            # contributes a bounded gradient and the model isn't dragged
            # toward "predict the dataset mean" as aggressively. The
            # behavior on tight matches (within the L1/L2 transition) is
            # the same as MSE.
            coord = F.smooth_l1_loss(centers[i_idx, o_idx], truth[t_idx], reduction="none").mean(dim=1)
        total = (coord * share).sum()
        if with_class:
            wrong = F.cross_entropy(pred[i_idx, o_idx, 3:], names[t_idx], reduction="none")
            total = total + self.lambda_class * (wrong * share).sum()

        # Matched predictions should have high confidence; unmatched slots
        # (extras beyond the GT count) should have low confidence. Both
        # terms have real gradients on the confidences.
        doubt = F.binary_cross_entropy(confs, matched.to(confs.dtype), reduction="none")
        for group in (matched, ~matched):
            total = total + self.lambda_conf * ((doubt * group).sum(dim=1) / group.sum(dim=1).clamp_min(1)).sum()
        return total / batch_size
