import torch
import torch.nn as nn

from models.encoders import EncodeType, encoder
from models.multi_heatmap_net import MultiHeatmapDecode
from models.types import ModelType

GRID = 16  # cells per side of the last grid of the simple encoders
GRIDS = {EncodeType.simple: GRID, EncodeType.simple_gn: GRID, EncodeType.heatmap_body: 64}  # and which ones can average


def _group_norm_1d(dim: int) -> nn.GroupNorm:
    """Per-sample GroupNorm for an FC feature vector.

    GroupNorm (unlike BatchNorm1d) has no running statistics, so train and
    eval behave identically — required for honest distribution-shift eval,
    where BatchNorm would normalize shifted val inputs with frozen clean-train
    stats. Use up to 8 groups, falling back to a divisor of ``dim``.
    """
    groups = 8
    while dim % groups != 0:
        groups //= 2
    return nn.GroupNorm(groups, dim)


class AveragePositions(nn.Module):
    """Several answers, each a weighted average of positions (see ``AveragePosition``).

    Every output has its own filter that scores the cells, so different outputs can settle on
    different shapes. A filter only sees what is in a cell, though, and two shapes that look
    alike get the same scores. With ``look_around``, each cell first learns its own place and
    looks at all the others: one self-attention layer, as in DETR's encoder.
    """

    def __init__(self, channels: int, outputs: int, answers: int, look_around: bool, grid: int = GRID) -> None:
        super().__init__()
        self.grid = grid
        self.score = nn.Linear(channels, outputs)
        self.answer = nn.Linear(channels, answers)  # confidence and names, read from the cells it settled on
        self.look_around = nn.MultiheadAttention(channels, 4, batch_first=True) if look_around else None
        if look_around:
            self.place_code = nn.Parameter(0.02 * torch.randn(grid * grid, channels))
            self.norm = nn.LayerNorm(channels)
        steps = (torch.arange(grid) + 0.5) / grid
        self.register_buffer("place", torch.cartesian_prod(steps, steps).flip(1), persistent=False)  # (x, y)

    def forward(self, flat: torch.Tensor) -> torch.Tensor:
        cells = flat.unflatten(1, (-1, self.grid ** 2)).transpose(1, 2)  # (B, cells, channels)
        if self.look_around is not None:
            placed = cells + self.place_code
            cells = self.norm(cells + self.look_around(placed, placed, cells, need_weights=False)[0])
        shares = self.score(cells).softmax(dim=1).transpose(1, 2)  # (B, outputs, cells), each output adds up to 1
        return torch.cat([shares @ self.place, self.answer(shares @ cells)], dim=-1)


class CenterPredictor(nn.Module):
    def __init__(self,
                 num_classes: int,
                 model_type: ModelType,
                 encoder_type: EncodeType = EncodeType.resnet34,
                 max_objects: int = 5,
                 hidden_dims: list[int] | None = None,
                 coord_head: str = "dense",
                 ):
        super().__init__()
        if model_type is ModelType.center_localization_and_class_id:
            self.output_shape = (max_objects, (3 + num_classes))
        elif model_type is ModelType.center_localization:
            self.output_shape = (max_objects, 3)
        else:
            assert False, "unknown model type"
        self.backbone, features_out_size = encoder(encoder_type=encoder_type)

        # Add hidden layers if specified
        if hidden_dims:
            layers = []
            current_size = features_out_size
            for dim in hidden_dims:
                layers.extend([
                    nn.Linear(current_size, dim),
                    _group_norm_1d(dim),
                    nn.ReLU(),
                    nn.Dropout(0.1)
                ])
                current_size = dim
            self.hidden_layers: nn.Sequential | nn.Identity = nn.Sequential(*layers)
            final_size = current_size
        else:
            self.hidden_layers = nn.Identity()
            final_size = features_out_size

        # Predict (cx, cy, p, one-hot-encoding for num classes)
        self.fc_output: nn.Module
        if coord_head == "dense":
            self.fc_output = nn.Linear(final_size, self.output_shape[0] * self.output_shape[1])
        else:
            if hidden_dims or encoder_type not in GRIDS:
                raise ValueError("averaging needs encoder simple, simple_gn or heatmap_body, and no hidden_dims")
            grid = GRIDS[encoder_type]
            self.fc_output = AveragePositions(
                features_out_size // grid ** 2, max_objects, self.output_shape[1] - 2,
                look_around=coord_head == "average_attention", grid=grid,
            )
        self.max_objects = max_objects
        self.image_size = (1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.image_size = (x.shape[-1], x.shape[-2])
        x = self.backbone(x)
        x = self.hidden_layers(x)
        x = self.fc_output(x)
        x = x.reshape(-1, *self.output_shape)  # (batch, max_objects, 3 [+ num_classes])
        # Centers stay raw — same lesson as SimpleCenterNet: sigmoid on a
        # regression output whose targets are roughly symmetric around 0.5
        # gives near-zero average gradient at init and convergence stalls.
        centers = x[..., :2]
        # Confidence is in [0, 1] because the loss applies BCE to it.
        confidence = torch.sigmoid(x[..., 2:3])
        if x.shape[-1] > 3:
            class_logits = x[..., 3:]
            return torch.cat([centers, confidence, class_logits], dim=-1)
        return torch.cat([centers, confidence], dim=-1)

    def decode(self, pred: torch.Tensor, max_objects: int) -> MultiHeatmapDecode:
        """The outputs in the form the several-shape map model gives them, most confident first."""
        order = pred[..., 2].argsort(dim=1, descending=True)[:, :max_objects]
        best = pred.gather(1, order[..., None].expand(-1, -1, pred.shape[-1]))
        return MultiHeatmapDecode(
            centers_px=best[..., :2] * best.new_tensor(self.image_size), scores=best[..., 2],
            class_ids=best[..., 3:].argmax(dim=-1),
        )

    @staticmethod
    def filter_predictions(pred, confidence_threshold=0.3):
        """
        Filters out low-confidence predictions from the model's output.

        Args:
            pred: Tensor of shape (batch_size, max_objects, 3) -> (cx, cy, confidence)
            confidence_threshold: Minimum confidence required to keep a prediction.

        Returns:
            List of tensors, where each tensor is (num_valid_objects, 3) -> (cx, cy, confidence).
        """
        batch_size, max_objects, _ = pred.shape
        filtered_predictions = []

        for b in range(batch_size):
            valid_mask = pred[b, :, 2] > confidence_threshold  # Select based on confidence

            valid_preds = pred[b][valid_mask]
            filtered_predictions.append(valid_preds)

        return filtered_predictions
