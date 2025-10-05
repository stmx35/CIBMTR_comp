import functools

import numpy as np
import pytorch_lightning as pl
import torch
from lifelines.utils import concordance_index
from pytorch_lightning.utilities import grad_norm
from torch import nn
from typing import Any, List, cast

from equity.conf.conf import TrainerConfig
from equity.loss.cox_loss import cox_ph_loss
from equity.loss.turkey_biweight_loss import TukeyBiweightLoss
from equity.model.gnn import GraphSAGE, calc_edge_index


@functools.lru_cache
def combinations(N: int) -> torch.Tensor:
    """
    calculates all possible 2-combinations (pairs) of a tensor of indices from 0 to N-1,
    and caches the result using functools.lru_cache for optimization
    """
    ind = torch.arange(N)
    comb = torch.combinations(ind, r=2)
    return comb.cuda()

class LitGNN(pl.LightningModule):
    """
    Main Model creation and losses definition to fully train the model.
    """
    def __init__(
            self,
            cfg: TrainerConfig,
            continuous_dim: int,
            categorical_cardinality: list[int],
            embedding_dim: int,
            projection_dim: int,
            hidden_dim: int,
            fold: int,
            lr: float = 1e-3,
            dropout: float = 0.2,
            weight_decay: float = 1e-3,
            aux_weight: float = 0.1,
            margin: float = 0.5,
            race_index: int = 0,
            dri_score_index: int = 0
    )   -> None:
        """
        continuous_dim: The number of continuous input features.
        categorical_cardinality: A list of integers, where each element corresponds to the number of unique categories for each categorical feature.
        embedding_dim: The dimension of the embeddings for the categorical features.
        projection_dim: The dimension of the projected space after embedding concatenation.
        hidden_dim: The size of the hidden layers in the feedforward network (MLP).
        lr: The learning rate for the optimizer.
        dropout: Dropout probability to avoid overfitting.
        weight_decay: The L2 regularization term for the optimizer.
        aux_weight: Weight used for auxiliary tasks.
        margin: Margin used in some loss functions.
        race_index: An index that refer to race_group in the input data.
        """
        super().__init__()
        self.save_hyperparameters()
        self.cfg = cfg
        self.best_cindex = 0.0
        # Type-safe access to hyperparameters
        hparams = cast(Any, self.hparams)

        # Creates an instance of the NN model defined above
        self.model = GraphSAGE(
            continuous_dim=hparams.continuous_dim,
            categorical_cardinality=hparams.categorical_cardinality,
            embedding_dim=hparams.embedding_dim,
            projection_dim=hparams.projection_dim,
            hidden_dim=hparams.hidden_dim,
            dropout=hparams.dropout
        )
        self.targets: list[list[torch.Tensor]] = []

        # Defines a small feedforward neural network that performs an auxiliary task with 1-dimensional output
        self.aux_cls = nn.Sequential(
            nn.Linear(hparams.hidden_dim, hparams.hidden_dim // 3),
            nn.GELU(),
            nn.Linear(hparams.hidden_dim // 3, 1)
        )

        self.kmf_cls = nn.Sequential(
            nn.Linear(hparams.hidden_dim, hparams.hidden_dim // 3),
            nn.GELU(),
            nn.Linear(hparams.hidden_dim // 3, 1)
        )

        self.weights = torch.ones(6)


    def on_before_optimizer_step(self, optimizer: torch.optim.Optimizer) -> None:
        """
        Compute the 2-norm for each layer
        If using mixed precision, the gradients are already unscaled here
        """
        norms = grad_norm(self.model, norm_type=2)
        self.log_dict(norms)

    def forward(self, x_cat: torch.Tensor, x_cont: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass that outputs the 1-dimensional prediction and the embeddings (raw output)
        """
        hparams = cast(Any, self.hparams)
        edge_index = calc_edge_index(x_cat, hparams.race_index)
        dri_edge_index = calc_edge_index(x_cat, hparams.dri_score_index)
        x, emb = self.model(x_cat, x_cont, edge_index, dri_edge_index)
        return x.squeeze(1), emb

    def calc_aux_loss(self, efs: torch.Tensor, y: torch.Tensor, aux_pred: torch.Tensor) -> torch.Tensor:
        # turkey_loss = TukeyBiweightLoss()
        # aux_loss = turkey_loss(aux_pred, y).mean()
        aux_loss = nn.functional.mse_loss(aux_pred, y, reduction='none')
        aux_mask = efs == 1
        aux_loss = (aux_loss * aux_mask).sum() / aux_mask.sum()
        return aux_loss
    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """
        defines how the model processes each batch of data during training.
        A batch is a combination of : categorical data, continuous data, efs_time (y) and efs event.
        y_hat is the efs_time prediction on all data and aux_pred is auxiliary prediction on embeddings.
        Calculates loss and race_group loss on full data.
        Auxiliary loss is calculated with an event mask, ignoring efs=0 predictions and taking the average.
        Returns loss and aux_loss multiplied by weight defined above.
        """
        x_cat, x_cont, y, efs, kmf_by_race_true = batch
        y_hat, emb = self(x_cat, x_cont)

        loss, race_loss = self.get_full_loss(efs, x_cat, y, y_hat)
        # loss = 0
        if self.cfg.is_use_aux_loss:
            aux_pred = self.aux_cls(emb).squeeze(1)
            aux_loss = self.calc_aux_loss(efs, y, aux_pred)
            self.log("aux_loss", aux_loss, on_epoch=True, prog_bar=True, logger=True, on_step=False)
            hparams = cast(Any, self.hparams)
            loss += aux_loss * hparams.aux_weight

        if self.cfg.is_use_kmf_by_race_loss:
            kmf_race_pred = self.kmf_cls(emb).squeeze(1)
            kmf_by_race_loss = self.calc_aux_loss(efs, kmf_by_race_true, kmf_race_pred)
            # turkey_loss = TukeyBiweightLoss()
            # kmf_by_race_loss = turkey_loss(kmf_race_pred, kmf_by_race_true).mean()
            self.log("kmf_by_race_loss", kmf_by_race_loss, on_epoch=True, prog_bar=True, logger=True, on_step=False)
            turkey_loss = TukeyBiweightLoss()
            aux_loss = turkey_loss(aux_pred, y).mean()
            loss += kmf_by_race_loss * 0.1
        self.log("train_loss", loss, on_epoch=True, prog_bar=True, logger=True)
        self.log("race_loss", race_loss, on_epoch=True, prog_bar=True, logger=True, on_step=False)
        return loss

    def get_full_loss(self, efs: torch.Tensor, x_cat: torch.Tensor, y: torch.Tensor, y_hat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Output loss and race_group loss.
        """
        loss = self.calc_loss(y, y_hat, efs)
        race_loss = self.get_race_losses(efs, x_cat, y, y_hat)
        cox_loss = cox_ph_loss(y_hat, y, efs)
        loss += 0.1 * race_loss
        loss += 0.1 * cox_loss
        return loss, race_loss

    def get_race_losses(self, efs: torch.Tensor, x_cat: torch.Tensor, y: torch.Tensor, y_hat: torch.Tensor) -> torch.Tensor:
        """
        Calculate loss for each race_group based on deviation/variance.
        """
        hparams = cast(Any, self.hparams)
        races = torch.unique(x_cat[:, hparams.race_index])
        # print(f"*******len(races) {len(races)}")
        race_losses = []
        for race in races:
            ind = x_cat[:, hparams.race_index] == race
            race_losses.append(self.calc_loss(y[ind], y_hat[ind], efs[ind]))
        race_loss = sum(race_losses) / len(race_losses)
        races_loss_std = sum((r - race_loss)**2 for r in race_losses) / len(race_losses)
        return torch.sqrt(races_loss_std)

    def update_weights(self, race_losses: torch.Tensor) -> None:
        """
        Update weights based on race group losses.  
        """
        race_losses = torch.tensor(race_losses)
        weights = race_losses / (torch.sum(race_losses) + 1e-10)
        self.weights = weights.detach() / weights.min()


    def calc_loss(self, y: torch.Tensor, y_hat: torch.Tensor, efs: torch.Tensor) -> torch.Tensor:
        """
        Most important part of the model : loss function used for training.
        We face survival data with event indicators along with time-to-event.

        This function computes the main loss by the following the steps :
        * create all data pairs with "combinations" function (= all "two subjects" combinations)
        * make sure that we have at least 1 event in each pair
        * convert y to +1 or -1 depending on the correct ranking
        * loss is computed using a margin-based hinge loss
        * mask is applied to ensure only valid pairs are being used (censored data can't be ranked with event in some cases)
        * average loss on all pairs is returned
        """
        N = y.shape[0]
        comb = combinations(N)
        comb = comb[(efs[comb[:, 0]] == 1) | (efs[comb[:, 1]] == 1)]
        pred_left = y_hat[comb[:, 0]]
        pred_right = y_hat[comb[:, 1]]
        y_left = y[comb[:, 0]]
        y_right = y[comb[:, 1]]
        y = 2 * (y_left > y_right).int() - 1
        # margin = calc_dynamic_margin(pred_left=pred_left, pred_right=pred_right, margin=self.hparams.margin)
        hparams = cast(Any, self.hparams)
        loss = nn.functional.relu(-y * (pred_left - pred_right) + hparams.margin)
        mask = self.get_mask(comb, efs, y_left, y_right)
        loss = (loss.double() * (mask.double())).sum() / mask.sum()
        return loss

    def get_mask(self, comb: torch.Tensor, efs: torch.Tensor, y_left: torch.Tensor, y_right: torch.Tensor) -> torch.Tensor:
        """
        Defines all invalid comparisons :
        * Case 1: "Left outlived Right" but Right is censored
        * Case 2: "Right outlived Left" but Left is censored
        Masks for case 1 and case 2 are combined using |= operator and inverted using ~ to create a "valid pair mask"
        """
        left_outlived = y_left >= y_right
        left_1_right_0 = (efs[comb[:, 0]] == 1) & (efs[comb[:, 1]] == 0)
        mask2 = (left_outlived & left_1_right_0)
        right_outlived = y_right >= y_left
        right_1_left_0 = (efs[comb[:, 1]] == 1) & (efs[comb[:, 0]] == 0)
        mask2 |= (right_outlived & right_1_left_0)
        mask2 = ~mask2
        mask = mask2
        return mask

    def validation_step(self, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        """
        This method defines how the model processes each batch during validation
        """
        x_cat, x_cont, y, efs, kmf_by_race_true = batch
        y_hat, emb = self(x_cat, x_cont)
        kmf_pred = self.kmf_cls(emb).squeeze(1)

        loss, race_loss = self.get_full_loss(efs, x_cat, y, y_hat)
        y_hat = (y_hat - y_hat.mean()) / y_hat.std()
        kmf_pred = (kmf_pred - kmf_pred.mean()) / kmf_pred.std()
        hparams = cast(Any, self.hparams)
        self.targets.append([y, y_hat.detach(), efs, x_cat[:, hparams.race_index], kmf_pred])
        self.log("val_loss", loss, on_epoch=True, prog_bar=True, logger=True)

    def on_validation_epoch_end(self) -> None:
        """
        At the end of the validation epoch, it computes and logs the concordance index
        """
        cindex, metric, metric_kmf = self._calc_cindex()
        self.log("cindex", metric, on_epoch=True, prog_bar=True, logger=True)
        self.log("cindex_simple", cindex, on_epoch=True, prog_bar=True, logger=True)
        self.log("cindex_kmf", metric_kmf, on_epoch=True, prog_bar=True, logger=True)
        if metric >= self.best_cindex:
            self.best_cindex = metric
            self.best_cindex_epoch = self.current_epoch
        self.targets.clear()

    def _calc_cindex(self) -> tuple[float, float, float]:
        """
        Calculate c-index accounting for each race_group or global.
        """
        y = torch.cat([t[0] for t in self.targets]).cpu().numpy()
        y_hat = torch.cat([t[1] for t in self.targets]).cpu().numpy()
        efs = torch.cat([t[2] for t in self.targets]).cpu().numpy()
        races = torch.cat([t[3] for t in self.targets]).cpu().numpy()
        kmf = torch.cat([t[4] for t in self.targets]).cpu().numpy()
        metric = self._metric(efs, races, y, y_hat)
        kmf_metric = self._metric(efs, races, y, y_hat + kmf)
        cindex = concordance_index(y, y_hat, efs)
        return cindex, metric, kmf_metric

    def _metric(self, efs: np.ndarray, races: np.ndarray, y: np.ndarray, y_hat: np.ndarray) -> float:
        """
        Calculate c-index accounting for each race_group
        """
        metric_list = []
        for race in np.unique(races):
            y_ = y[races == race]
            y_hat_ = y_hat[races == race]
            efs_ = efs[races == race]
            metric_list.append(concordance_index(y_, y_hat_, efs_))
        metric = float(np.mean(metric_list) - np.sqrt(np.var(metric_list)))
        return metric

    def test_step(self, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        """
        Same as training step but to log test data
        """
        x_cat, x_cont, y, efs, kmf_by_race_true = batch
        y_hat, emb = self(x_cat, x_cont)
        kmf_pred = self.kmf_cls(emb).squeeze(1)
        # y_hat, emb = self(x_cat, x_cont)
        loss, race_loss = self.get_full_loss(efs, x_cat, y, y_hat)
        hparams = cast(Any, self.hparams)
        self.targets.append([y, y_hat.detach(), efs, x_cat[:, hparams.race_index], kmf_pred])
        self.log("test_loss", loss)

    def on_test_epoch_end(self) -> None:
        """
        At the end of the test epoch, calculates and logs the concordance index for the test set
        """
        cindex, metric, metric_kmf = self._calc_cindex()
        self.log("test_cindex", metric, on_epoch=True, prog_bar=True, logger=True)
        self.log("test_cindex_simple", cindex, on_epoch=True, prog_bar=True, logger=True)
        self.log("test_cindex_kmf", metric_kmf, on_epoch=True, prog_bar=True, logger=True)
        self.targets.clear()


    def configure_optimizers(self):  # type: ignore
        """
        configures the optimizer and learning rate scheduler:
        * Optimizer: Adam optimizer with weight decay (L2 regularization).
        * Scheduler: Cosine Annealing scheduler, which adjusts the learning rate according to a cosine curve.
        """
        hparams = cast(Any, self.hparams)
        optimizer = torch.optim.Adam(self.parameters(), lr=hparams.lr, weight_decay=hparams.weight_decay)
        scheduler_config = {
            "scheduler": torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=45,
                eta_min=6e-3
            ),
            "interval": "epoch",
            "frequency": 1,
            "strict": False,
        }

        return {"optimizer": optimizer, "lr_scheduler": scheduler_config}
