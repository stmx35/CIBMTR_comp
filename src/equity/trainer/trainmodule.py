import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import LearningRateMonitor, StochasticWeightAveraging, TQDMProgressBar
from sklearn.model_selection import StratifiedKFold

from equity.conf.conf import TrainConfig, TrainerConfig
from equity.plmodule.lit_gnn import LitGNN
from equity.preprocess.fe import get_feature_types, preprocess_data
from equity.preprocess.load import load_data


def train_final(cfg: TrainerConfig, X_num_train: np.ndarray, dl_train: torch.utils.data.DataLoader, dl_val: torch.utils.data.DataLoader, transformers: list, fold: int, hparams: dict | None = None, categorical_cols: list | None = None) -> pl.LightningModule:
    """
    Defines model hyperparameters and fit the model.
    """
    if hparams is None:
        hparams = {
            "embedding_dim": 16,
            "projection_dim": 95, #112,
            "hidden_dim": 34, #56,
            "lr": 0.06464861983337984,
            "dropout": 0.05463240181423116,
            "aux_weight": 0.26545778308743806,
            "margin": 0.2588153271003354,
            "weight_decay": 0.0002773544957610778
        }
    model = LitGNN(
        cfg = cfg,
        continuous_dim=X_num_train.shape[1],
        categorical_cardinality=[len(t.classes_) for t in transformers],
        race_index=categorical_cols.index("race_group") if categorical_cols else 0,
        dri_score_index=categorical_cols.index("dri_score") if categorical_cols else 0,
        fold=fold,
        **hparams
    )
    checkpoint_callback = pl.callbacks.ModelCheckpoint(
        monitor="cindex",
        save_top_k=1,
        mode='max',
        filename=f'gnn_best_fold{fold}')
    trainer = pl.Trainer(
        accelerator='cuda',
        max_epochs=cfg.epochs,
        log_every_n_steps=6,
        callbacks=[
            checkpoint_callback,
            LearningRateMonitor(logging_interval='epoch'),
            TQDMProgressBar(),
            StochasticWeightAveraging(swa_lrs=1e-5, swa_epoch_start=min(45, cfg.epochs -1), annealing_epochs=min(15, cfg.epochs -1))
        ],
        # deterministic=True,
    )
    trainer.fit(model, dl_train, dl_val)
    trainer.test(model, dl_val)
    # チェックポイントファイルをロード
    # checkpoint = torch.load(rf"C:\Users\nori\work\equity\output\0303_gnn_2\lightning_logs\version_{fold}\checkpoints\gnn_best_fold{fold}.ckpt")

    # # 重みのみロード
    # model.load_state_dict(checkpoint["state_dict"])
    return model.eval()


class TrainModule:
    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg

    def run(self) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, float]:
        """
        Main function to train the model.
        The steps are as following :
        * load data and fill efs and efs time for test data with 1
        * initialize pred array with 0
        * get categorical and numerical columns
        * split the train data on the stratified criterion : race_group * newborns yes/no
        * preprocess the fold data (create dataloaders)
        * train the model and create final submission output
        """
        test, train_original = load_data(self.cfg.dir)
        test['efs_time'] = 1
        test['efs'] = 1
        test["risk_score_kmf_race"] = 1
        test["risk_score_kmf"] = 1
        oof_nn_pairwise = np.zeros(len(train_original))
        test_pred = np.zeros(test.shape[0])
        fold_array = np.zeros(len(train_original))
        categorical_cols, numerical = get_feature_types(train_original)
        kf = StratifiedKFold(n_splits=5, shuffle=True, )
        for i, (train_index, test_index) in enumerate(
            kf.split(
                train_original, train_original.race_group.astype(str) + (train_original.age_at_hct == 0.044).astype(str)
            )
        ):
            tt = train_original.copy()
            train = tt.iloc[train_index]
            val = tt.iloc[test_index]
            X_cat_val, X_num_train, X_num_val, dl_train, dl_val, transformers = preprocess_data(train, val)
            print(f"***********Fold {i}***********")
            model = train_final(self.cfg.trainer, X_num_train, dl_train, dl_val, transformers, i, categorical_cols=categorical_cols)
            oof_pred, _ = model.cuda().eval()(
                torch.tensor(X_cat_val, dtype=torch.long).cuda(),
                torch.tensor(X_num_val, dtype=torch.float32).cuda()
            )
            oof_nn_pairwise[test_index] = oof_pred.detach().cpu().numpy()
            # Create submission
            train = tt.iloc[train_index]
            X_cat_val, X_num_train, X_num_val, dl_train, dl_val, transformers = preprocess_data(train, test)
            pred, _ = model.cuda().eval()(
                torch.tensor(X_cat_val, dtype=torch.long).cuda(),
                torch.tensor(X_num_val, dtype=torch.float32).cuda()
            )
            test_pred += pred.detach().cpu().numpy()
            fold_array[test_index] = i
            break


        train_original['fold'] = fold_array
        train_original['oof_nn_pairwise'] = oof_nn_pairwise


        return -test_pred, -oof_nn_pairwise, train_original, model.best_cindex
