
import hydra
import pytorch_lightning as pl
from clearml import Task
from dotenv import load_dotenv

from equity.conf.conf import TrainConfig
from equity.metrics.metric import score
from equity.trainer.trainmodule import TrainModule

load_dotenv()


@hydra.main(config_path="conf", config_name="train")
def main(cfg: TrainConfig) -> None:
    pl.seed_everything(123)
    _ = Task.init(project_name=cfg.project_name, task_name=cfg.task_name)
    train_module = TrainModule(cfg)
    _, pairwise_ranking_oof, train_with_result, cindex = train_module.run()
    train_with_result.to_csv("train_with_result.csv", index=False)
    y_true = train_with_result[["ID","efs","efs_time","race_group"]].copy()
    y_pred = train_with_result[["ID"]].copy()
    y_pred["prediction"] = pairwise_ranking_oof
    m = score(y_true.copy(), y_pred.copy(), "ID")
    print("\nPairwise ranking NN CV =",m)
    print("\nfold 0 C-index NN CV =",cindex)
    return cindex


if __name__ == "__main__":
    main()
