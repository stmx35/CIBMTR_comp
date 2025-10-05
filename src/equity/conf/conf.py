from dataclasses import dataclass
from pathlib import Path


@dataclass
class DirConfig:
    data_dir: Path
    output_dir: Path


@dataclass
class PreprocessConfig:
    type: str


@dataclass
class TrainerConfig:
    epochs: int
    swa_lrs: float
    swa_epoch_start: int
    annealing_epochs: int
    log_every_n_steps: int
    save_top_k: int
    hinge_loss_margin: float
    embedding_dim: int
    projection_dim: int
    hidden_dim: int
    lr: float
    dropout: float
    aux_weight: float
    margin: float
    weight_decay: float
    is_use_aux_loss: bool
    is_use_cos_loss: bool
    is_use_naf_loss: bool
    is_use_kmf_loss: bool
    is_use_kmf_by_race_loss: bool
    is_use_naf_by_race_loss: bool
    is_use_yunbase_loss: bool


@dataclass
class TrainConfig:
    dir: DirConfig
    trainer: TrainerConfig
    exp_name: str
    project_name: str
    task_name: str
