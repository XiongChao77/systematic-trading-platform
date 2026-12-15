import hashlib
from dataclasses import dataclass, field
from typing import List, Optional

from data_process.features import feature


# ==============================================================================
# 1. Configuration
# ==============================================================================
@dataclass
class DataConfig:
    label_col: str = "label"
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    purge_overlap: bool = True

    def __post_init__(self):
        if not 0 < self.train_ratio < 1:
            raise ValueError("train_ratio must be between 0 and 1")
        if not 0 < self.val_ratio < 1:
            raise ValueError("val_ratio must be between 0 and 1")
        if self.train_ratio + self.val_ratio >= 1:
            raise ValueError("train_ratio + val_ratio must leave a non-empty test split")


@dataclass(frozen=True)
class RollingConfig:
    train_months: int = 12
    validation_months: int = 2
    oos_months: int = 1
    mode: str = "expanding"
    oos_days: Optional[int] = None
    train_days: Optional[int] = None
    validation_days: Optional[int] = None

    def __post_init__(self):
        if self.mode not in ("sliding", "expanding"):
            raise ValueError("Rolling mode must be sliding or expanding")
        if min(self.train_months, self.validation_months, self.oos_months) < 1:
            raise ValueError("Rolling window lengths must be positive calendar months")
        for name in ("oos_days", "train_days", "validation_days"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise ValueError(f"{name} must be a positive integer when set")

    def training_offset(self):
        import pandas as pd
        return pd.DateOffset(days=self.train_days) if self.train_days is not None else pd.DateOffset(months=self.train_months)

    def validation_offset(self):
        import pandas as pd
        return pd.DateOffset(days=self.validation_days) if self.validation_days is not None else pd.DateOffset(months=self.validation_months)

    def update_offset(self, count=1):
        import pandas as pd
        return pd.DateOffset(days=count * self.oos_days) if self.oos_days is not None else pd.DateOffset(months=count * self.oos_months)


@dataclass
class BaseModelConfig:
    seq_len: int = 96
    model_type: str = "base"
    model_version: int = 1


class TrainTask:
    DIRECT_3CLASS = "DIRECT_3CLASS"
    REGRESSION = "REGRESSION"
    MARTINGALE_REGRESSION = "MARTINGALE_REGRESSION"
    MARTINGALE_BINARY = "MARTINGALE_BINARY"
    DUAL_HEAD_3CLASS = "DUAL_HEAD_3CLASS"
    TRIGGER_DIRECTION = "TRIGGER_DIRECTION"
    LONG_SHORT_OVR = "LONG_SHORT_OVR"

    TRIGGER = "TRIGGER"
    DIRECTION = "DIRECTION"
    LONG_OVR = "LONG_OVR"
    SHORT_OVR = "SHORT_OVR"

    REGRESSION_TASKS = {REGRESSION, MARTINGALE_REGRESSION}
    BINARY_TASKS = {TRIGGER, DIRECTION, LONG_OVR, SHORT_OVR, MARTINGALE_BINARY}
    COMBO_TASKS = {TRIGGER_DIRECTION, LONG_SHORT_OVR}


@dataclass
class LSTMConfig(BaseModelConfig):
    seq_len: int = 216  # 160 best for LSTM
    model_type: str = "lstm"
    model_version: int = 1
    hidden_size: int = 32
    num_layers: int = 2
    bidirectional: bool = True
    lstm_dropout: float = 0.2
    head_dropout: float = 0.2
    p_drop: float = 0.3
    readout: str = ["last", "meanmax", "attn", "mix"][1]
    head: str = ["linear", "mlp"][0]
    in_locked_p: float = 0.1  # V4 locked dropout on inputs
    out_locked_p: float = 0  # V4 locked dropout on LSTM outputs (before pooling)
    input_norm: bool = True  # V4 LayerNorm on input features
    input_proj_dim: int | None = None  # V4 optional projection before LSTM: a linear layer mapping raw feature dim (e.g. 48) to a new dim D (dim reduction)
    logit_clip: float | None = None  # V4


@dataclass
class TransformerConfig(BaseModelConfig):
    seq_len: int = 216  # 160 best for LSTM
    model_type: str = "transformer"
    model_version: int = 1
    d_model: int = 64
    nhead: int = 8
    num_layers: int = 2
    dim_feedforward: int = 512
    dropout: float = 0.3
    attn_dropout: float = 0.1
    drop_path: float = 0
    in_locked_p: float = 0
    use_alibi: bool = True
    pos_encoding: str = "none"
    cls_token: bool = False
    readout: str = "meanmax"  # "cls" | "meanmax" | "attn" | "mix"
    head: str = "linear"
    ffn_type: str = "swiglu"
    use_feature_weighting: bool = False


@dataclass
class RidgeRegressionConfig(BaseModelConfig):
    seq_len: int = 32
    model_type: str = "ridge_regression"
    model_version: int = 1
    alpha: float = 10.0
    solver: str = "lsqr"
    max_iter: int = 1000
    tol: float = 1e-3
    use_scaler: bool = True


@dataclass
class TransformerV1RegressionConfig(BaseModelConfig):
    seq_len: int = 32
    model_type: str = "transformer"
    model_version: int = 1
    d_model: int = 64
    nhead: int = 8
    num_layers: int = 2
    dim_feedforward: int = 512
    dropout: float = 0.3
    local_kernel_size: int = 3


@dataclass
class ConvLSTMConfig(BaseModelConfig):
    seq_len: int = 160  # 160 best for LSTM
    model_type: str = "conv_lstm"
    model_version: int = 1
    d_model: int = 64
    hidden_size: int = 32
    conv_kernel: int = 3
    conv_dropout: float = 0.2
    conv_layers: int = 1
    conv_dilations: tuple[int, ...] | None = None
    bidirectional: bool = True
    lstm_dropout: float = 0.2
    input_norm: bool = True
    in_locked_p: float = 0.1
    out_locked_p: float = 0.1
    head_dropout: float = 0.3
    readout: str = "meanmax"  # 'last'|'meanmax'|'attn'|'mix'
    head: str = "linear"  # 'linear'|'mlp'
    logit_clip: Optional[float] = None
    p_drop: Optional[float] = None
    task_proj_dim: int = 32
    use_feature_weighting: bool = False


@dataclass
class TCNConfig(BaseModelConfig):
    seq_len: int = 216  # 160 best for LSTM
    model_type: str = "tcn"
    model_version: int = 1
    num_channels: list = field(default_factory=lambda: [64, 128, 256])
    kernel_size: int = 3
    dropout: float = 0.2
    readout: str = "mix"
    logit_clip: Optional[float] = None


@dataclass
class MambaConfig(BaseModelConfig):
    seq_len: int = 216  # 160 best for LSTM
    model_type: str = "mamba"
    model_version: int = 1
    d_model: int = 128
    n_layers: int = 4
    d_state: int = 16
    expand: int = 2
    dropout: float = 0.1
    readout: str = "mix"  # 'last' | 'meanmax' | 'mix'
    logit_clip: Optional[float] = None


@dataclass
class XGBoostConfig(BaseModelConfig):
    seq_len: int = 96
    model_type: str = "xgboost"
    model_version: int = 1

    xgb_depth: int = 5
    xgb_estimators: int = 2000
    xgb_early_stopping_rounds: int = 30
    class_weight_power: float = 1.0  # 0: disabled, 0.5: partial, 1: balanced class totals.
    learning_rate: float = 0.02

    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_lambda: float = 10
    reg_alpha: float = 0.0
    # Minimum Hessian sum per leaf; constrains small-sample branches.
    min_child_weight: float = 1.0
    # Minimum loss reduction required for a split.
    gamma: float = 0.0
    # Regression only. None keeps the asymmetric Huber loss; the alternatives
    # compare it against plain and robust built-in regression objectives.
    objective: Optional[str] = None

    tree_method: str = "hist"
    eval_metric: str = "logloss"
    use_scaler: bool = True  # tree models need no standardization


@dataclass
class LightGBMConfig(BaseModelConfig):
    seq_len: int = 96
    model_type: str = "lightgbm"
    model_version: int = 1

    num_leaves: int = 31
    max_depth: int = -1
    n_estimators: int = 300
    learning_rate: float = 0.03
    subsample: float = 0.8
    subsample_freq: int = 1
    colsample_bytree: float = 0.8
    reg_lambda: float = 1.0
    reg_alpha: float = 0.0
    min_child_samples: int = 20
    use_scaler: bool = True


@dataclass
class SVCConfig(BaseModelConfig):
    seq_len: int = 96
    model_type: str = "svc"
    model_version: int = 1

    C: float = 1.0
    kernel: str = "rbf"
    gamma: str = "scale"
    use_scaler: bool = True


@dataclass
class LogisticRegressionSklearnConfig(BaseModelConfig):
    seq_len: int = 96
    model_type: str = "logistic_regression_sklearn"
    model_version: int = 1

    C: float = 1.0
    penalty: str = "l2"
    solver: str = "lbfgs"
    max_iter: int = 1000
    use_scaler: bool = True


@dataclass
class CNNConfig(BaseModelConfig):
    seq_len: int = 216  # 160 best for LSTM
    model_type: str = "cnn"
    model_version: int = 1
    p_drop: float = 0.3
    tau: float = 16.0
    use_tpool: bool = False


@dataclass
class TrainConfig:
    model_cfg: BaseModelConfig = field(default_factory=lambda: ConvLSTMConfig(model_version=1))
    data_cfg: DataConfig = field(default_factory=DataConfig)
    feature_conf_list: Optional[List[str]] = field(default_factory=lambda: feature.FEATURE_LIST_CRYPTOCURRENCY)
    epochs: int = 100
    batch_size: int = 256  # 256
    lr: float = 3e-4
    gate_lr: float = 3e-4
    weight_decay: float = 5e-4
    patience: int = 8
    seed: int = 42
    stride: int = 4
    use_cache: bool = False
    lambda_dir: float = 0.1  # Importance of long/short direction
    lambda_main: float = 0.7
    lambda_cost: float = 1  # Flip / missed trend / noisy trades
    flip_penalty: float = 1
    miss_penalty: float = 1
    false_trade_penalty: float = 1
    minority_sampling_ratio: Optional[float] = None
    mag_warmup_epochs: int = 8
    temperature: float = 2.0
    selection_metric: str = "mae"  # "mae", "macro_f1", or "loss"
    label_smoothing: float = 0.02
    train_compatibility: str = ""
    train_task: str = TrainTask.REGRESSION
    max_layers: Optional[int] = None
    breach_positive: bool = False

    def __post_init__(self):
        if self.train_task == TrainTask.MARTINGALE_BINARY:
            if self.max_layers not in (2, 3, 4, 5, 6):
                raise ValueError("MARTINGALE_BINARY max_layers must be 2, 3, 4, 5, or 6")
            if self.selection_metric != "loss":
                raise ValueError("MARTINGALE_BINARY requires loss selection")
            if self.minority_sampling_ratio is not None:
                raise ValueError("MARTINGALE_BINARY does not support class resampling")
            if isinstance(self.model_cfg, XGBoostConfig):
                self.model_cfg.eval_metric = "logloss"
        if self.selection_metric not in {"mae", "macro_f1", "loss"}:
            raise ValueError("selection_metric must be 'mae', 'macro_f1', or 'loss'")
        if self.train_task == TrainTask.MARTINGALE_REGRESSION and self.selection_metric == "macro_f1":
            raise ValueError("MARTINGALE_REGRESSION does not support macro_f1 selection")
        if self.epochs <= 0 or self.batch_size <= 0 or self.patience <= 0:
            raise ValueError("epochs, batch_size and patience must be positive")
        if self.minority_sampling_ratio is not None and not 0 < self.minority_sampling_ratio < 0.5:
            raise ValueError("minority_sampling_ratio must be between 0 and 0.5")
        feature_hash_input = (
            "\0<ALL_FEATURES>"
            if self.feature_conf_list is None
            else "\0".join(self.feature_conf_list)
        )
        feature_hash = hashlib.sha256(feature_hash_input.encode("utf-8")).hexdigest()[:12]
        self.train_compatibility = f"{self.model_cfg.seq_len}_{self.stride}_{feature_hash}"


@dataclass
class LogisticConfig(BaseModelConfig):
    seq_len: int = 96  # 160 best for LSTM
    model_type: str = "logistic_regression"
    model_version: int = 1


COMBO_SUB_TASKS = {
    TrainTask.TRIGGER_DIRECTION: (TrainTask.TRIGGER, TrainTask.DIRECTION),
    TrainTask.LONG_SHORT_OVR: (TrainTask.LONG_OVR, TrainTask.SHORT_OVR),
}

TriggerModelLogistic = TrainConfig(
    model_cfg=XGBoostConfig(seq_len=32),
    feature_conf_list=None,#feature.FEATURE_LIST_CRYPTOCURRENCY,
    train_task=TrainTask.DIRECT_3CLASS,
    stride=4,
)
DirectionModelLogistic = TrainConfig(
    model_cfg=LogisticConfig(seq_len=32),
    feature_conf_list=None,#feature.FEATURE_LIST_CRYPTOCURRENCY,
    train_task=TrainTask.DIRECTION,
    stride=2,
)

TriggerModel = TrainConfig(
    model_cfg=XGBoostConfig(seq_len=32 , xgb_depth = 5, xgb_estimators =1000, model_version=1,
                             learning_rate=0.02,subsample=0.8, colsample_bytree=0.8, reg_lambda=10, 
                              reg_alpha=0,min_child_weight = 2 ),
    feature_conf_list=None,#feature.FEATURE_LIST_CRYPTOCURRENCY,
    train_task=TrainTask.TRIGGER,
    stride=4,
)

DirectionModel = TrainConfig(
    model_cfg=XGBoostConfig(seq_len=32 , xgb_depth = 2, xgb_estimators =500, model_version=1,
                             learning_rate=0.002,subsample=0.8, colsample_bytree=0.7, reg_lambda=10, 
                              reg_alpha=0 ),
    feature_conf_list=None,#feature.FEATURE_LIST_CRYPTOCURRENCY,
    train_task=TrainTask.DIRECTION,
    stride=2,
)

SingleModelLogistic = TrainConfig(
    model_cfg=XGBoostConfig(seq_len=32 , xgb_depth = 6, xgb_estimators =200, model_version=1,
                             learning_rate=0.02,subsample=0.8, colsample_bytree=0.8, reg_lambda=10, 
                              reg_alpha=0,min_child_weight = 2 ),
    feature_conf_list=feature.FEATURE_LIST_CRYPTOCURRENCY,
    train_task=TrainTask.DIRECT_3CLASS,
    stride=2,
)
SingleModelConfig = SingleModelLogistic
