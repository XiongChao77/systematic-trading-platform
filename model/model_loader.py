import os, sys, time, json,hashlib
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, f1_score, accuracy_score, precision_score, recall_score,confusion_matrix
current_work_dir = os.path.dirname(__file__) 
sys.path.append(os.path.join(current_work_dir,'..'))
# Import project modules
from data_process.features import feature
from data_process.common import *
from model.model_factory import ModelFactory
from model.data_loader import TimeSeriesWindowDataset
from model.models.fusion_wrapper import (
    BinaryInferenceWrapper,
    DirectThreeClassInferenceWrapper,
    DualHeadInferenceWrapper,
    FusionWrapper,
)
from model.train_config import *
from model.evaluator import evaluate_numeric_regression, evaluate_classification
from model.training_types import PredictionResult
# -----------------------------------------------------------------------------
# Encapsulated Model Handler
# -----------------------------------------------------------------------------
# model_loader.py

class MetaConfig:
    def _init_config_from_meta(self, meta):
        """
        Extract dataset configuration from a meta dict.
        """
        self.feature_cols = meta["feature_cols"]
        self.seq_len = int(meta["seq_len"])
        # In pipeline mode, final output is typically mapped back to 3 classes.
        # If a sub-model is binary, the wrapper will handle mapping to 3 classes.
        self.classes = meta.get("classes", [0, 1]) 
        self.label_col = meta.get("label_col", "label")

        self.raw_config = meta.get("feature_group_list", [])
        self.feature_group_list = []
        for class_name, params in self.raw_config:
            cls = getattr(feature, class_name, None)
            if isinstance(cls, type) and issubclass(cls, feature.FeatureBase):
                self.feature_group_list.append(feature.FeatureContainer(cls, **params))

TASK_DESCRIPTION_FILENAME = "task_description.json"


def _decode_regression_scores(scores):
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if not np.isfinite(scores).all():
        raise ValueError("Regression model produced non-finite class scores")
    centers = np.asarray(
        [int(Signal.NEGATIVE), int(Signal.NEUTRAL), int(Signal.POSITIVE)]
    )
    return centers[np.abs(scores[:, None] - centers[None, :]).argmin(axis=1)]


def _decode_class_indices(indices):
    signal_values = np.asarray(
        [int(Signal.NEGATIVE), int(Signal.NEUTRAL), int(Signal.POSITIVE)],
        dtype=np.int64,
    )
    return signal_values[np.asarray(indices, dtype=np.int64)]


class ModelHandler(MetaConfig):
    
    def __init__(self,tarin_out_path , device, task_desc_path = None):
        self.device = device
        self.logger = logging.getLogger("trade")
        
        # 1. Read task index
        if task_desc_path is None:
            task_desc_path = os.path.join(tarin_out_path, TASK_DESCRIPTION_FILENAME)
            
        if not os.path.exists(task_desc_path):
            raise FileNotFoundError(f"Task Description not found: {task_desc_path}")
        
            
        with open(task_desc_path, "r", encoding="utf-8") as f:
            self.task_desc = json.load(f)
            
        self.task_type = self.task_desc.get("task_type", "single")
        self.base_dir = os.path.dirname(task_desc_path)
        self.sub_model_conf :dict[str,MetaConfig]= {}
        # For composite tasks (TRIGGER_DIRECTION/LONG_SHORT_OVR): the nn.Module of every sub-model and its
        # task_type (e.g. TRIGGER/DIRECTION), used by evaluate_sub_models() for separate evaluation.
        # Always an empty dict for non composite tasks.
        self.loaded_sub_models: dict = {}
        self.sub_model_task_type: dict = {}

        # 2. Initialize by task type
        self.logger.info(f"🚀 Loading Task: {self.task_type.upper()} from {task_desc_path}")

        if self.task_type in TrainTask.COMBO_TASKS:
            # produced by save_fusion_run: "models": {role: relative_dir_to_a_save_single_run_output}
            self._load_fusion_mode()
        elif self.task_type == TrainTask.MARTINGALE_BINARY:
            self._load_martingale_binary_mode()
        elif self.task_type in TrainTask.BINARY_TASKS:
            # produced by save_single_run for a lone TRIGGER/DIRECTION/LONG_OVR/SHORT_OVR model
            self._load_binary_mode()
        elif self.task_type in TrainTask.REGRESSION_TASKS or self.task_type in (
            TrainTask.DIRECT_3CLASS,
            TrainTask.DUAL_HEAD_3CLASS,
        ):
            # produced by save_single_run for a regression or 3-class model
            self._load_3class_mode()
        else:
            raise ValueError(f"Unknown task type: {self.task_type}")

    def _load_3class_mode(self):
        files = self.task_desc["models"]["main"]
        meta_path = os.path.join(self.base_dir, files["meta"])
        model_path = os.path.join(self.base_dir, files["model"])
        
        # 1. Read meta and initialize configuration
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        self._init_config_from_meta(meta)
        self.classes = meta["classes"]  # In single mode, use classes from meta directly

        # 2. Load the raw training model, then adapt classifiers to the shared
        # three-class probability interface. Regression emits a single score.
        raw_model, _ = ModelFactory.load_from_checkpoint(
            model_path=model_path,
            meta_path=meta_path,
            device=self.device
        )
        raw_model.eval()
        if self.task_type in TrainTask.REGRESSION_TASKS:
            self.model = raw_model
        elif self.task_type == TrainTask.DIRECT_3CLASS:
            self.model = DirectThreeClassInferenceWrapper(raw_model)
        else:
            self.model = DualHeadInferenceWrapper(raw_model)
        self.model.to(self.device)
        self.model.eval()

    def _load_martingale_binary_mode(self):
        files = self.task_desc["models"]["main"]
        meta_path = os.path.join(self.base_dir, files["meta"])
        with open(meta_path, "r", encoding="utf-8") as handle:
            meta = json.load(handle)
        self._init_config_from_meta(meta)
        self.max_layers = meta["task_configuration"]["max_layers"]
        self.breach_positive = meta["task_configuration"]["positive_class"] == "breach"
        self.model, _ = ModelFactory.load_from_checkpoint(
            model_path=os.path.join(self.base_dir, files["model"]),
            meta_path=meta_path, device=self.device,
        )
        self.model.to(self.device)
        self.model.eval()

    def _load_binary_mode(self):
        """
        Load a lone TRIGGER/DIRECTION/LONG_OVR/SHORT_OVR model.

        Direction and OvR binary models are adapted to the common inference
        contract: (three_class_logits, three_class_probabilities). A lone
        TRIGGER model still cannot be a tradable signal because it has no
        direction; BinaryInferenceWrapper raises a clear error if it is used
        for backtesting.
        """
        files = self.task_desc["models"]["main"]
        meta_path = os.path.join(self.base_dir, files["meta"])
        model_path = os.path.join(self.base_dir, files["model"])

        # 1. Read meta and initialize configuration
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        self._init_config_from_meta(meta)
        self.classes = meta["classes"]  # In single mode, use classes from meta directly

        # 2. Load the raw binary model and adapt it to the shared 3-class
        # inference contract expected by predict()/predict_with_ds().
        raw_model, _ = ModelFactory.load_from_checkpoint(
            model_path=model_path,
            meta_path=meta_path,
            device=self.device
        )
        raw_model.eval()
        self.model = BinaryInferenceWrapper(raw_model, task_type=self.task_type)
        self.model.to(self.device)
        self.model.eval()

    def _load_fusion_mode(self):
        sub_models_map = self.task_desc["models"]
        loaded_sub_models = {}
        shared_input_signature = None
        
        # 2. Load all sub-models
        for name, path in sub_models_map.items():
            task_desc_dir = os.path.join(self.base_dir, path)
            with open(os.path.join(task_desc_dir, TASK_DESCRIPTION_FILENAME), "r", encoding="utf-8") as f:
                task_desc = json.load(f)
            models = task_desc["models"]

            sub_model_meta_path = os.path.join(task_desc_dir, models["main"]["meta"])
            sub_model_model_path = os.path.join(task_desc_dir, models["main"]["model"])
            with open(sub_model_meta_path, "r", encoding="utf-8") as f:
                sub_model_meta = json.load(f)
                self.sub_model_conf[name] = MetaConfig()
                self.sub_model_conf[name]._init_config_from_meta(sub_model_meta)
                conf = self.sub_model_conf[name]
                input_signature = (
                    tuple(conf.feature_cols),
                    conf.seq_len,
                    conf.label_col,
                )
                if shared_input_signature is None:
                    shared_input_signature = input_signature
                    self._init_config_from_meta(sub_model_meta)
                elif input_signature != shared_input_signature:
                    raise ValueError(
                        "Fusion sub-model input schemas differ; a shared input "
                        "tensor cannot be used safely. "
                        f"model={name}, expected={shared_input_signature}, "
                        f"actual={input_signature}"
                    )
            self.sub_model_task_type[name] = task_desc.get("task_type")

            self.logger.info(f"   🔄 Loading sub-model '{name}'...")
            model, _ = ModelFactory.load_from_checkpoint(
                model_path=sub_model_model_path,
                meta_path=sub_model_meta_path,
                device=self.device
            )
            model.eval()
            loaded_sub_models[name] = model

        # 3. Assemble wrapper
        self.model = FusionWrapper(loaded_sub_models, task_type=self.task_type)
        self.model.to(self.device)
        self.model.eval()
        self.loaded_sub_models = loaded_sub_models

    @staticmethod
    def _inference_batches(ds, batch_size):
        if isinstance(ds, TimeSeriesWindowDataset):
            return ds.iter_batches(batch_size)
        return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    def _collect_sub_model_batch(self, outputs, labels, returns, collected):
        """Transform only small batch logits, never the full feature tensor."""
        from model.tasks.strategies import BinaryTask
        from model.training_types import TensorSplit

        for name, logits in outputs.items():
            task_type = self.sub_model_task_type[name]
            transformed = BinaryTask(task_type, TrainConfig(), self.device).dataset_split(
                TensorSplit(logits.detach().cpu(), labels.cpu(), returns.cpu())
            )
            if len(transformed):
                collected[name][0].append(transformed.X.argmax(dim=1).numpy())
                collected[name][1].append(transformed.y.numpy())

    def _sub_model_prediction_frame(self, df, ds, sub_model_probs, is_live):
        """Build per-bar sub-model predictions aligned to the original frame."""
        if not sub_model_probs:
            return pd.DataFrame(index=df.index)

        probabilities = {
            name: np.concatenate(batches)
            for name, batches in sub_model_probs.items()
            if batches
        }
        if not probabilities:
            return pd.DataFrame(index=df.index)

        output = pd.DataFrame(index=df.index)
        for name, probs in probabilities.items():
            if is_live:
                positions = [df.index[-1]]
                batch = probs[-1:]
            else:
                if ds.indices is None:
                    continue
                valid_len = min(len(ds.indices), len(probs))
                positions = np.asarray(ds.indices[:valid_len])
                batch = probs[:valid_len]
            pred_column = f"sub_{name}_pred"
            output[pred_column] = np.nan
            output.loc[positions, pred_column] = batch.argmax(axis=1)
            for class_index in range(batch.shape[1]):
                column = f"sub_{name}_prob_{class_index}"
                output[column] = np.nan
                output.loc[positions, column] = batch[:, class_index]
        return output

    def _sub_model_metrics(self, collected):
        results = {}
        for name, (predictions, targets) in collected.items():
            if not predictions:
                results[name] = {}
                continue
            stats = self.evaluate_performance(
                np.concatenate(targets), np.concatenate(predictions)
            )
            stats.pop("signal", None)
            results[name] = {"task_type": self.sub_model_task_type[name], **stats}
        return results

    def evaluate_sub_models(self, df, kline_interval_ms, batch_size=2048, ds=None):
        """Evaluate binary tasks on shared batches without copying all windows."""
        if not self.loaded_sub_models:
            return {}
        if ds is None:
            ds = TimeSeriesWindowDataset(
                df=df,
                kline_interval_ms=kline_interval_ms,
                feature_cols=self.feature_cols,
                label_col=self.label_col,
                seq_len=self.seq_len,
                is_live=False,
                materialize_windows=False,
            )
        self._validate_inference_dataset(ds)
        collected = {name: ([], []) for name in self.loaded_sub_models}
        for model in self.loaded_sub_models.values():
            model.eval()
        with torch.no_grad():
            for inputs, labels, returns in self._inference_batches(ds, batch_size):
                inputs = inputs.to(self.device)
                outputs = {name: model(inputs) for name, model in self.loaded_sub_models.items()}
                self._collect_sub_model_batch(outputs, labels, returns, collected)
        return self._sub_model_metrics(collected)

    # Every training stage is reported under its strategy-facing name; the
    # out-of-distribution region is the tradable forward period of the backtest.
    STAGE_REGIONS = (
        ("train", "train"),
        ("valid", "valid"),
        ("test", "test"),
        ("forward", "oos"),
    )

    @staticmethod
    def _binary_task_targets(labels, task_type):
        """Map Signal labels to a binary sub-model target, mirroring BinaryTask.

        Returns a boolean mask of usable rows plus the full-length binary
        target, so predictions can be scored with the task's own semantics.
        """
        from model.train_config import TrainTask

        labels = np.asarray(labels, dtype=np.int64)
        neutral = int(Signal.NEUTRAL)
        positive = int(Signal.POSITIVE)
        negative = int(Signal.NEGATIVE)
        if task_type == TrainTask.TRIGGER:
            return np.ones(len(labels), dtype=bool), (labels != neutral).astype(np.int64)
        if task_type == TrainTask.DIRECTION:
            return labels != neutral, (labels == positive).astype(np.int64)
        if task_type == TrainTask.LONG_OVR:
            return np.ones(len(labels), dtype=bool), (labels == positive).astype(np.int64)
        if task_type == TrainTask.SHORT_OVR:
            return np.ones(len(labels), dtype=bool), (labels == negative).astype(np.int64)
        raise ValueError(f"Unsupported binary task: {task_type}")

    def stage_performance(self, frame, time_regions, sub_model_predictions=None):
        """Evaluate fused and sub-model metrics separately for every stage.

        ``frame`` must carry the label column and the fused ``pred`` column.
        ``time_regions`` provides the timestamp boundaries recorded by window training.
        """
        if time_regions is None or not time_regions:
            return {}
        if self.label_col not in frame.columns:
            return {}

        metric_frame = frame
        sub_model_columns = ()
        if sub_model_predictions is not None and len(sub_model_predictions.columns):
            sub_model_columns = list(sub_model_predictions.columns)
            metric_frame = frame.join(sub_model_predictions)
        sub_model_pred_columns = [
            column
            for column in sub_model_columns
            if column.startswith("sub_")
            and column.endswith("_pred")
            and column[len("sub_") : -len("_pred")] in self.sub_model_task_type
        ]

        times = pd.to_datetime(metric_frame["open_time_date_utc"], utc=True)
        results = {}
        for stage, region_key in self.STAGE_REGIONS:
            region = time_regions.get(region_key)
            if not region:
                continue
            start = pd.Timestamp(region["start"])
            end = pd.Timestamp(region["end"])
            before_end = times < end if region.get("exclusive_end") else times <= end
            stage_frame = metric_frame.loc[(times >= start) & before_end]
            stage_result = {
                "start": region["start"],
                "end": region["end"],
                "bar_count": int(len(stage_frame)),
            }

            fused_rows = stage_frame[["pred", self.label_col]].dropna()
            stage_result["predicted_count"] = int(len(fused_rows))
            if fused_rows.empty:
                stage_result["fused"] = {}
            elif self.task_type == TrainTask.MARTINGALE_BINARY:
                rows = self._martingale_evaluation_rows(stage_frame)
                stage_result["predicted_count"] = int(len(rows))
                stage_result["fused"] = self._martingale_binary_metrics(rows)
            elif self.task_type == TrainTask.MARTINGALE_REGRESSION:
                stage_result["fused"] = evaluate_numeric_regression(
                    PredictionResult(
                        y_true=fused_rows[self.label_col].to_numpy(),
                        probabilities=None,
                        predictions=fused_rows["pred"].to_numpy(),
                    ),
                    list(range(10)),
                )
            else:
                stage_result["fused"] = self.evaluate_performance(
                    fused_rows[self.label_col].astype(int).to_numpy(),
                    fused_rows["pred"].astype(int).to_numpy(),
                )

            sub_models = {}
            for column in sub_model_pred_columns:
                name = column[len("sub_") : -len("_pred")]
                task_type = self.sub_model_task_type[name]
                rows = stage_frame[[self.label_col, column]].dropna()
                if rows.empty:
                    sub_models[name] = {
                        "task_type": task_type,
                        "sample_count": 0,
                    }
                    continue
                labels = rows[self.label_col].astype(int).to_numpy()
                predictions = rows[column].astype(int).to_numpy()
                mask, targets = self._binary_task_targets(labels, task_type)
                stats = self.evaluate_performance(targets[mask], predictions[mask])
                stats.pop("signal", None)
                sub_models[name] = {
                    "task_type": task_type,
                    "sample_count": int(mask.sum()),
                    **stats,
                }
            trigger_columns = [
                column for column in sub_model_pred_columns
                if self.sub_model_task_type[column[len("sub_") : -len("_pred")]]
                == TrainTask.TRIGGER
            ]
            for column in sub_model_pred_columns:
                name = column[len("sub_") : -len("_pred")]
                if self.sub_model_task_type[name] != TrainTask.DIRECTION:
                    continue
                rows = stage_frame.dropna(subset=[self.label_col, column])
                scopes = {"all_predictions": rows}
                if trigger_columns:
                    scopes["trigger_predicted_trade"] = rows.loc[
                        rows[trigger_columns[0]] == 1
                    ]
                scope_stats = {}
                for scope, selected in scopes.items():
                    labels = selected[self.label_col].astype(int).to_numpy()
                    predictions = np.where(
                        selected[column].to_numpy() == 1,
                        int(Signal.POSITIVE),
                        int(Signal.NEGATIVE),
                    )
                    stats = self.evaluate_performance(labels, predictions) if len(labels) else {}
                    stats.pop("signal", None)
                    scope_stats[scope] = {
                        "sample_count": int(len(labels)),
                        "neutral_count": int(np.sum(labels == int(Signal.NEUTRAL))),
                        **stats,
                    }
                sub_models[name]["prediction_scopes"] = scope_stats
            stage_result["sub_models"] = sub_models
            results[stage] = stage_result
        return results

    def predict(self, df, kline_interval_ms, is_live=True, batch_size=2048,
                diff_thresh=None, min_thresh=0.3, stride=1, cache_path='',
                use_cache=False, show_feature_distribution=True):
        """Predict with bounded window memory and original timestamp alignment."""
        ds = TimeSeriesWindowDataset(
            df=df,
            kline_interval_ms=kline_interval_ms,
            feature_cols=self.feature_cols,
            label_col=self.label_col,
            seq_len=self.seq_len,
            is_live=is_live,
            stride=stride,
            cache_path=cache_path,
            use_cache=use_cache,
            show_feature_distribution=show_feature_distribution,
            materialize_windows=use_cache,
        )
        frame, stats, _, _ = self.predict_with_ds(
            ds, df, is_live=is_live, batch_size=batch_size,
            diff_thresh=diff_thresh, min_thresh=min_thresh,
        )
        return frame, stats

    def predict_with_ds(self, ds, df, is_live=True, batch_size=512, diff_thresh=None,
                        min_thresh=0.3, evaluate_sub_models=False, collect_sub_predictions=False):
        """Return aligned predictions, fused metrics, optional sub-model metrics and
        per-row sub-model predictions.

        The fourth value holds one row per input bar (same index as ``df``) with
        ``sub_{name}_pred``, ``sub_{name}_prob_0`` and ``sub_{name}_prob_1`` for
        every loaded sub-model, so composite models can be evaluated component
        by component.
        Rows without a valid window stay NaN. It is empty for single models.
        """
        if self.task_type == TrainTask.MARTINGALE_BINARY:
            if diff_thresh is not None:
                raise ValueError("Signal thresholds are not supported for martingale probabilities")
            frame, stats = self.predict_raw_probabilities_with_ds(ds, df, is_live, batch_size)
            return frame, stats, {}, pd.DataFrame(index=df.index)
        self.logger.info(f"Starting inference pipeline (Mode={'Live' if is_live else 'Backtest'}, diff_thresh={diff_thresh})...")
        is_regression = self.task_type in TrainTask.REGRESSION_TASKS
        is_numeric_regression = self.task_type == TrainTask.MARTINGALE_REGRESSION
        if is_regression and diff_thresh is not None:
            raise ValueError("diff_thresh is a probability threshold and is not supported for regression scores")
        self._validate_inference_dataset(ds)
        # Check whether any valid windows were generated (may be dropped if too short or discontinuous)
        if len(ds) == 0:
            self.logger.warning("No valid windows generated after continuity check!")
            df_empty = df.copy()
            for c in ['pred', 'pred_prob', 'prob_short', 'prob_neutral', 'prob_long', 'net_score', 'regression_score', 'direction_pred']:
                df_empty[c] = np.nan
            return df_empty, {}, {}, pd.DataFrame(index=df.index)

        self.logger.info(f"Dataset created. Valid windows: {len(ds)}")

        # 2. Inference loop (logits -> probabilities)
        probs_list = []
        direction_preds_list = []
        collected = {name: ([], []) for name in self.loaded_sub_models} if evaluate_sub_models else {}
        sub_model_probs = {
            name: [] for name in self.loaded_sub_models
        } if evaluate_sub_models or collect_sub_predictions else {}
        self.model.eval()
        with torch.no_grad():
            for xb, labels, returns in self._inference_batches(ds, batch_size):
                xb = xb.to(self.device)
                if is_regression:
                    probs_list.append(self.model(xb).reshape(-1).cpu().numpy())
                else:
                    if sub_model_probs:
                        _, fused_probs, outputs = self.model.forward_with_submodel_logits(xb)
                        if collected:
                            self._collect_sub_model_batch(outputs, labels, returns, collected)
                        for name, logits in outputs.items():
                            sub_model_probs[name].append(
                                torch.softmax(logits.detach().float(), dim=1).cpu().numpy()
                            )
                        if self.task_type == TrainTask.TRIGGER_DIRECTION:
                            direction_indices = outputs["direction"].argmax(dim=1)
                            direction_predictions = torch.where(
                                direction_indices == 0,
                                int(Signal.NEGATIVE),
                                int(Signal.POSITIVE),
                            )
                            direction_preds_list.append(direction_predictions.cpu().numpy())
                    else:
                        _, fused_probs = self.model(xb)
                    probs_list.append(fused_probs.cpu().numpy())

        # Concatenate all batches
        probs_all = np.concatenate(probs_list)
        regression_scores = probs_all.reshape(-1) if is_regression else None
        if is_regression:
            if is_numeric_regression:
                if not np.isfinite(regression_scores).all():
                    raise ValueError("Regression model produced non-finite numeric scores")
                final_pred = regression_scores
            else:
                final_pred = _decode_regression_scores(regression_scores)
            final_conf = np.full(len(final_pred), np.nan)
            p_short = p_neutral = p_long = np.full(len(final_pred), np.nan)
            net_score = regression_scores
        else:
            p_short = probs_all[:, 0]
            p_neutral = probs_all[:, 1]
            p_long = probs_all[:, 2]
            net_score = p_long - p_short

            # 3. Final signal logic
            if diff_thresh is not None:
                final_pred = np.full(len(probs_all), int(Signal.NEUTRAL))
                final_conf = np.zeros(len(probs_all))

                mask_long = (net_score > diff_thresh) & (p_long > min_thresh)
                final_pred[mask_long] = int(Signal.POSITIVE)
                final_conf[mask_long] = net_score[mask_long]
                mask_short = (net_score < -diff_thresh) & (p_short > min_thresh)
                final_pred[mask_short] = int(Signal.NEGATIVE)
                final_conf[mask_short] = -net_score[mask_short]
            else:
                final_pred = _decode_class_indices(probs_all.argmax(axis=1))
                final_conf = probs_all.max(axis=1)

        # 4. Core fix: precise alignment and backfill
        # Create a copy and initialize columns with NaN so discontinuity "gaps" are preserved for position management
        df_out = df.copy()
        cols_to_init = ['pred', 'pred_prob', 'prob_short', 'prob_neutral', 'prob_long', 'net_score', 'regression_score', 'direction_pred']
        for c in cols_to_init:
            df_out[c] = np.nan
        
        if not is_live:
            # === Backtest mode: pin signals to correct original timestamps using ds.indices ===
            if ds.indices is not None:
                # Ensure index and prediction lengths align
                valid_len = min(len(ds.indices), len(final_pred))
                active_indices = ds.indices[:valid_len]
                
                df_out.loc[active_indices, 'pred'] = final_pred[:valid_len]
                df_out.loc[active_indices, 'pred_prob'] = final_conf[:valid_len]
                df_out.loc[active_indices, 'prob_short'] = p_short[:valid_len]
                df_out.loc[active_indices, 'prob_neutral'] = p_neutral[:valid_len]
                df_out.loc[active_indices, 'prob_long'] = p_long[:valid_len]
                df_out.loc[active_indices, 'net_score'] = net_score[:valid_len]
                if direction_preds_list:
                    direction_predictions = np.concatenate(direction_preds_list)
                    df_out.loc[active_indices, 'direction_pred'] = direction_predictions[:valid_len]
                if is_regression:
                    df_out.loc[active_indices, 'regression_score'] = regression_scores[:valid_len]
        else:
            # === Live mode: only fill the latest bar ===
            if len(final_pred) > 0:
                last_idx = df.index[-1]
                df_out.at[last_idx, 'pred'] = final_pred[-1]
                df_out.at[last_idx, 'pred_prob'] = final_conf[-1]
                df_out.at[last_idx, 'net_score'] = net_score[-1]
                if is_regression:
                    df_out.at[last_idx, 'regression_score'] = regression_scores[-1]

        sub_model_predictions = self._sub_model_prediction_frame(
            df, ds, sub_model_probs, is_live
        )

        # 5. Compute evaluation metrics (only when not live and label column exists)
        stats = {}
        if not is_live and self.label_col in df_out.columns:
            # Only evaluate rows that have both predictions and labels
            df_valid = df_out[['pred', self.label_col]].dropna()
            if not df_valid.empty:
                if is_numeric_regression:
                    stats = evaluate_numeric_regression(
                        PredictionResult(
                            y_true=df_valid[self.label_col].to_numpy(),
                            probabilities=None,
                            predictions=df_valid['pred'].to_numpy(),
                        ),
                        list(range(10)),
                    )
                    self.logger.info("Numeric regression metrics: %s", stats)
                else:
                    y_true = df_valid[self.label_col].values.astype(int)
                    y_pred = df_valid['pred'].values.astype(int)
                    stats = self.evaluate_performance(y_true, y_pred)
                    self.logger.info("\n" + classification_report(y_true, y_pred, digits=4, zero_division=0))
                    self._log_performance_summary(stats)
                    self.logger.info(f"Label distribution (true): {stats.get('label_proportions_true', {})}")
        stats['feature_config'] = self.raw_config
        stats['feature_cols']   = self.feature_cols
        self.logger.info(f"Inference complete. Valid signals: {len(final_pred)}")
        return (
            df_out,
            stats,
            self._sub_model_metrics(collected),
            sub_model_predictions,
        )

    def predict_binary_component_with_ds(self, ds, df, is_live=False, batch_size=512, **kwargs):
        """Export a binary component once, including its unfused probabilities.

        Trigger predictions describe action/no-action and are only suitable for
        component analysis or subsequent fusion, never directional trading.
        """
        if self.task_type not in (TrainTask.TRIGGER, TrainTask.DIRECTION,
                                  TrainTask.LONG_OVR, TrainTask.SHORT_OVR):
            raise ValueError("Component export requires a directional or trigger binary task")
        self._validate_inference_dataset(ds)
        frame = df.copy()
        for column in ("pred", "direction_pred", "pred_prob", "prob_short", "prob_neutral",
                       "prob_long", "net_score", "regression_score"):
            frame[column] = np.nan
        role = self.task_type.lower()
        sub = pd.DataFrame(index=df.index, columns=[f"sub_{role}_pred", f"sub_{role}_prob_0",
                                                   f"sub_{role}_prob_1"], dtype=float)
        batches = []
        self.model.eval()
        with torch.no_grad():
            for inputs, _, _ in self._inference_batches(ds, batch_size):
                logits = self.model.model(inputs.to(self.device))
                batches.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        if not batches:
            return frame, {}, {}, sub
        probabilities = np.concatenate(batches)
        if probabilities.shape != (len(ds), 2) or not np.isfinite(probabilities).all():
            raise ValueError("Binary component produced invalid probabilities")
        indices = [df.index[-1]] if is_live else ds.indices
        probabilities = probabilities[-1:] if is_live else probabilities
        negative, positive = probabilities.T
        raw_pred = probabilities.argmax(axis=1)
        sub.loc[indices] = np.column_stack((raw_pred, negative, positive))
        zero = np.zeros_like(positive)
        if self.task_type == TrainTask.TRIGGER:
            mapped = np.column_stack((zero, negative, positive))
            signals = raw_pred
        else:
            if self.task_type == TrainTask.DIRECTION:
                mapped = np.column_stack((negative, zero, positive))
            elif self.task_type == TrainTask.LONG_OVR:
                mapped = np.column_stack((zero, negative, positive))
            else:
                mapped = np.column_stack((positive, negative, zero))
            signals = _decode_class_indices(mapped.argmax(axis=1))
        frame.loc[indices, ["prob_short", "prob_neutral", "prob_long"]] = mapped
        frame.loc[indices, "pred"] = signals
        frame.loc[indices, "pred_prob"] = mapped.max(axis=1)
        frame.loc[indices, "net_score"] = mapped[:, 2] - mapped[:, 0]
        return frame, {}, {}, sub

    def predict_raw_probabilities_with_ds(self, ds, df, is_live=False, batch_size=512):
        """Predict survival probabilities without adapting them to trading signals."""
        if self.task_type != TrainTask.MARTINGALE_BINARY:
            raise ValueError("Raw survival probabilities require MARTINGALE_BINARY")
        self._validate_inference_dataset(ds)
        frame = df.copy()
        for column in ["pred", "direction_pred", "pred_prob", "prob_short", "prob_neutral",
                       "prob_long", "net_score", "regression_score",
                       "survival_probability", "breach_probability"]:
            frame[column] = np.nan
        stats = {"feature_config": self.raw_config, "feature_cols": self.feature_cols}
        batches = []
        self.model.eval()
        with torch.no_grad():
            for inputs, _, _ in self._inference_batches(ds, batch_size):
                logits = self.model(inputs.to(self.device))
                batches.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        if not batches:
            return frame, stats
        probabilities = np.concatenate(batches)
        if probabilities.shape != (len(ds), 2) or not np.isfinite(probabilities).all():
            raise ValueError("Martingale model must produce finite binary probabilities")
        indices = [df.index[-1]] if is_live else ds.indices
        positive_probability = probabilities[-1:, 1] if is_live else probabilities[:, 1]
        survival = 1.0 - positive_probability if self.breach_positive else positive_probability
        frame.loc[indices, "survival_probability"] = survival
        frame.loc[indices, "breach_probability"] = 1.0 - survival
        frame.loc[indices, "pred"] = (survival >= 0.5).astype(int)
        frame.loc[indices, "pred_prob"] = np.maximum(survival, 1.0 - survival)
        if not is_live and self.label_col in frame:
            rows = self._martingale_evaluation_rows(frame.loc[indices])
            stats.update(self._martingale_binary_metrics(rows))
        return frame, stats

    def _martingale_evaluation_rows(self, frame):
        rows = frame.dropna(subset=[self.label_col, "pred", "survival_probability"]).copy()
        rows[self.label_col] = pd.to_numeric(rows[self.label_col], errors="coerce")
        labels = rows[self.label_col]
        return rows.loc[labels.between(0, 9) & (labels == np.floor(labels))]

    def _martingale_binary_metrics(self, rows):
        if rows.empty:
            return {}
        survival = rows["survival_probability"].to_numpy()
        return evaluate_classification(PredictionResult(
            y_true=(rows[self.label_col].to_numpy() <= self.max_layers).astype(int),
            probabilities=np.column_stack([1.0 - survival, survival]),
            predicted_labels=rows["pred"].to_numpy().astype(int),
        ), [0, 1])

    def _validate_inference_dataset(self, ds) -> None:
        """Require exact feature identity/order before accepting a prebuilt dataset."""
        expected_features = list(self.feature_cols)
        actual_features = getattr(ds, "feature_names", None)
        if actual_features is None:
            raise ValueError(
                "Inference dataset does not expose feature_names; exact model "
                "input compatibility cannot be verified"
            )
        actual_features = list(actual_features)
        if actual_features != expected_features:
            missing = [name for name in expected_features if name not in actual_features]
            unexpected = [name for name in actual_features if name not in expected_features]
            raise ValueError(
                "Inference dataset feature schema mismatch; refusing to infer. "
                f"missing={missing}, unexpected={unexpected}, "
                f"expected_order={expected_features}, actual_order={actual_features}"
            )

        if isinstance(ds, TimeSeriesWindowDataset):
            shape = ds.input_shape
        else:
            inputs = getattr(ds, "X", None)
            shape = None if inputs is None else tuple(inputs.shape)
        if shape is None or len(shape) != 3:
            raise ValueError(f"Inference dataset must have shape [N, T, F], got {shape}")
        if shape[1] != self.seq_len or shape[2] != len(expected_features):
            raise ValueError(
                "Inference dataset shape is incompatible with model metadata: "
                f"expected [N, {self.seq_len}, {len(expected_features)}], got {shape}"
            )

    def scan_thresholds(self, df, kline_interval_ms, thresholds=[0.05, 0.1, 0.15, 0.2, 0.25, 0.3], batch_size=1024):
        """
        Scan multiple thresholds in one run to compare model performance.
        
        Idea:
        1. Run inference once to get raw probabilities.
        2. Apply different diff_thresh logic in memory.
        3. Compute per-threshold signal density, precision, and recall.
        """
        self.logger.info(f"🔍 Scanning thresholds: {thresholds}...")
        if self.task_type in TrainTask.REGRESSION_TASKS or self.task_type == TrainTask.MARTINGALE_BINARY:
            raise ValueError("Signal threshold scans are not defined for this task")
        
        # 1. Prepare data & run inference (reuse dataset logic)
        ds = TimeSeriesWindowDataset(
            df=df, 
            kline_interval_ms = kline_interval_ms,
            feature_cols=self.feature_cols, 
            label_col=self.label_col,
            seq_len=self.seq_len,
            is_live = False,
            materialize_windows=False,
        )

        # 2. Get raw probabilities
        probs_list = []
        self.model.eval()
        with torch.no_grad():
            for xb, _, _ in self._inference_batches(ds, batch_size):
                xb = xb.to(self.device)
                # Common inference interface returns a [B, 3] probability distribution.
                _, fused_probs = self.model(xb)
                probs_list.append(fused_probs.cpu().numpy())
        
        if not probs_list:
            self.logger.warning("No predictions generated!")
            return pd.DataFrame()

        # Concatenate all batches: [N, 3]
        probs_all = np.concatenate(probs_list)
        
        # 3. Align true labels (y_true)
        # TimeSeriesWindowDataset outputs start from seq_len-1
        valid_idx = ds.indices
        
        # Truncate to avoid length mismatch
        min_len = min(len(valid_idx), len(probs_all))
        valid_idx = valid_idx[:min_len]
        probs_all = probs_all[:min_len]
        
        # Check label existence for evaluation
        if self.label_col not in df.columns:
            self.logger.warning("No label column found in df, cannot evaluate performance.")
            return pd.DataFrame()
            
        y_true = df.loc[valid_idx, self.label_col].values.astype(int)

        # 4. Precompute net score
        # Probability columns are ordered Short, Neutral, Long.
        p_short = probs_all[:, 0]
        p_long = probs_all[:, 2]
        net_score = p_long - p_short  # range [-1, 1]

        # 5. Evaluate each threshold
        results = []
        
        for th in thresholds:
            # Initialize predictions to 1 (neutral/range)
            preds = np.full(len(y_true), int(Signal.NEUTRAL))
            
            # Apply threshold logic
            preds[net_score > th] = int(Signal.POSITIVE )
            preds[net_score < -th] = int(Signal.NEGATIVE)
            
            # Compute metrics
            # output_dict=True returns a dict for easy extraction
            report = classification_report(y_true, preds, output_dict=True, zero_division=0)
            
            # Count signals (non-neutral)
            n_short = np.sum(preds == int(Signal.NEGATIVE))
            n_long = np.sum(preds == int(Signal.POSITIVE ))
            total_signals = n_short + n_long
            coverage = total_signals / len(y_true)
            
            # Extract key metrics
            res_row = {
                "Threshold": th,
                "Signals": total_signals,   # Signal count
                "Coverage": coverage,       # Coverage (signal frequency)
                
                # Precision: how many taken signals are correct?
                "Prec_Short": report[str(int(Signal.NEGATIVE))]['precision'],
                "Prec_Long": report[str(int(Signal.POSITIVE ))]['precision'],
                
                # Recall: how many opportunities were captured?
                "Rec_Short": report[str(int(Signal.NEGATIVE))]['recall'],
                "Rec_Long": report[str(int(Signal.POSITIVE ))]['recall'],
                
                # Macro F1
                "Macro_F1": report['macro avg']['f1-score']
            }
            results.append(res_row)

        # 6. Build summary DataFrame
        df_res = pd.DataFrame(results)
        
        # Print ASCII table
        print("\n" + "="*80)
        print("📊 Threshold Scan Report (search best diff threshold)")
        print("="*80)
        # Formatted printing
        print(df_res.to_string(formatters={
            'Threshold': '{:.2f}'.format,
            'Coverage': '{:.2%}'.format,
            'Prec_Short': '{:.2%}'.format,
            'Prec_Long': '{:.2%}'.format,
            'Rec_Short': '{:.2%}'.format,
            'Rec_Long': '{:.2%}'.format,
            'Macro_F1': '{:.4f}'.format
        }))
        print("="*80 + "\n")
        
        return df_res

    def _log_performance_summary(self, stats: dict) -> None:
        """Log the headline metrics using the same keys stored in backtest JSON."""
        self.logger.info(
            "Backtest model metrics | Accuracy: %.4f | Macro-F1: %.4f | Weighted-F1: %.4f",
            stats["accuracy"],
            stats["f1_macro"],
            stats["f1_weighted"],
        )

    def evaluate_performance(self, y_true, y_pred):
        """
        Returned stats are guaranteed to be directly serializable by json.dumps.
        """
        # Ensure numpy arrays for unified processing
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        stats = {}

        # ===== Basic metrics =====
        stats["accuracy"] = float(accuracy_score(y_true, y_pred))
        stats["f1_macro"] = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        stats["f1_weighted"] = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
        stats["precision_weighted"] = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
        stats["recall_weighted"] = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))

        # ===== Classification report (dict) =====
        stats["classification_report"] = classification_report(
            y_true, y_pred, output_dict=True, zero_division=0
        )
        # sklearn keys are typically strings ('0','1','2' / 'accuracy' / 'macro avg'); we will json_safe at the end

        # ===== Confusion matrix =====
        labels = sorted(np.unique(np.concatenate([y_true, y_pred])).tolist())
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        stats["confusion_matrix"] = {
            "labels": [int(x) for x in labels],     # Force Python int
            "matrix": cm.tolist(),                  # list[list[int]]
        }

        # ===== Precision lift vs base rate =====
        precision_lift = {}

        n_total_true = len(y_true)

        for cls in labels:
            cls_int = int(cls)

            true_count = int(np.sum(y_true == cls))
            base_rate = float(true_count / n_total_true) if n_total_true > 0 else 0.0

            cls_key = str(cls_int)
            cls_report = stats["classification_report"].get(cls_key, {})
            precision = float(cls_report.get("precision", 0.0))

            lift = precision / base_rate if base_rate > 0 else None

            precision_lift[cls_int] = {
                "precision": precision,
                "base_rate": base_rate,
                "lift": lift,
                "lift_pct": float((lift - 1.0) * 100.0) if lift is not None else None,
            }

        stats["precision_lift"] = precision_lift
        
        # ===== Distribution info =====
        unique_t, cnt_t = np.unique(y_true, return_counts=True)
        unique_p, cnt_p = np.unique(y_pred, return_counts=True)

        stats["label_distribution_true"] = {int(k): int(v) for k, v in zip(unique_t, cnt_t)}
        stats["label_distribution_pred"] = {int(k): int(v) for k, v in zip(unique_p, cnt_p)}

        # 2. Core change: add the class proportions
        n_total_true = len(y_true)
        if n_total_true > 0:
            stats["label_proportions_true"] = {
                int(k): float(v / n_total_true) for k, v in zip(unique_t, cnt_t)
            }
        else:
            stats["label_proportions_true"] = {}
        # ===== Signal metrics (based on project's Signal definition) =====
        NEUTRAL = int(Signal.NEUTRAL)
        NEG = int(Signal.NEGATIVE)
        POS = int(Signal.POSITIVE)

        mask_signal = (y_pred != NEUTRAL)
        n_total = int(len(y_pred))
        n_signal = int(mask_signal.sum())

        signal = {
            "total_samples": n_total,
            "signal_count": n_signal,
            "coverage": float(n_signal / n_total) if n_total > 0 else 0.0,
        }

        if n_signal > 0:
            y_true_sig = y_true[mask_signal]
            y_pred_sig = y_pred[mask_signal]
            signal["directional_accuracy"] = float(np.mean(y_true_sig == y_pred_sig))

            # Per-direction stats (based on predicted trigger)
            for name, cls in [("short", NEG), ("long", POS)]:
                m = (y_pred == cls)
                cnt = int(m.sum())
                signal[f"{name}_count"] = cnt
                signal[f"{name}_win_rate"] = float(np.mean(y_true[m] == cls)) if cnt > 0 else None

        stats["signal"] = signal

        # ===== Final step: force JSON-safe =====
        stats = json_safe(stats)

        return stats

    def construct_dataset(self, df, kline_interval_ms, is_live=True):
        """
        Construct dataset using the primary sub-model's configuration.
        This is useful for external modules that want to reuse the same dataset logic.
        """ 
        # This line replaces your original ds = [None, None] plus the loop
        ds = {}
        for key, conf in self.sub_model_conf.items():
            self.logger.info(f"Constructing dataset using sub-model '{key}' configuration...")
            hash_value  = self.generate_config_hash(conf.feature_cols, conf.seq_len)
            self.logger.info(f"Dataset Config Hash (SHA256): {hash_value}")
            if hash_value not in ds:
                ds[hash_value] = TimeSeriesWindowDataset(
                    df=df,
                    kline_interval_ms = kline_interval_ms,
                    feature_cols=conf.feature_cols,
                    label_col=conf.label_col,
                    seq_len=conf.seq_len,
                    is_live=is_live,
                )
        return ds

    def generate_config_hash(feature_cols: list, seq_len: int):
        """
        Combine the feature list and the window size into a unique configuration hash
        """
        # 1. Build a dict or tuple carrying every piece of core information
        # Make sure the feature list is ordered (if the model input depends on the order)
        config_dict = {
            "features": feature_cols,
            "seq_len": seq_len
        }
        
        # 2. Serialize into a stable JSON string
        # sort_keys=True is essential, so the dict key order cannot change the result
        config_str = json.dumps(config_dict, sort_keys=True).encode('utf-8')
        
        # 3. Compute the SHA256 (safer than MD5, more collision resistant)
        return hashlib.sha256(config_str).hexdigest()
