import copy
import math
import warnings
from typing import Any, Dict, Optional

import torch

from .base import Callback
from ..model_utils.scheduler import Schedule

class EarlyStopping(Callback):
    """Stop training when a monitored quantity has stopped improving.

    Args:
        monitor (str): Quantity to be monitored.
        min_delta (float): Minimum change in the monitored quantity to qualify as an improvement.
        patience (int): Number of epochs with no improvement after which training will be stopped.
        mode (str): One of {"min", "max"}.
        verbose (int): Verbosity mode.
        restore_best_weights (bool): Whether to restore model weights from the epoch
            with the best value of the monitored quantity. If False, the model weights
            obtained at the last step of training are used. Requires the handler state
            to be saved (e.g., via ModelCheckpoint).
    """

    def __init__(self, monitor: str = 'val_loss', min_delta: float = 0.0, patience: int = 10,
                 mode: str = 'min', verbose: int = 0, restore_best_weights: bool = False):
        super().__init__()
        self.monitor = monitor
        self.patience = patience
        self.verbose = verbose
        self.min_delta = min_delta
        self.wait = 0
        self.stopped_epoch = 0
        self.restore_best_weights = restore_best_weights
        self.best_weights = None  # To store weights if restore_best_weights is True

        if mode not in ['min', 'max']:
            warnings.warn(f"EarlyStopping mode '{mode}' is unknown, fallback to 'min'.", RuntimeWarning)
            mode = 'min'
        self.mode = mode
        if self.mode == 'min':
            self.monitor_op = torch.lt
            self.min_delta *= -1  # Adjust delta for minimization
            self.best = torch.tensor(torch.inf)
        else:
            self.monitor_op = torch.gt
            self.best = torch.tensor(-torch.inf)

    def on_train_begin(self, logs: Optional[Dict[str, Any]] = None):
        self.wait = 0  # Reset wait counter at the beginning of training
        self.stopped_epoch = 0
        self.best = torch.tensor(torch.inf) if self.mode == 'min' else torch.tensor(-torch.inf)
        self.best_weights = None

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None):
        logs = logs or {}
        current = logs.get(self.monitor)
        if current is None:
            warnings.warn(f"Early stopping requires {self.monitor} available!, skipping.", RuntimeWarning)
            return

        current_tensor = torch.tensor(current)
        if self.monitor_op(current_tensor - self.min_delta, self.best):
            self.best = current_tensor
            self.wait = 0
            if self.restore_best_weights:
                # Need deep copy if model can be modified later
                self.best_weights = copy.deepcopy(self.handler.model.state_dict())
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.stopped_epoch = epoch + 1  # Store 1-based epoch
                self.handler._stop_training = True  # Signal handler to stop
                if self.restore_best_weights and self.best_weights is not None:
                    if self.verbose > 0:
                        print("Restoring model weights from the end of the best epoch.")
                    self.handler.model.load_state_dict(self.best_weights)
                if self.verbose > 0:
                    print(f"Epoch {self.stopped_epoch}: early stopping")

    def state_dict(self) -> Dict[str, Any]:
        state = {
            'wait': self.wait,
            'stopped_epoch': self.stopped_epoch,
            'best': self.best.item(),
            # Don't save best_weights here, rely on ModelCheckpoint or handler save
        }
        return state

    def load_state_dict(self, state_dict: Dict[str, Any]):
        self.wait = state_dict.get('wait', 0)
        self.stopped_epoch = state_dict.get('stopped_epoch', 0)
        self.best = torch.tensor(state_dict.get('best', self.best.item()))
        # best_weights are restored via handler load or ModelCheckpoint


class ParamScheduler(Callback):
    """
    The ParamScheduler class is a callback for dynamically updating a specified parameter of a
    module based on a provided schedule during training epochs.

    This class allows flexible parameter adjustment during model training by utilizing a defined
    schedule for the parameter. Users can specify the name of the parameter to update, a schedule
    object that dictates the parameter's values at different epochs, and verbosity settings for
    logging parameter updates. The updated values of the parameter are applied to the corresponding
    module when an epoch begins.

    Args:
        parameter_name (str): The name of the parameter to be updated.
        schedule (Schedule): The schedule to apply to the parameter.
        verbose (int): Verbosity mode. >0 -> prints msg

    Example:
        from src.nn_handler.callbacks.training import ParamScheduler
        from src.nn_handler.model_utils.scheduler import LinearSchedule

        # Schedule noise from 0.1 down to 0 over 500 epochs
        noise_schedule = LinearSchedule(start_value=0.1, end_value=0.0, start_epoch=0, end_epoch=500)

        # Add the callback to the handler
        model.add_callback(ParamScheduler(parameter_name='noise', schedule=noise_schedule, verbose=1))

    """
    def __init__(self, parameter_name: str, schedule: Schedule, verbose: int = 0):
        super().__init__()
        self.parameter_name = parameter_name
        self.schedule = schedule
        self.verbose = verbose

    def on_epoch_begin(self, epoch: int, logs=None):
        value = self.schedule.get_value(epoch)
        if hasattr(self.handler.module, self.parameter_name):
            setattr(self.handler.module, self.parameter_name, value)
            msg = f"Epoch {epoch}: set '{self.parameter_name}' to {value:.6f}"
            if self.verbose > 0:
                print(msg)
            if self.handler.logger:
                self.handler.logger.info(msg)


class TerminateOnInvalidMetric(Callback):
    """Stops training when a monitored metric becomes NaN or +/-Inf.

    This callback is useful to fail fast when a run diverges and avoid wasting
    compute time.

    Args:
        monitor (str): Metric name to monitor.
        check_batch_level (bool): Check metric on train/val batch end hooks.
        check_epoch_level (bool): Check metric on epoch end hook.
        verbose (int): Verbosity mode. >0 prints a warning message.
    """

    def __init__(self,
                 monitor: str = 'loss',
                 check_batch_level: bool = True,
                 check_epoch_level: bool = True,
                 verbose: int = 1):
        super().__init__()
        self.monitor = monitor
        self.check_batch_level = check_batch_level
        self.check_epoch_level = check_epoch_level
        self.verbose = verbose
        self.triggered = False
        self.triggered_on = None

    @staticmethod
    def _is_invalid(value: Any) -> bool:
        if value is None:
            return False
        if isinstance(value, torch.Tensor):
            if value.numel() == 0:
                return False
            return not torch.isfinite(value).all().item()
        if isinstance(value, (int, float)):
            return not math.isfinite(float(value))
        return False

    def _check_and_stop(self, logs: Optional[Dict[str, Any]], where: str):
        logs = logs or {}
        current = logs.get(self.monitor)
        if self._is_invalid(current):
            self.triggered = True
            self.triggered_on = where
            if self.handler:
                self.handler._stop_training = True
            msg = (
                f"TerminateOnInvalidMetric: invalid value detected for '{self.monitor}' "
                f"at {where} (value={current}). Stopping training."
            )
            if self.verbose > 0:
                warnings.warn(msg, RuntimeWarning)

    def on_train_begin(self, logs: Optional[Dict[str, Any]] = None):
        self.triggered = False
        self.triggered_on = None

    def on_train_batch_end(self, batch: int, logs: Optional[Dict[str, Any]] = None):
        if self.check_batch_level:
            self._check_and_stop(logs, where=f"train_batch_end[{batch}]")

    def on_val_batch_end(self, batch: int, logs: Optional[Dict[str, Any]] = None):
        if self.check_batch_level:
            self._check_and_stop(logs, where=f"val_batch_end[{batch}]")

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None):
        if self.check_epoch_level:
            self._check_and_stop(logs, where=f"epoch_end[{epoch + 1}]")

    def state_dict(self) -> Dict[str, Any]:
        return {
            'triggered': self.triggered,
            'triggered_on': self.triggered_on,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]):
        self.triggered = state_dict.get('triggered', False)
        self.triggered_on = state_dict.get('triggered_on')


class BestMetricTracker(Callback):
    """Tracks and logs the best value seen for a metric across epochs.

    Args:
        monitor (str): Metric key in epoch logs.
        mode (str): One of {'min', 'max'}.
        min_delta (float): Minimum improvement to qualify as a new best.
    """

    def __init__(self, monitor: str = 'val_loss', mode: str = 'min', min_delta: float = 0.0):
        super().__init__()
        if mode not in {'min', 'max'}:
            raise ValueError("mode must be either 'min' or 'max'")

        self.monitor = monitor
        self.mode = mode
        self.min_delta = float(min_delta)
        self.best_value: Optional[float] = None
        self.best_epoch: Optional[int] = None

    def on_train_begin(self, logs: Optional[Dict[str, Any]] = None):
        self.best_value = None
        self.best_epoch = None

    def _is_improvement(self, current: float) -> bool:
        if self.best_value is None:
            return True
        if self.mode == 'min':
            return current < (self.best_value - self.min_delta)
        return current > (self.best_value + self.min_delta)

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None):
        logs = logs or {}
        current = logs.get(self.monitor)
        if current is None:
            return
        if isinstance(current, torch.Tensor):
            if current.numel() == 0:
                return
            current = current.detach().float().mean().item()
        else:
            current = float(current)

        if not math.isfinite(current):
            return

        if self._is_improvement(current):
            self.best_value = current
            self.best_epoch = epoch + 1

        if self.best_value is not None and self.best_epoch is not None:
            logs[f'best_{self.monitor}'] = self.best_value
            logs[f'best_{self.monitor}_epoch'] = self.best_epoch

    def state_dict(self) -> Dict[str, Any]:
        return {
            'best_value': self.best_value,
            'best_epoch': self.best_epoch,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]):
        self.best_value = state_dict.get('best_value')
        self.best_epoch = state_dict.get('best_epoch')


class MetricThresholdStopping(Callback):
    """Stops training once a monitored metric crosses a target threshold.

    Useful for evaluation-driven stopping criteria, e.g. stopping when
    ``val_accuracy >= 0.99`` or ``val_loss <= 1e-3``.
    """

    def __init__(self, monitor: str, threshold: float, mode: str = 'max', verbose: int = 1):
        super().__init__()
        if mode not in {'min', 'max'}:
            raise ValueError("mode must be either 'min' or 'max'")
        self.monitor = monitor
        self.threshold = float(threshold)
        self.mode = mode
        self.verbose = verbose
        self.reached = False
        self.reached_epoch: Optional[int] = None

    def on_train_begin(self, logs: Optional[Dict[str, Any]] = None):
        self.reached = False
        self.reached_epoch = None

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None):
        logs = logs or {}
        current = logs.get(self.monitor)
        if current is None:
            return
        if isinstance(current, torch.Tensor):
            if current.numel() == 0:
                return
            current = current.detach().float().mean().item()
        else:
            current = float(current)

        if not math.isfinite(current):
            return

        condition = current <= self.threshold if self.mode == 'min' else current >= self.threshold
        if condition:
            self.reached = True
            self.reached_epoch = epoch + 1
            if self.handler:
                self.handler._stop_training = True
            if self.verbose > 0:
                print(
                    f"MetricThresholdStopping: '{self.monitor}' reached {current:.6g} "
                    f"(threshold={self.threshold:.6g}, mode={self.mode}) at epoch {self.reached_epoch}."
                )

    def state_dict(self) -> Dict[str, Any]:
        return {
            'reached': self.reached,
            'reached_epoch': self.reached_epoch,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]):
        self.reached = state_dict.get('reached', False)
        self.reached_epoch = state_dict.get('reached_epoch')
