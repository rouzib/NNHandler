from .base import Callback
from .saving import ModelCheckpoint
from .monitor import LearningRateMonitor, TensorBoardLogger, EpochTimer, WandbLogger, ParameterNormMonitor
from .training import EarlyStopping, ParamScheduler, TerminateOnInvalidMetric, BestMetricTracker, MetricThresholdStopping
from .utils import SimpleGarbageCollector, CudaGarbageCollector
from .visualisation import BasePredictionVisualizer, ImagePredictionVisualizer

__all__ = ['Callback', 'ModelCheckpoint', 'LearningRateMonitor', 'TensorBoardLogger', 'EpochTimer', 'WandbLogger',
           'ParameterNormMonitor',
           'EarlyStopping', 'ParamScheduler', 'TerminateOnInvalidMetric', 'BestMetricTracker',
           'MetricThresholdStopping',
           'SimpleGarbageCollector', 'CudaGarbageCollector', 'BasePredictionVisualizer', 'ImagePredictionVisualizer']

str_to_callback = {'ModelCheckpoint': ModelCheckpoint,
                   'LearningRateMonitor': LearningRateMonitor,
                   'TensorBoardLogger': TensorBoardLogger,
                   'EpochTimer': EpochTimer,
                   'WandbLogger': WandbLogger,
                   'ParameterNormMonitor': ParameterNormMonitor,
                   'EarlyStopping': EarlyStopping,
                   'ParamScheduler': ParamScheduler,
                   'TerminateOnInvalidMetric': TerminateOnInvalidMetric,
                   'BestMetricTracker': BestMetricTracker,
                   'MetricThresholdStopping': MetricThresholdStopping,
                   'SimpleGarbageCollector': SimpleGarbageCollector,
                   'CudaGarbageCollector': CudaGarbageCollector,
                   'BasePredictionVisualizer': BasePredictionVisualizer,
                   'ImagePredictionVisualizer': ImagePredictionVisualizer}
