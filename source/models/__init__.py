from .model_deeplab_v3_plus import ModelDeepLabV3Plus
from .model_deeplab_v3_plus_multitask import ModelDeepLabV3PlusMultiTask
from .model_adaptive_depth import ModelAdaptiveDepth
from .model_deeplab_v3_plus_multitask_selfattention import ModelDeepLabV3PlusMultiTask_Selfattention
from .model_deeplab_v3_plus_multitask_skip import ModelDeepLabV3PlusMultiTaskSKIP
from .model_deeplab_v3_plus_multitask_selfsem import ModelDeepLabV3PlusMultiTask_Selfsem

__all__ = [
    'ModelDeepLabV3PlusMultiTask_Selfsem',
    'ModelDeepLabV3PlusMultiTask_Selfattention',
    'ModelDeepLabV3PlusMultiTaskSKIP',
    'ModelDeepLabV3Plus',
    'ModelDeepLabV3PlusMultiTask',
    'ModelAdaptiveDepth'
]