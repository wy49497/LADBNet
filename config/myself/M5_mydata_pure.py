from torch.optim import AdamW

from mmcv.transforms import Pad
from mmengine.dataset import DefaultSampler
from mmengine.hooks import (CheckpointHook, DistSamplerSeedHook, IterTimerHook,
                            LoggerHook, ParamSchedulerHook)
from mmengine.optim import OptimWrapper
from mmengine.optim.scheduler import LinearLR, PolyLR
from mmengine.runner import EpochBasedTrainLoop, TestLoop, ValLoop
from mmengine.visualization import LocalVisBackend

from ladbnet_core.dataset import OCRDataset
from ladbnet_core.transforms import PackTextDetInputs
from ladbnet_core.transforms import LoadImageFromFile, LoadOCRAnnotations
from ladbnet_core.transforms import FixInvalidPolygon, Resize
from ladbnet_core.transforms import ImgAugWrapper
from ladbnet_core.metrics import HmeanIOUMetric
from ladbnet_core.modeling import TextDetDataPreprocessor
from ladbnet_core.modeling import DBHead
from ladbnet_core.modeling import DBModuleLoss
from ladbnet_core.losses import (MaskedBalancedBCEWithLogitsLoss,
                                      MaskedDiceLoss, MaskedSmoothL1Loss)
from ladbnet_core.modeling import DBPostprocessor
from ladbnet_core.visualizer import TextDetLocalVisualizer

from project.dbnetpp_lite import DBNetConsistency, LiteFPN, MobileNetV4Timm



vis_backends = [dict(type=LocalVisBackend)]
visualizer = dict(
    type=TextDetLocalVisualizer,
    vis_backends=vis_backends,
    name='visualizer'
)



env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method='spawn', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'),
)

randomness = dict(seed=0)
log_level = 'INFO'
load_from = None
resume = False



default_hooks = dict(
    timer=dict(type=IterTimerHook),
    logger=dict(type=LoggerHook, interval=50),
    param_scheduler=dict(type=ParamSchedulerHook),
    checkpoint=dict(
        type=CheckpointHook,
        interval=1,
        save_best='mydata/hmean',
        rule='greater'
    ),
    sampler_seed=dict(type=DistSamplerSeedHook),
)



data_root = 'data/'
train_ann = 'annotations/train.json'
val_ann = 'annotations/val.json'
test_ann = 'annotations/test.json'



train_pipeline = [
    dict(type=LoadImageFromFile, color_type='color_ignore_orientation'),
    dict(
        type=LoadOCRAnnotations,
        with_polygon=True,
        with_bbox=True,
        with_label=True
    ),
    dict(
        type=ImgAugWrapper,
        fix_poly_trans=dict(type=FixInvalidPolygon),
        args=[
            ['Fliplr', 0.5],
            dict(cls='Affine', rotate=[-5, 5]),
            dict(cls='LinearContrast', alpha=(0.8, 1.25)),
            dict(cls='GaussianBlur', sigma=(0.0, 0.8)),
            ['Resize', [0.9, 1.2]],
        ]
    ),
    dict(type=Resize, scale=(2048, 2048), keep_ratio=True),
    dict(type=Pad, size=(2048, 2048)),
    dict(
        type=PackTextDetInputs,
        meta_keys=('img_path', 'ori_shape', 'img_shape', 'scale_factor',
                   'instances')
    ),
]

test_pipeline = [
    dict(type=LoadImageFromFile, color_type='color_ignore_orientation'),
    dict(type=Resize, scale=(2048, 2048), keep_ratio=True),
    dict(
        type=LoadOCRAnnotations,
        with_polygon=True,
        with_bbox=True,
        with_label=True
    ),
    dict(
        type=PackTextDetInputs,
        meta_keys=('img_path', 'ori_shape', 'img_shape', 'scale_factor',
                   'instances')
    ),
]



train_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type=DefaultSampler, shuffle=True),
    dataset=dict(
        type=OCRDataset,
        data_root=data_root,
        ann_file=train_ann,
        data_prefix=dict(img_path=''),
        pipeline=train_pipeline,
        filter_cfg=dict(filter_empty_gt=True, min_size=8),
    )
)

val_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type=DefaultSampler, shuffle=False),
    dataset=dict(
        type=OCRDataset,
        data_root=data_root,
        ann_file=val_ann,
        data_prefix=dict(img_path=''),
        pipeline=test_pipeline,
        test_mode=True,
    )
)

test_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type=DefaultSampler, shuffle=False),
    dataset=dict(
        type=OCRDataset,
        data_root=data_root,
        ann_file=test_ann,
        data_prefix=dict(img_path=''),
        pipeline=test_pipeline,
        test_mode=True,
    )
)



val_evaluator = dict(type=HmeanIOUMetric, prefix='mydata')
test_evaluator = val_evaluator



train_cfg = dict(type=EpochBasedTrainLoop, max_epochs=300, val_interval=1)
val_cfg = dict(type=ValLoop)
test_cfg = dict(type=TestLoop)



optim_wrapper = dict(
    type=OptimWrapper,
    optimizer=dict(type=AdamW, lr=1e-4, weight_decay=5e-3),
    paramwise_cfg=dict(custom_keys={'backbone': dict(lr_mult=0.8)}),
    clip_grad=dict(max_norm=10, norm_type=2),
)

param_scheduler = [
    dict(type=LinearLR, start_factor=0.001, by_epoch=True, begin=0, end=2),
    dict(type=PolyLR, power=0.9, eta_min=1e-7, by_epoch=True, begin=2, end=60),
]



model = dict(
    type=DBNetConsistency,

    consistency_weight=0.10,
    consistency_mode='prob',
    consistency_loss='l1',
    detach_teacher=True,

    consistency_mask_thr=0.20,
    consistency_fg_weight=3.0,
    consistency_bg_weight=0.3,
    consistency_use_prob_sigmoid=True,

    consistency_warmup_iters=0,
    consistency_ramp_iters=0,

    aug_blur_prob=0.6,
    aug_noise_prob=0.1,
    aug_contrast_prob=0.4,
    aug_specular_prob=0.5,
    aug_jpeg_prob=0.05,

    specular_strength=(0.25, 0.55),
    blur_sigma=(0.5, 1.8),
    noise_std=(0.0, 0.02),
    contrast_scale=(0.7, 1.4),
    jpeg_quality=(45, 90),

    img_mean=(123.675, 116.28, 103.53),
    img_std=(58.395, 57.12, 57.375),
    input_is_normalized=True,

    data_preprocessor=dict(
        type=TextDetDataPreprocessor,
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        pad_size_divisor=32,
    ),

    backbone=dict(
        type=MobileNetV4Timm,
        model_name='mobilenetv4_conv_small',
        out_indices=(1, 2, 3, 4),
        pretrained=True,
        frozen_stages=-1,
        norm_eval=False,
    ),

    neck=dict(
        type=LiteFPN,
        in_channels=[32, 64, 96, 960],
        out_channels=128,
        num_outs=4,
        fuse_type='concat',
        align_levels='all',
        attn_type='eca',
        attn_pos='out',
        attn_levels='p3_only',
        add_extra_convs=False,
    ),

    det_head=dict(
        type=DBHead,
        in_channels=128,
        module_loss=dict(
            type=DBModuleLoss,
            loss_prob=dict(type=MaskedBalancedBCEWithLogitsLoss),
            loss_thr=dict(type=MaskedSmoothL1Loss, beta=0),
            loss_db=dict(type=MaskedDiceLoss),
        ),
        postprocessor=dict(
            type=DBPostprocessor,
            text_repr_type='quad',
            mask_thr=0.12,
            min_text_score=0.12,
            min_text_width=2,
            unclip_ratio=2.2,
            epsilon_ratio=0.002,
            max_candidates=10000,
        )
    ),
)

work_dir = 'work_dirs/M5_mydata_pure'
