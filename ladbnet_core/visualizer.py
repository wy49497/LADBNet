
import math
from typing import List, Optional, Sequence, Union

import numpy as np
import torch
from matplotlib.font_manager import FontProperties
from mmengine.visualization import Visualizer



class BaseLocalVisualizer(Visualizer):

    PALETTE = [(220, 20, 60), (119, 11, 32), (0, 0, 142), (0, 0, 230),
               (106, 0, 228), (0, 60, 100), (0, 80, 100), (0, 0, 70),
               (0, 0, 192), (250, 170, 30), (100, 170, 30), (220, 220, 0),
               (175, 116, 175), (250, 0, 30), (165, 42, 42), (255, 77, 255),
               (0, 226, 252), (182, 182, 255), (0, 82, 0), (120, 166, 157),
               (110, 76, 0), (174, 57, 255), (199, 100, 0), (72, 0, 118),
               (255, 179, 240), (0, 125, 92), (209, 0, 151), (188, 208, 182),
               (0, 220, 176), (255, 99, 164), (92, 0, 73), (133, 129, 255),
               (78, 180, 255), (0, 228, 0), (174, 255, 243), (45, 89, 255),
               (134, 134, 103), (145, 148, 174), (255, 208, 186),
               (197, 226, 255), (171, 134, 1), (109, 63, 54), (207, 138, 255),
               (151, 0, 95), (9, 80, 61), (84, 105, 51), (74, 65, 105),
               (166, 196, 102), (208, 195, 210), (255, 109, 65), (0, 143, 149),
               (179, 0, 194), (209, 99, 106), (5, 121, 0), (227, 255, 205),
               (147, 186, 208), (153, 69, 1), (3, 95, 161), (163, 255, 0),
               (119, 0, 170), (0, 182, 199), (0, 165, 120), (183, 130, 88),
               (95, 32, 0), (130, 114, 135), (110, 129, 133), (166, 74, 118),
               (219, 142, 185), (79, 210, 114), (178, 90, 62), (65, 70, 15),
               (127, 167, 115), (59, 105, 106), (142, 108, 45), (196, 172, 0),
               (95, 54, 80), (128, 76, 255), (201, 57, 1), (246, 0, 122),
               (191, 162, 208)]

    def __init__(self,
                 name: str = 'visualizer',
                 font_families: Union[str, List[str]] = 'sans-serif',
                 font_properties: Optional[Union[str, FontProperties]] = None,
                 **kwargs) -> None:
        super().__init__(name=name, **kwargs)
        self.font_families = font_families
        self.font_properties = self._set_font_properties(font_properties)

    def _set_font_properties(self,
                             fp: Optional[Union[str, FontProperties]] = None):
        if fp is None:
            return None
        elif isinstance(fp, str):
            return FontProperties(fname=fp)
        elif isinstance(fp, FontProperties):
            return fp
        else:
            raise ValueError(
                'font_properties argument type should be'
                ' `str` or `matplotlib.font_manager.FontProperties`')

    def get_labels_image(
        self,
        image: np.ndarray,
        labels: Union[np.ndarray, torch.Tensor],
        bboxes: Union[np.ndarray, torch.Tensor],
        colors: Union[str, Sequence[str]] = 'k',
        font_size: Union[int, float] = 10,
        auto_font_size: bool = False,
        font_families: Union[str, List[str]] = 'sans-serif',
        font_properties: Optional[Union[str, FontProperties]] = None
    ) -> np.ndarray:

        if not labels and not bboxes:
            return image
        if colors is not None and isinstance(colors, (list, tuple)):
            size = math.ceil(len(labels) / len(colors))
            colors = (colors * size)[:len(labels)]
        if auto_font_size:
            assert font_size is not None and isinstance(
                font_size, (int, float))
            font_size = (bboxes[:, 2:] - bboxes[:, :2]).min(-1) * font_size
            font_size = font_size.tolist()
        self.set_image(image)
        self.draw_texts(
            labels, (bboxes[:, :2] + bboxes[:, 2:]) / 2,
            vertical_alignments='center',
            horizontal_alignments='center',
            colors='k',
            font_sizes=font_size,
            font_families=font_families,
            font_properties=font_properties)
        return self.get_image()

    def get_polygons_image(self,
                           image: np.ndarray,
                           polygons: Sequence[np.ndarray],
                           colors: Union[str, Sequence[str]] = 'g',
                           filling: bool = False,
                           line_width: Union[int, float] = 0.5,
                           alpha: float = 0.5) -> np.ndarray:

        if colors is not None and isinstance(colors, (list, tuple)):
            size = math.ceil(len(polygons) / len(colors))
            colors = (colors * size)[:len(polygons)]
        self.set_image(image)
        if filling:
            self.draw_polygons(
                polygons,
                face_colors=colors,
                edge_colors=colors,
                line_widths=line_width,
                alpha=alpha)
        else:
            self.draw_polygons(
                polygons,
                edge_colors=colors,
                line_widths=line_width,
                alpha=alpha)
        return self.get_image()

    def get_bboxes_image(self: Visualizer,
                         image: np.ndarray,
                         bboxes: Union[np.ndarray, torch.Tensor],
                         colors: Union[str, Sequence[str]] = 'g',
                         filling: bool = False,
                         line_width: Union[int, float] = 0.5,
                         alpha: float = 0.5) -> np.ndarray:

        if colors is not None and isinstance(colors, (list, tuple)):
            size = math.ceil(len(bboxes) / len(colors))
            colors = (colors * size)[:len(bboxes)]
        self.set_image(image)
        if filling:
            self.draw_bboxes(
                bboxes,
                face_colors=colors,
                edge_colors=colors,
                line_widths=line_width,
                alpha=alpha)
        else:
            self.draw_bboxes(
                bboxes,
                edge_colors=colors,
                line_widths=line_width,
                alpha=alpha)
        return self.get_image()

    def _draw_instances(self) -> np.ndarray:
        raise NotImplementedError

    def _cat_image(self, imgs: Sequence[np.ndarray], axis: int) -> np.ndarray:

        cat_image = list()
        for img in imgs:
            if img is not None:
                cat_image.append(img)
        if len(cat_image):
            return np.concatenate(cat_image, axis=axis)
        else:
            return None

from typing import Dict, List, Optional, Sequence, Tuple, Union

import mmcv
import numpy as np
import torch

from ladbnet_core.structures import TextDetDataSample


class TextDetLocalVisualizer(BaseLocalVisualizer):


    def __init__(self,
                 name: str = 'visualizer',
                 image: Optional[np.ndarray] = None,
                 with_poly: bool = True,
                 with_bbox: bool = False,
                 vis_backends: Optional[Dict] = None,
                 save_dir: Optional[str] = None,
                 gt_color: Union[str, Tuple, List[str], List[Tuple]] = 'g',
                 gt_ignored_color: Union[str, Tuple, List[str],
                                         List[Tuple]] = 'b',
                 pred_color: Union[str, Tuple, List[str], List[Tuple]] = 'r',
                 line_width: Union[int, float] = 2,
                 alpha: float = 0.8) -> None:
        super().__init__(
            name=name,
            image=image,
            vis_backends=vis_backends,
            save_dir=save_dir)
        self.with_poly = with_poly
        self.with_bbox = with_bbox
        self.gt_color = gt_color
        self.gt_ignored_color = gt_ignored_color
        self.pred_color = pred_color
        self.line_width = line_width
        self.alpha = alpha

    def _draw_instances(
        self,
        image: np.ndarray,
        bboxes: Union[np.ndarray, torch.Tensor],
        polygons: Sequence[np.ndarray],
        color: Union[str, Tuple, List[str], List[Tuple]] = 'g',
    ) -> np.ndarray:

        if polygons is not None and self.with_poly:
            polygons = [polygon.reshape(-1, 2) for polygon in polygons]
            image = self.get_polygons_image(
                image, polygons, filling=True, colors=color, alpha=self.alpha)
        if bboxes is not None and self.with_bbox:
            image = self.get_bboxes_image(
                image,
                bboxes,
                colors=color,
                line_width=self.line_width,
                alpha=self.alpha)
        return image

    def add_datasample(self,
                       name: str,
                       image: np.ndarray,
                       data_sample: Optional['TextDetDataSample'] = None,
                       draw_gt: bool = True,
                       draw_pred: bool = True,
                       show: bool = False,
                       wait_time: int = 0,
                       out_file: Optional[str] = None,
                       pred_score_thr: float = 0.3,
                       step: int = 0) -> None:

        cat_images = []
        if data_sample is not None:
            if draw_gt and 'gt_instances' in data_sample:
                gt_instances = data_sample.gt_instances
                gt_img_data = image.copy()
                if gt_instances.get('ignored', None) is not None:
                    ignore_flags = gt_instances.ignored
                    gt_ignored_instances = gt_instances[ignore_flags]
                    gt_ignored_polygons = gt_ignored_instances.get(
                        'polygons', None)
                    gt_ignored_bboxes = gt_ignored_instances.get(
                        'bboxes', None)
                    gt_img_data = self._draw_instances(gt_img_data,
                                                       gt_ignored_bboxes,
                                                       gt_ignored_polygons,
                                                       self.gt_ignored_color)
                    gt_instances = gt_instances[~ignore_flags]
                gt_polygons = gt_instances.get('polygons', None)
                gt_bboxes = gt_instances.get('bboxes', None)
                gt_img_data = self._draw_instances(gt_img_data, gt_bboxes,
                                                   gt_polygons, self.gt_color)
                cat_images.append(gt_img_data)
            if draw_pred and 'pred_instances' in data_sample:
                pred_instances = data_sample.pred_instances
                pred_instances = pred_instances[
                    pred_instances.scores > pred_score_thr].cpu()
                pred_polygons = pred_instances.get('polygons', None)
                pred_bboxes = pred_instances.get('bboxes', None)
                pred_img_data = self._draw_instances(image.copy(), pred_bboxes,
                                                     pred_polygons,
                                                     self.pred_color)
                cat_images.append(pred_img_data)
        cat_images = self._cat_image(cat_images, axis=1)
        if cat_images is None:
            cat_images = image
        if show:
            self.show(cat_images, win_name=name, wait_time=wait_time)
        else:
            self.add_image(name, cat_images, step)

        if out_file is not None:
            mmcv.imwrite(cat_images[..., ::-1], out_file)

        self.set_image(cat_images)
        return self.get_image()



__all__ = ['BaseLocalVisualizer', 'TextDetLocalVisualizer']
