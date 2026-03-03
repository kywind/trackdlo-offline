import os
import cv2
import torch
import numpy as np
from pathlib import Path

try:
    import supervision as sv
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    from sam2.build_sam import build_sam2, build_sam2_video_predictor
    from sam2.sam2_image_predictor import SAM2ImagePredictor
except ImportError as e:
    raise ImportError(
        "Segmentation requires sam2 and GroundingDINO. "
        "Install with:\n"
        "  pip install -e /path/to/sam2\n"
        "  pip install -e /path/to/GroundingDINO"
    ) from e


def depth2fgpcd(depth, intrinsic_matrix):
    H, W = depth.shape
    x, y = np.meshgrid(np.arange(W), np.arange(H))
    x = x.reshape(-1)
    y = y.reshape(-1)
    depth = depth.reshape(-1)
    points = np.stack([x, y, np.ones_like(x)], axis=1)
    points = points * depth[:, None]
    points = points @ np.linalg.inv(intrinsic_matrix).T
    return points


def get_mask_raw(depth, intr, extr, bbox, depth_threshold=[0, 2]):
    points = depth2fgpcd(depth, intr).reshape(-1, 3)
    mask = np.logical_and((depth > depth_threshold[0]), (depth < depth_threshold[1]))  # (H, W)

    points = (np.linalg.inv(extr) @ np.concatenate([points, np.ones((points.shape[0], 1)).astype(np.float32)], axis=1).T).T[:, :3]  # (N, 3)
    mask_bbox = np.logical_and(
        np.logical_and(points[:, 0] > bbox[0][0], points[:, 0] < bbox[0][1]),
        np.logical_and(points[:, 1] > bbox[1][0], points[:, 1] < bbox[1][1])
    )  # does not include z axis
    mask_bbox = mask_bbox.reshape(depth.shape[0], depth.shape[1])
    mask = np.logical_and(mask, mask_bbox)
    return mask


def sample_points_from_masks(masks, num_points):
    """
    sample points from masks and return its absolute coordinates

    Args:
        masks: np.array with shape (n, h, w)
        num_points: int

    Returns:
        points: np.array with shape (n, points, 2)
    """
    n, h, w = masks.shape
    points = []

    for i in range(n):
        # find the valid mask points
        indices = np.argwhere(masks[i] == 1)  
        # the output format of np.argwhere is (y, x) and the shape is (num_points, 2)
        # we should convert it to (x, y)
        indices = indices[:, ::-1]  # (num_points, [y x]) to (num_points, [x y])
        
        # import pdb; pdb.set_trace()
        if len(indices) == 0:
            # if there are no valid points, append an empty array
            points.append(np.array([]))
            continue
        
        # resampling if there's not enough points
        if len(indices) < num_points:
            sampled_indices = np.random.choice(len(indices), num_points, replace=True)
        else:
            sampled_indices = np.random.choice(len(indices), num_points, replace=False)
        
        sampled_points = indices[sampled_indices]
        points.append(sampled_points)

    # convert to np.array
    points = np.array(points, dtype=np.float32)
    return points


class SegmentationModel:

    def __init__(self, 
            sam2_model_cfg="configs/sam2.1/sam2.1_hiera_l.yaml", 
            sam2_checkpoint="sam2.1_hiera_large.pt",
            grounding_dino_model_id="IDEA-Research/grounding-dino-tiny",
        ):
        image_predictor = SAM2ImagePredictor(build_sam2(sam2_model_cfg, sam2_checkpoint))
        video_predictor = build_sam2_video_predictor(sam2_model_cfg, sam2_checkpoint)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        processor = AutoProcessor.from_pretrained(grounding_dino_model_id)
        grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained(grounding_dino_model_id).to(device)

        self.image_predictor = image_predictor
        self.video_predictor = video_predictor
        self.grounding_model = grounding_model
        self.processor = processor
        self.device = device

    def segment(self, image, depth=None, intr=None, extr=None, bbox=None, text_prompts=None):

        inputs = self.processor(images=image, text=text_prompts, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.grounding_model(**inputs)

        results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=0.25,
            text_threshold=0.3,
            target_sizes=[image.size[::-1]]
        )
        input_boxes = results[0]["boxes"].cpu().numpy()
        objects = results[0]["labels"]

        if len(objects) == 0:
            print('No objects detected.')
            import ipdb; ipdb.set_trace()

        elif len(objects) > 1:
            print('Multiple objects detected. Number of objects:', len(objects))
            objects_masked = []
            input_boxes_masked = []

            mask = get_mask_raw(depth, intr, extr, bbox)
            
            for i, obj in enumerate(objects):
                if obj == '':
                    continue
                box = input_boxes[i].astype(int)
                mask_box = mask[box[1]:box[3], box[0]:box[2]]
                if mask_box.sum() > 0: # and not (mask_box.shape[0] > 200 and mask_box.shape[1] > 300):
                    objects_masked.append(obj)
                    input_boxes_masked.append(box)
            
            objects = objects_masked
            input_boxes = input_boxes_masked
            
            if len(objects) == 0:
                import ipdb; ipdb.set_trace()
            elif len(objects) > 1:
                print('After masking, multiple objects detected:', len(objects))

        else:
            print('Single object detected:', objects)
        
        input_boxes = np.array(input_boxes)

        self.image_predictor.set_image(np.array(image.convert("RGB")))
        masks, scores, logits = self.image_predictor.predict(
            point_coords=None,
            point_labels=None,
            box=input_boxes,
            multimask_output=False,
        )
        if masks.ndim == 3:
            masks = masks[None]
            scores = scores[None]
            logits = logits[None]
        elif masks.ndim == 4:
            print('masks.ndim == 4, taking the first one.')
            masks = masks[0:1]
            scores = scores[0:1]
            logits = logits[0:1]
            objects = objects[0:1]
            input_boxes = input_boxes[0:1]
            # import ipdb; ipdb.set_trace()

        # cv2.imshow('mask', mask)
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()
        return masks, objects, input_boxes

    def segment_video(self, masks, objects, input_boxes, save_dir_video, rgb_paths, save_dir_mask, save_dir_mask_vis):
        ann_frame_idx = 0

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            PROMPT_TYPE_FOR_VIDEO = "box"
            inference_state = self.video_predictor.init_state(video_path=str(save_dir_video))

            if PROMPT_TYPE_FOR_VIDEO == "point":
                # sample the positive points from mask for each objects
                all_sample_points = sample_points_from_masks(masks=masks, num_points=10)

                for object_id, (label, points) in enumerate(zip(objects, all_sample_points), start=1):
                    labels = np.ones((points.shape[0]), dtype=np.int32)
                    _, out_obj_ids, out_mask_logits = self.video_predictor.add_new_points_or_box(
                        inference_state=inference_state,
                        frame_idx=ann_frame_idx,
                        obj_id=object_id,
                        points=points,
                        labels=labels,
                    )
            # Using box prompt
            elif PROMPT_TYPE_FOR_VIDEO == "box":
                for object_id, (label, box) in enumerate(zip(objects, input_boxes), start=1):
                    _, out_obj_ids, out_mask_logits = self.video_predictor.add_new_points_or_box(
                        inference_state=inference_state,
                        frame_idx=ann_frame_idx,
                        obj_id=object_id,
                        box=box,
                    )
            # Using mask prompt is a more straightforward way
            elif PROMPT_TYPE_FOR_VIDEO == "mask":
                for object_id, (label, mask) in enumerate(zip(objects, masks), start=1):
                    labels = np.ones((1), dtype=np.int32)
                    _, out_obj_ids, out_mask_logits = self.video_predictor.add_new_mask(
                        inference_state=inference_state,
                        frame_idx=ann_frame_idx,
                        obj_id=object_id,
                        mask=mask
                    )
            else:
                raise NotImplementedError("SAM 2 video predictor only support point/box/mask prompts")
            
            video_segments = {}  # video_segments contains the per-frame segmentation results
            for out_frame_idx, out_obj_ids, out_mask_logits in self.video_predictor.propagate_in_video(inference_state):
                video_segments[out_frame_idx] = {
                    out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
                    for i, out_obj_id in enumerate(out_obj_ids)
                }
            
            del inference_state
            torch.cuda.empty_cache()
            
            ID_TO_OBJECTS = {i: obj for i, obj in enumerate(objects, start=1)}

            # dir to save intermediate results
            os.makedirs(save_dir_mask, exist_ok=True)
            os.makedirs(save_dir_mask_vis, exist_ok=True)

            for idx, (frame_idx, segments) in enumerate(video_segments.items()):
                if idx != frame_idx:
                    import ipdb; ipdb.set_trace()
                # try:
                img = cv2.imread(os.path.join(rgb_paths[frame_idx]))
                # except:
                #     import ipdb; ipdb.set_trace()
                
                object_ids = list(segments.keys())
                masks = list(segments.values())
                masks = np.concatenate(masks, axis=0)

                if masks.shape[0] > 1:
                    print(f"Multiple masks detected in frame {frame_idx}: {masks.shape[0]}")
                    masks_save = np.logical_or.reduce(masks, axis=0, keepdims=True)
                else:
                    masks_save = masks
                cv2.imwrite(save_dir_mask / f"{frame_idx:06d}.png", masks_save[0] * 255)

                vis = True
                if vis:
                    detections = sv.Detections(
                        xyxy=sv.mask_to_xyxy(masks),  # (n, 4)
                        mask=masks, # (n, h, w)
                        class_id=np.array(object_ids, dtype=np.int32),
                    )
                    box_annotator = sv.BoxAnnotator()
                    annotated_frame = box_annotator.annotate(scene=img.copy(), detections=detections)
                    label_annotator = sv.LabelAnnotator()
                    annotated_frame = label_annotator.annotate(annotated_frame, detections=detections, labels=[ID_TO_OBJECTS[i] for i in object_ids])
                    mask_annotator = sv.MaskAnnotator()
                    annotated_frame = mask_annotator.annotate(scene=annotated_frame, detections=detections)
                    cv2.imwrite(save_dir_mask_vis / f"{frame_idx:06d}.jpg", annotated_frame)