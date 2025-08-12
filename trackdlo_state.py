from typing import Dict, Any, List, Optional
from trackdlo_tracker import Tracker
import numpy as np

from segmentation import SegmentationModel  # Assuming this is the correct import path for the segmentation model


class TrackerState:
    """
    Stores everything that survives across successive calls, just like the
    global/static variables in the C++ original.
    """
    def __init__(self, params: Dict[str, Any]):
        # --- raw parameters (copied from TrackerNode.__init__) -------------
        self.params = params
        self.visibility_threshold = params["visibility_threshold"]
        self.dlo_pixel_width = params["dlo_pixel_width"]
        self.downsample_leaf = params["downsample_leaf_size"]
        self.k_vis = params["k_vis"]
        self.d_vis = params["d_vis"]
        self.num_of_nodes = params["num_of_nodes"]

        self.init_nodes: np.ndarray = np.empty((0, 3), dtype=float)       # (N, 3) world
        self.proj_matrix: np.ndarray = np.empty((3, 3), dtype=float)      # 3 × 3
        self.w2c: np.ndarray = np.empty((4, 4), dtype=float)
        # self.occlusion_mask: Optional[np.ndarray] = None   # colour mask

        self.tracker: Tracker
        self.Y: np.ndarray = np.empty((0, 3), dtype=float)                # node positions
        self.geodesic_node_coord: List[float] = []

        # perception-related
        self.segmentation_model: Optional[SegmentationModel] = None
        self.extr: np.ndarray = np.empty((4, 4), dtype=float)  # 4 × 4
        self.bbox: np.ndarray = np.empty((3, 2), dtype=float)  # (3, 2) bbox in world coordinates
        self.text_prompts: str = ""  # text prompts for segmentation
