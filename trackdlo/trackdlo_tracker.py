# tracker.py
# -----------------------------------------------------------------------------#
# Pure-Python translation of trackdlo / Track-DLO                             #
# -----------------------------------------------------------------------------#

from __future__ import annotations
import numpy as np
from typing import List, Sequence, Tuple, Dict, Any


# -----------------------------------------------------------------------------#
# Small helpers (C++ utils.h equivalents)                                      #
# -----------------------------------------------------------------------------#


def pt2pt_dis(p: np.ndarray, q: np.ndarray) -> float:
    """Euclidean distance between two 3-D row-vectors."""
    return float(np.linalg.norm(p - q))


def pt2pt_dis_sq(p: np.ndarray, q: np.ndarray) -> float:
    """Squared Euclidean distance between two 3-D row-vectors."""
    return float(np.sum((p - q) ** 2))


def line_sphere_intersection(p1: np.ndarray,
                             p2: np.ndarray,
                             centre: np.ndarray,
                             radius: float) -> List[np.ndarray]:
    """
    Intersections (0, 1 or 2) between the *segment* p1-p2 and a sphere.
    Each point is returned as a 1×3 ndarray.
    """
    p1, p2, centre = p1.ravel(), p2.ravel(), centre.ravel()
    d = p2 - p1
    f = p1 - centre

    a = np.dot(d, d)
    b = 2 * np.dot(f, d)
    c = np.dot(f, f) - radius ** 2

    disc = b ** 2 - 4 * a * c
    if disc < 0:
        return []

    disc_sqrt = np.sqrt(disc)
    t1 = (-b - disc_sqrt) / (2 * a)
    t2 = (-b + disc_sqrt) / (2 * a)

    pts = []
    if 0 <= t1 <= 1:
        pts.append((p1 + t1 * d).reshape(1, 3))
    if 0 <= t2 <= 1 and not np.isclose(t1, t2):
        pts.append((p1 + t2 * d).reshape(1, 3))
    return pts


# -----------------------------------------------------------------------------#
# Main class                                                                   #
# -----------------------------------------------------------------------------#
class Tracker:
    """
    One-to-one port of your C++ `trackdlo` class.
    All matrices are NumPy ndarrays with `shape == (N, 3)` where appropriate.
    """

    # ------ construction -------------------------------------------------- #
    def __init__(self,
                 num_nodes: int,
                 visibility_threshold: float = 0.02,
                 beta: float = 5.0,
                 lmbda: float = 1.0,
                 alpha: float = 0.0,
                 k_vis: float = 0.0,
                 mu: float = 0.05,
                 max_iter: int = 50,
                 tol: float = 1e-5,
                 beta_pre_proc: float = 3.0,
                 lambda_pre_proc: float = 1.0,
                 lle_weight: float = 1.0):
        self.Y = np.zeros((num_nodes, 3), dtype=np.float64)          # tracked nodes
        self.guide_nodes = self.Y.copy()                             # visible nodes
        self.sigma2 = 0.0
        self.beta = beta
        self.beta_pre_proc = beta_pre_proc
        self.lmbda = lmbda
        self.lambda_pre_proc = lambda_pre_proc
        self.alpha = alpha
        self.lle_weight = lle_weight
        self.k_vis = k_vis
        self.mu = mu
        self.max_iter = max_iter
        self.tol = tol
        self.geodesic_coord: List[float] = []
        self.correspondence_priors: List[np.ndarray] = []
        self.visibility_threshold = visibility_threshold

    # ------ trivial getters / setters ------------------------------------ #
    def get_sigma2(self) -> float:
        return self.sigma2

    def set_sigma2(self, s: float) -> None:
        self.sigma2 = s

    def get_tracking_result(self) -> np.ndarray:
        return self.Y

    def get_guide_nodes(self) -> np.ndarray:
        return self.guide_nodes

    def get_correspondence_pairs(self) -> List[np.ndarray]:
        return self.correspondence_priors

    def initialize_nodes(self, Y_init: np.ndarray) -> None:
        self.Y = Y_init.copy()
        self.guide_nodes = Y_init.copy()

    def initialize_geodesic_coord(self, g: Sequence[float]) -> None:
        self.geodesic_coord = list(g)

    # --------------------------------------------------------------------- #
    # Internal helpers                                                     #
    # --------------------------------------------------------------------- #
    @staticmethod
    def _nearest_indices(k: int, M: int, idx: int) -> List[int]:
        """Return up to 2k nearest indices around idx (exclude idx)."""
        low = max(idx - k, 0)
        high = min(idx + k, M - 1)
        return [i for i in range(low, high + 1) if i != idx]

    @staticmethod
    def _calc_LLE_weights(k: int, X: np.ndarray) -> np.ndarray:
        """Direct port of calc_LLE_weights (k nearest neighbours each side)."""
        M = X.shape[0]
        W = np.zeros((M, M))
        half_k = k // 2

        for i in range(M):
            idxs = Tracker._nearest_indices(half_k, M, i)
            Xi = X[idxs, :]
            xi = X[i: i + 1, :]                 # 1×3

            comp = xi.repeat(Xi.shape[0], 0) - Xi
            Gi = comp @ comp.T                  # (k, k)

            # regularise if needed
            if abs(np.linalg.det(Gi)) < 1e-12:
                Gi += np.eye(Gi.shape[0]) * 1e-5

            Gi_inv = np.linalg.inv(Gi)
            ones = np.ones((Gi.shape[0], 1))
            wi = Gi_inv @ ones / (ones.T @ Gi_inv @ ones)
            W[i, idxs] = wi.ravel()
        return W

    # --------------------------------------------------------------------- #
    #   CPD-LLE registration (verbatim port)                                #
    # --------------------------------------------------------------------- #
    def _cpd_lle(self,
                 X_orig: np.ndarray,
                 Y: np.ndarray,
                 sigma2: float,
                 beta: float,
                 lmbda: float,
                 lle_weight: float,
                 mu: float,
                 max_iter: int,
                 tol: float,
                 include_lle: bool,
                 correspondence_priors: List[np.ndarray],
                 alpha: float,
                 visible_nodes: List[int],
                 k_vis: float,
                 visibility_threshold: float) -> Tuple[np.ndarray, float, bool]:

        # ------ prune X ------------------------------------------------ #
        keep = []
        for i, x in enumerate(X_orig):
            if np.min(np.linalg.norm(Y - x, axis=1)) < 0.1:
                keep.append(i)
        X = X_orig[keep, :]
        if X.size == 0:
            return Y, sigma2, False

        M, N, D = Y.shape[0], X.shape[0], 3
        Y0 = Y.copy()

        # -- arc-length coordinates from Y0 (used for G kernel and geodesic P) #
        dists = np.insert(np.cumsum(np.linalg.norm(np.diff(Y0, axis=0), axis=1)),
                          0, 0.0)   # (M,)

        # -- precompute geodesic kernel G ------------------------------- #
        D_geo = np.abs(dists[:, None] - dists[None, :])
        G = np.exp(-np.sqrt(2) * D_geo / beta) * (2 * D_geo + np.sqrt(2) * beta)
        G *= 1 / (4 * beta ** 2)

        # -- LLE matrix -------------------------------------------------- #
        L = self._calc_LLE_weights(6, Y0)
        H = (np.eye(M) - L).T @ (np.eye(M) - L)

        # -- correspondence priors matrix J ----------------------------- #
        J = np.zeros((M, M))
        Y_ext = Y0.copy()

        for mat in correspondence_priors:
            idx = int(mat[0, 0])
            J[idx, idx] = 1.0
            Y_ext[idx, :] = mat[0, 1:4]

        # -- initialise sigma2 from Y0 ---------------------------------- #
        if sigma2 == 0:
            diff_init = np.linalg.norm(Y0[:, None, :] - X[None, :, :], axis=2) ** 2
            sigma2 = diff_init.sum() / (D * M * N)

        # -------- EM loop ---------------------------------------------- #
        converged = False
        for it in range(max_iter):

            # -- node-to-point Euclidean distances ----------------------- #
            node_to_x = np.linalg.norm(Y[:, None, :] - X[None, :, :], axis=2)  # M×N
            diff_xy   = node_to_x ** 2                                           # M×N

            # shortest distance from each node to any point in X
            shortest_node_pt = node_to_x.min(axis=1)   # (M,)
            # clamp: nodes within visibility_threshold treated as fully visible (dist=0)
            clamped_dist = np.where(shortest_node_pt <= visibility_threshold,
                                    0.0, shortest_node_pt)

            # -- initial Euclidean P (only used to locate max_p_nodes) -- #
            P_euc = np.exp(-0.5 * diff_xy / sigma2)
            c = (2 * np.pi * sigma2) ** (D / 2) * mu / (1 - mu) * M / N
            P_euc /= (P_euc.sum(axis=0, keepdims=True) + c)

            # for each point in X, the node with highest responsibility
            max_p_nodes = P_euc.argmax(axis=0)   # (N,)

            # next-nearest neighbour of max_p_node (one of the two adjacent nodes)
            cand1 = np.where(max_p_nodes > 0,     max_p_nodes - 1, 2)
            cand2 = np.where(max_p_nodes < M - 1, max_p_nodes + 1, M - 3)
            dist_cand1 = node_to_x[cand1, np.arange(N)]
            dist_cand2 = node_to_x[cand2, np.arange(N)]
            next_max_p_nodes = np.where(dist_cand1 < dist_cand2, cand1, cand2)  # (N,)

            # -- build geodesic squared-distance matrix ------------------ #
            lo = np.minimum(max_p_nodes, next_max_p_nodes)   # (N,)
            hi = np.maximum(max_p_nodes, next_max_p_nodes)   # (N,)

            dist_lo = node_to_x[lo, np.arange(N)]   # Euclidean dist from lo-node to X[i]
            dist_hi = node_to_x[hi, np.arange(N)]   # Euclidean dist from hi-node to X[i]

            j_idx      = np.arange(M)[:, None]           # M×1
            left_mask  = j_idx < lo[None, :]              # M×N  (j < lo)
            right_mask = j_idx > hi[None, :]              # M×N  (j > hi)
            ref_mask   = (j_idx == lo[None, :]) | (j_idx == hi[None, :])  # M×N (j == lo or hi)
            # nodes strictly between lo and hi: left as 0 (P=1) matching C++ MatrixXd::Zero init
            # nodes at lo or hi: Euclidean² (reference nodes)

            # geodesic: arc-distance to the reference node + Euclidean dist to X[i]
            geo_sq_left  = (np.abs(dists[:, None] - dists[lo][None, :]) + dist_lo[None, :]) ** 2
            geo_sq_right = (np.abs(dists[:, None] - dists[hi][None, :]) + dist_hi[None, :]) ** 2

            pts_dis_sq_geodesic = (left_mask  * geo_sq_left  +
                                   right_mask * geo_sq_right +
                                   ref_mask   * diff_xy)
            # nodes strictly between lo and hi remain 0 (consistent with C++ MatrixXd::Zero)

            # geodesic P (not yet normalised)
            P = np.exp(-0.5 * pts_dis_sq_geodesic / sigma2)

            # -- visibility weighting (only when partially occluded) ----- #
            # C++: condition is visible_nodes.size() != Y.rows() && !empty && k_vis != 0
            if len(visible_nodes) != M and len(visible_nodes) > 0 and k_vis != 0:
                # visible nodes get clamped_dist=0 → P_vis=1.0 (full weight)
                # occluded nodes get P_vis < 1.0 (penalised)
                P_vis = np.exp(-k_vis * clamped_dist)   # (M,)
                P_vis /= P_vis.sum()                    # normalise as in C++
                P *= P_vis[:, None]
                c_vis = (2 * np.pi * sigma2) ** (D / 2) * mu / (1 - mu) / N
                P /= (P.sum(axis=0, keepdims=True) + c_vis)
            else:
                P /= (P.sum(axis=0, keepdims=True) + c)

            # M-step ------------------------------------------------- #
            Pt1 = P.sum(axis=1)[:, None]          # M×1
            P1  = P.sum(axis=0)[None, :]          # 1×N
            Np  = Pt1.sum()
            PX  = P @ X

            if include_lle:
                A = Pt1 * G + lmbda * sigma2 * np.eye(M) + \
                    sigma2 * lle_weight * H @ G + alpha * J @ G
                B = PX - Pt1 * Y0 - sigma2 * lle_weight * H @ Y0 + \
                    alpha * (Y_ext - Y0)
            else:
                A = Pt1 * G + lmbda * sigma2 * np.eye(M) + alpha * J @ G
                B = PX - Pt1 * Y0 + alpha * (Y_ext - Y0)

            # Solve AW = B  (least-squares if singular) -------------- #
            W = np.linalg.lstsq(A, B, rcond=None)[0]
            T = Y0 + G @ W

            trXtdPt1X = np.trace(X.T @ np.diagflat(P1) @ X)
            trPXtT    = np.trace(PX.T @ T)
            trTtdP1T  = np.trace(T.T @ np.diagflat(Pt1) @ T)
            sigma2_new = (trXtdPt1X - 2 * trPXtT + trTtdP1T) / (Np * D)

            # convergence check ----------------------------------- #
            if np.mean(np.linalg.norm(Y - T, axis=1)) < tol:
                Y, sigma2 = T, sigma2_new
                converged = True
                break

            Y, sigma2 = T, sigma2_new

        return Y, sigma2, converged

    # --------------------------------------------------------------------- #
    #   traverse_* helpers  (ports 1-for-1)                                 #
    # --------------------------------------------------------------------- #
    def _traverse_geodesic(self,
                           guide_nodes: np.ndarray,
                           visible_nodes: List[int],
                           alignment: int) -> List[np.ndarray]:
        """Exact port of C++ traverse_geodesic (head/tail alignment)."""
        g = self.geodesic_coord
        N = len(guide_nodes)
        nodes = visible_nodes
        pairs: List[np.ndarray] = []

        if N == 1:
            node_pair = np.array([[nodes[0], *guide_nodes[0]]])
            return [node_pair]

        if alignment == 0:                      # align head
            node_pair = np.array([[nodes[0], *guide_nodes[0]]])
            pairs.append(node_pair)
            g_dist_tot = seg_tot = 0.0
            guide_it = seg_it = last_seg = 0
            while (guide_it + 1 < N and seg_it + 1 < len(g)
                   and nodes[guide_it + 1] - nodes[guide_it] == 1):
                g_dist_tot += pt2pt_dis(guide_nodes[guide_it],
                                        guide_nodes[guide_it + 1])
                while g_dist_tot > seg_tot and seg_it + 1 < len(g):
                    seg_len = abs(g[seg_it + 1] - g[seg_it])
                    if seg_tot + seg_len <= g_dist_tot:
                        seg_tot += seg_len
                        seg_it += 1
                    else:
                        break
                if seg_it == last_seg:
                    guide_it += 1
                    continue
                remain = seg_tot - (g_dist_tot -
                                    pt2pt_dis(guide_nodes[guide_it],
                                              guide_nodes[guide_it + 1]))
                direction = (guide_nodes[guide_it + 1] -
                             guide_nodes[guide_it])
                temp = guide_nodes[guide_it] + direction * \
                       (remain / pt2pt_dis(guide_nodes[guide_it],
                                           guide_nodes[guide_it + 1]))
                node_pair = np.array([[seg_it, *temp]])
                pairs.append(node_pair)
                guide_it += 1
                last_seg = seg_it
        else:                                   # align tail
            node_pair = np.array([[nodes[-1], *guide_nodes[-1]]])
            pairs.append(node_pair)
            g_dist_tot = seg_tot = 0.0
            guide_it = len(guide_nodes) - 1
            seg_it = len(g) - 1
            last_seg = seg_it
            while (guide_it - 1 >= 0 and seg_it - 1 >= 0
                   and nodes[guide_it] - nodes[guide_it - 1] == 1):
                g_dist_tot += pt2pt_dis(guide_nodes[guide_it],
                                        guide_nodes[guide_it - 1])
                while g_dist_tot > seg_tot and seg_it - 1 >= 0:
                    seg_len = abs(g[seg_it] - g[seg_it - 1])
                    if seg_tot + seg_len <= g_dist_tot:
                        seg_tot += seg_len
                        seg_it -= 1
                    else:
                        break
                if seg_it == last_seg:
                    guide_it -= 1
                    continue
                remain = seg_tot - (g_dist_tot -
                                    pt2pt_dis(guide_nodes[guide_it],
                                              guide_nodes[guide_it - 1]))
                direction = (guide_nodes[guide_it - 1] -
                             guide_nodes[guide_it])
                temp = guide_nodes[guide_it] + direction * \
                       (remain / pt2pt_dis(guide_nodes[guide_it],
                                           guide_nodes[guide_it - 1]))
                node_pair = np.array([[seg_it, *temp]])
                pairs.insert(0, node_pair)
                guide_it -= 1
                last_seg = seg_it
        return pairs

    def _traverse_euclidean(self,
                        guide_nodes: np.ndarray,
                        visible_nodes: List[int],
                        alignment: int,
                        alignment_node_idx: int = -1) -> List[np.ndarray]:
        """
        Pure-Python re-implementation of trackdlo::traverse_euclidean.

        Returns a list of 1x4 arrays:
            [segment_index  ,  x ,  y ,  z]
            (index in self.geodesic_coord)
        """

        g = self.geodesic_coord           # shorthand
        node_pairs: List[np.ndarray] = []

        # --- trivial case: only one guide node --------------------------------
        if guide_nodes.shape[0] == 1:
            node_pairs.append(np.array([[visible_nodes[0], *guide_nodes[0]]]))
            return node_pairs

        # --------------------------------------------------------------------- #
        # Alignment case 0 – head visible                                       #
        # --------------------------------------------------------------------- #
        if alignment == 0:
            node_pairs.append(np.array([[visible_nodes[0], *guide_nodes[0]]]))

            # consecutive visible nodes from the head: break on first gap
            consecutive = []
            for i, v in enumerate(visible_nodes):
                if i == v:
                    consecutive.append(i)
                else:
                    break

            last_found = 0
            seg_it = 0
            cur_center = guide_nodes[0].copy()

            while (last_found + 1 <= len(consecutive) - 1 and
                seg_it + 1 <= len(g) - 1):

                look_ahead = abs(g[seg_it + 1] - g[seg_it])
                found = False
                intersection = None

                for i in range(last_found, len(consecutive) - 1):
                    inters = line_sphere_intersection(
                        guide_nodes[i], guide_nodes[i + 1],
                        cur_center.reshape(3), look_ahead)

                    if (not inters or
                        (len(inters) == 1 and
                        pt2pt_dis(inters[0], guide_nodes[i + 1]) >
                        pt2pt_dis(cur_center, guide_nodes[i + 1]))):
                        continue

                    found = True
                    last_found = i
                    if len(inters) == 2:
                        d0 = pt2pt_dis(inters[0], guide_nodes[i + 1])
                        d1 = pt2pt_dis(inters[1], guide_nodes[i + 1])
                        intersection = inters[0] if d0 <= d1 else inters[1]
                    else:
                        intersection = inters[0]

                    cur_center = intersection.copy()
                    break

                if not found:
                    break

                assert intersection is not None
                node_pairs.append(
                    np.array([[seg_it + 1,
                            intersection[0, 0], intersection[0, 1], intersection[0, 2]]])
                )
                seg_it += 1

        # --------------------------------------------------------------------- #
        # Alignment case 1 – tail visible                                       #
        # --------------------------------------------------------------------- #
        elif alignment == 1:
            node_pairs.append(np.array([[visible_nodes[-1], *guide_nodes[-1]]]))

            # consecutive visible nodes from the tail: break on first gap
            consecutive = []
            for i in range(1, len(visible_nodes) + 1):
                if visible_nodes[-i] == len(g) - i:
                    consecutive.append(g[-i])
                else:
                    break

            last_found = guide_nodes.shape[0] - 1
            seg_it = len(g) - 1
            cur_center = guide_nodes[-1].copy()

            while (last_found - 1 >= guide_nodes.shape[0] - len(consecutive) and
                seg_it - 1 >= 0):

                look_ahead = abs(g[seg_it] - g[seg_it - 1])
                found = False
                intersection = None

                for i in range(last_found, guide_nodes.shape[0] - len(consecutive), -1):
                    inters = line_sphere_intersection(
                        guide_nodes[i], guide_nodes[i - 1],
                        cur_center.reshape(3), look_ahead)

                    if (not inters or
                        (len(inters) == 1 and
                        pt2pt_dis(inters[0], guide_nodes[i - 1]) >
                        pt2pt_dis(cur_center, guide_nodes[i - 1]))):
                        continue

                    found = True
                    last_found = i
                    if len(inters) == 2:
                        d0 = pt2pt_dis(inters[0], guide_nodes[i - 1])
                        d1 = pt2pt_dis(inters[1], guide_nodes[i - 1])
                        intersection = inters[0] if d0 <= d1 else inters[1]
                    else:
                        intersection = inters[0]

                    cur_center = intersection.copy()
                    break

                if not found:
                    break

                assert intersection is not None
                node_pairs.append(
                    np.array([[seg_it - 1,
                            intersection[0, 0], intersection[0, 1], intersection[0, 2]]])
                )
                seg_it -= 1

        # --------------------------------------------------------------------- #
        # Alignment case 2 – both ends occluded; align at middle node           #
        # --------------------------------------------------------------------- #
        else:
            node_pairs.append(
                np.array([[visible_nodes[alignment_node_idx],
                        *guide_nodes[alignment_node_idx]]])
            )

            # ---- traverse towards tail -------------------------------------
            consecutive_tail = []
            for i in range(alignment_node_idx + 1, len(visible_nodes)):
                if visible_nodes[i] - visible_nodes[i - 1] == 1:
                    consecutive_tail.append(visible_nodes[i])
                else:
                    break

            last_found = alignment_node_idx
            seg_it = visible_nodes[alignment_node_idx]
            cur_center = guide_nodes[alignment_node_idx].copy()

            while (last_found + 1 <= alignment_node_idx + len(consecutive_tail) and
                seg_it + 1 <= len(g) - 1):

                look_ahead = abs(g[seg_it + 1] - g[seg_it])
                found = False
                intersection = None

                for i in range(last_found,
                            alignment_node_idx + len(consecutive_tail)):
                    inters = line_sphere_intersection(
                        guide_nodes[i], guide_nodes[i + 1],
                        cur_center, look_ahead)

                    if (not inters or
                        (len(inters) == 1 and
                        pt2pt_dis(inters[0], guide_nodes[i + 1]) >
                        pt2pt_dis(cur_center, guide_nodes[i + 1]))):
                        continue

                    found = True
                    last_found = i
                    if len(inters) == 2:
                        d0 = pt2pt_dis(inters[0], guide_nodes[i + 1])
                        d1 = pt2pt_dis(inters[1], guide_nodes[i + 1])
                        intersection = inters[0] if d0 <= d1 else inters[1]
                    else:
                        intersection = inters[0]

                    cur_center = intersection.copy()
                    break

                if not found:
                    break

                assert intersection is not None
                node_pairs.append(
                    np.array([[seg_it + 1,
                            intersection[0, 0], intersection[0, 1], intersection[0, 2]]])
                )
                seg_it += 1

            # ---- traverse towards head -------------------------------------
            consecutive_head = []
            for i in range(alignment_node_idx - 1, -1, -1):
                if visible_nodes[i + 1] - visible_nodes[i] == 1:
                    consecutive_head.append(visible_nodes[i])
                else:
                    break

            last_found = alignment_node_idx
            seg_it = visible_nodes[alignment_node_idx]
            cur_center = guide_nodes[alignment_node_idx].copy()

            while (last_found - 1 >= alignment_node_idx - len(consecutive_head) and
                seg_it - 1 >= 0):

                look_ahead = abs(g[seg_it] - g[seg_it - 1])
                found = False
                intersection = None

                for i in range(last_found, 0, -1):
                    inters = line_sphere_intersection(
                        guide_nodes[i], guide_nodes[i - 1],
                        cur_center, look_ahead)

                    if (not inters or
                        (len(inters) == 1 and
                        pt2pt_dis(inters[0], guide_nodes[i - 1]) >
                        pt2pt_dis(cur_center, guide_nodes[i - 1]))):
                        continue

                    found = True
                    last_found = i
                    if len(inters) == 2:
                        d0 = pt2pt_dis(inters[0], guide_nodes[i - 1])
                        d1 = pt2pt_dis(inters[1], guide_nodes[i - 1])
                        intersection = inters[0] if d0 <= d1 else inters[1]
                    else:
                        intersection = inters[0]

                    cur_center = intersection.copy()
                    break

                if not found:
                    break

                assert intersection is not None
                node_pairs.append(
                    np.array([[seg_it - 1,
                            intersection[0, 0], intersection[0, 1], intersection[0, 2]]])
                )
                seg_it -= 1

        return node_pairs

    # --------------------------------------------------------------------- #
    #   Main tracking step                                                  #
    # --------------------------------------------------------------------- #
    def tracking_step(self,
                      X_orig: np.ndarray,
                      visible_nodes: List[int],
                      visible_nodes_ext: List[int]) -> None:
        """
        Port of C++ tracking_step.  Publishes nothing - it merely updates
        `self.Y`, `self.guide_nodes`, `self.correspondence_priors`, `sigma2`.

        visible_nodes     – strictly visible nodes (used only for both-ends-occluded)
        visible_nodes_ext – gap-filled superset (used everywhere else)
        """
        # Guide nodes = current visible nodes from previous Y
        self.guide_nodes = self.Y[visible_nodes_ext, :] \
            if len(visible_nodes_ext) != self.Y.shape[0] else self.Y.copy()

        # Quick CPD pre-proc on guide nodes
        self.guide_nodes, _sigma, _ = self._cpd_lle(
            X_orig, self.guide_nodes, self.sigma2,
            self.beta_pre_proc, self.lambda_pre_proc,
            self.lle_weight, self.mu,
            self.max_iter, self.tol, True,
            [], 0.0, visible_nodes_ext,
            0.0, self.visibility_threshold)

        # Build correspondence priors depending on occlusion pattern ---- #
        N = self.Y.shape[0]
        head_vis = (visible_nodes_ext[0] == 0)
        tail_vis = (visible_nodes_ext[-1] == N - 1)
        full_vis = (len(visible_nodes_ext) == N)

        if full_vis:
            pri1 = self._traverse_euclidean(self.guide_nodes,
                                           visible_nodes_ext, 0)
            pri2 = self._traverse_euclidean(self.guide_nodes,
                                           visible_nodes_ext, 1)[::-1]
            self.correspondence_priors = []
            for i in range(N):
                pri2_idx = i - (N - len(pri2))
                if i < pri2[0][0, 0] and i < len(pri1):
                    self.correspondence_priors.append(pri1[i])
                elif i > pri1[-1][0, 0] and 0 <= pri2_idx < len(pri2):
                    self.correspondence_priors.append(pri2[pri2_idx])
                elif 0 <= i < len(pri1) and 0 <= pri2_idx < len(pri2):
                    self.correspondence_priors.append(
                        0.5 * (pri1[i] + pri2[pri2_idx]))
        elif head_vis and tail_vis:
            # mid-section occlusion – use both traversals
            self.correspondence_priors = self._traverse_euclidean(
                self.guide_nodes, visible_nodes_ext, 0) + \
                self._traverse_euclidean(self.guide_nodes, visible_nodes_ext,
                                        1)
        elif head_vis:        # tail occluded
            self.correspondence_priors = self._traverse_euclidean(
                self.guide_nodes, visible_nodes_ext, 0)
        elif tail_vis:        # head occluded
            self.correspondence_priors = self._traverse_euclidean(
                self.guide_nodes, visible_nodes_ext, 1)
        else:                 # both ends occluded → align with least-moved
            # Use strict visible_nodes (not extended) to find the anchor,
            # matching C++: guide_nodes[i] corresponds to visible_nodes_ext[i]
            best_pos = min(range(len(visible_nodes)),
                           key=lambda i: pt2pt_dis(self.Y[visible_nodes[i]],
                                                   self.guide_nodes[i]))
            self.correspondence_priors = self._traverse_euclidean(
                self.guide_nodes, visible_nodes_ext, 2,
                alignment_node_idx=best_pos)

        # Final CPD registration on *all* nodes -------------------------- #
        self.Y, self.sigma2, _ = self._cpd_lle(
            X_orig, self.Y, self.sigma2,
            self.beta, self.lmbda, self.lle_weight, self.mu,
            self.max_iter, self.tol, False,
            self.correspondence_priors, self.alpha,
            visible_nodes_ext, self.k_vis,
            self.visibility_threshold)
