"""Match true and predicted soma instances by intersection over union."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def instance_metrics(gt, pred, threshold=.5):
    ng, npred = len(gt), len(pred)
    if not ng or not npred:
        return dict(tp=0, fp=npred, fn=ng, matched_iou_sum=0.)
    g, p = np.asarray(gt, np.float32).reshape(ng, -1), np.asarray(pred, np.float32).reshape(npred, -1)
    intersection = g@p.T
    iou = intersection/np.maximum(g.sum(1)[:, None]+p.sum(1)[None, :]-intersection, 1)
    # Maximize valid match count before IoU; no double credit per object.
    reward = (iou >= threshold)*(min(ng, npred)+1)+iou
    rows, cols = linear_sum_assignment(-reward)
    good = iou[rows, cols] >= threshold
    tp = int(good.sum())
    return dict(tp=tp, fp=npred-tp, fn=ng-tp, matched_iou_sum=float(iou[rows[good], cols[good]].sum()))
