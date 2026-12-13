import numpy as np
from scipy.ndimage import label
from skimage.feature import canny
from skimage.metrics import structural_similarity


def evaluate(prediction, truth, rgb=None, threshold=.65):
    a, b = prediction.astype('float64'), truth.astype('float64')
    error = a - b
    pred_hot, truth_hot = a >= threshold, b >= threshold
    components, count = label(pred_hot)
    sizes = np.bincount(components.ravel(), minlength=count+1)
    overlap = np.bincount(components[truth_hot], minlength=count+1)
    true_edge = canny(b, sigma=1)
    pred_edge = canny(a, sigma=1)
    from scipy.ndimage import binary_dilation
    result = dict(
        mae=np.abs(error).mean(),
        psnr=-10*np.log10(max(np.mean(error**2), 1e-12)),
        pearson=np.corrcoef(a.ravel(), b.ravel())[0,1] if a.std() > 1e-8 and b.std() > 1e-8 else np.nan,
        ssim=structural_similarity(a, b, data_range=1.0),
        hot_recall=(pred_hot & truth_hot).sum()/truth_hot.sum() if truth_hot.any() else np.nan,
        hot_precision=(pred_hot & truth_hot).sum()/pred_hot.sum() if pred_hot.any() else np.nan,
        predicted_hot_fraction=pred_hot.mean(),
        true_hot_fraction=truth_hot.mean(),
        false_hot=int(np.sum((sizes[1:] >= 4) & (overlap[1:] == 0))),
        edge_recall=(true_edge & binary_dilation(pred_edge)).sum()/true_edge.sum() if true_edge.any() else np.nan,
        edge_precision=(pred_edge & binary_dilation(true_edge)).sum()/pred_edge.sum() if pred_edge.any() else np.nan,
    )
    if rgb is not None:
        rgb_edge = canny(rgb.mean(2), sigma=1)
        leaked = pred_edge & binary_dilation(rgb_edge) & ~binary_dilation(true_edge)
        result['rgb_edge_leakage'] = leaked.sum()/pred_edge.sum() if pred_edge.any() else np.nan
    return result
