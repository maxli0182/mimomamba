import numpy as np

from tasks.ssp.train import rmse_metrics


def test_rmse_metrics_use_sample_depth_not_position():
    mean = np.array([1458.0, 1470.0])
    std = np.array([2.0, 4.0])
    depths = np.array([0, 0, 0, 1, 1, 1])
    targets = np.zeros(6)
    preds = np.full(6, 0.5)

    metrics = rmse_metrics(preds, targets, depths, mean, std)
    assert np.isclose(metrics["rmse_mean"], 1.5)  # (0.5*2 + 0.5*4) / 2
    assert np.isclose(metrics["rmse_max"], 2.0)   # 0.5 * std[1]

    order = np.array([3, 0, 5, 1, 4, 2])
    shuffled = rmse_metrics(preds[order], targets[order], depths[order],
                            mean, std)
    assert np.isclose(shuffled["rmse_mean"], metrics["rmse_mean"])
    assert np.isclose(shuffled["rmse_max"], metrics["rmse_max"])
    assert np.isclose(shuffled["r2"], metrics["r2"])
