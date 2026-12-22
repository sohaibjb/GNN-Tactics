import numpy as np
import pytest

from experiments.plot_skillcorner import project_pca


def test_pca_centers_features_and_reports_fraction_of_total_variance():
    # Orthogonal features with variances in a 9:4:1 ratio.
    x = np.vstack([np.diag([3., 2., 1.]), -np.diag([3., 2., 1.])])
    scores, fractions = project_pca(x + [100., -20., 3.])
    np.testing.assert_allclose(scores, x[:, :2], atol=1e-12)
    np.testing.assert_allclose(fractions, np.array([9, 4]) / 14)


def test_pca_rejects_constant_representations():
    with pytest.raises(ValueError, match="nonzero variance"):
        project_pca(np.ones((10, 3)))
