import numpy as np
import pytest
from scipy.optimize import linprog

import mos_agreement as ma


def test_continuous_distribution_support_and_moments():
    uniform = ma.UniformPDF(a=1, b=5)
    triangular = ma.TriangularPDF(a=1, b=5, m=3)
    beta = ma.BetaPDF(alpha=2, beta=2, a=1, b=5)

    assert uniform.pdf(0) == 0
    assert uniform.mean() == 3
    assert uniform.var() == 4 / 3
    assert triangular.pdf(0) == 0
    assert triangular.mean() == 3
    assert beta.mean() == 3
    assert np.isclose(beta.var(), 0.8)


def test_max_unimodal_pdf_preserves_mean_and_probability():
    pdf = ma.MaxUnimodalPDF()

    for quality in (1, 1.5, 2.75, 4.9, 5):
        probabilities = np.asarray(pdf.pmf(quality))

        assert np.all(probabilities >= 0)
        assert np.isclose(probabilities.sum(), 1)
        assert np.isclose(pdf.mean(quality), quality)


@pytest.mark.parametrize(
    ("quality", "expected"),
    [
        (1, [1, 0, 0, 0, 0]),
        (2, [0.6, 0.1, 0.1, 0.1, 0.1]),
        (2.5, [0.4, 0.15, 0.15, 0.15, 0.15]),
        (3, [0.2, 0.2, 0.2, 0.2, 0.2]),
        (3.5, [0.15, 0.15, 0.15, 0.15, 0.4]),
        (4, [0.1, 0.1, 0.1, 0.1, 0.6]),
        (5, [0, 0, 0, 0, 1]),
    ],
)
def test_max_unimodal_pdf_endpoint_weighted_probabilities(quality, expected):
    pdf = ma.MaxUnimodalPDF()
    np.testing.assert_allclose(pdf.pmf(quality), expected, atol=1e-14)
    np.testing.assert_allclose(pdf.var(quality), np.dot(expected, (pdf.ratings - quality) ** 2))


def test_max_unimodal_pdf_custom_scale_and_multidimensional_input():
    pdf = ma.MaxUnimodalPDF(v_L=-1, v_H=1, n_s=5)
    quality = np.array([[-1, -0.5], [0, 0.5]])
    pmfs = pdf.pdf_many(quality)

    assert pmfs.shape == (2, 2, 5)
    np.testing.assert_allclose(pmfs[0, 1], [0.6, 0.1, 0.1, 0.1, 0.1])
    np.testing.assert_allclose(pmfs[1, 1], pmfs[0, 1, ::-1])
    np.testing.assert_allclose(pmfs.sum(axis=-1), 1)
    np.testing.assert_allclose(pmfs @ pdf.ratings, quality, atol=1e-14)
    assert np.all(pmfs >= 0)
    np.testing.assert_allclose(pdf.var_many(quality), np.sum(
        pmfs * (pdf.ratings - quality[..., None]) ** 2, axis=-1
    ))


def test_max_unimodal_variance_on_shifted_scale():
    pdf = ma.MaxUnimodalPDF(v_L=100_000_000, v_H=100_000_004, n_s=5)

    assert np.isclose(pdf.var(100_000_002), 2)
    np.testing.assert_allclose(pdf.var_many([100_000_000, 100_000_002]), [0, 2])


@pytest.mark.parametrize("quality", [1.5, 2.5, 3.0, 3.75, 4.5])
def test_max_unimodal_variance_matches_unimodal_linear_program(quality):
    pdf = ma.MaxUnimodalPDF()
    ratings = pdf.ratings
    second_moment = ratings**2
    maxima = []
    for mode in range(len(ratings)):
        constraints = np.zeros((len(ratings) - 1, len(ratings)))
        for i in range(len(ratings) - 1):
            direction = 1 if i < mode else -1
            constraints[i, i] = direction
            constraints[i, i + 1] = -direction
        result = linprog(
            -second_moment,
            A_ub=constraints,
            b_ub=np.zeros(len(ratings) - 1),
            A_eq=np.vstack((np.ones(len(ratings)), ratings)),
            b_eq=[1, quality],
            bounds=(0, None),
            method="highs",
        )
        if result.success:
            maxima.append(-result.fun - quality**2)
    assert maxima
    assert np.isclose(pdf.var(quality), max(maxima))


def test_max_unimodal_pdf_vectorized_methods_match_scalar_reference():
    """Compare batched PMFs and variances with the scalar reference over the scale."""
    pdf = ma.MaxUnimodalPDF()
    quality = np.concatenate(([0], np.arange(1, 5, 0.01), [5, 6, np.nan]))

    vectorized_pmf = pdf.pdf_many(quality)
    vectorized_var = pdf.var_many(quality)
    scalar_pmf = np.array([pdf.pdf(q) for q in quality])
    scalar_var = np.array([pdf.var(q) for q in quality])

    np.testing.assert_allclose(vectorized_pmf, scalar_pmf, equal_nan=True)
    np.testing.assert_allclose(vectorized_var, scalar_var, equal_nan=True)


def test_max_unimodal_pdf_outside_support_and_nan():
    pdf = ma.MaxUnimodalPDF()

    assert pdf.pmf(0) == [0, 0, 0, 0, 0]
    assert pdf.pmf(6) == [0, 0, 0, 0, 0]
    assert np.isnan(pdf.pmf(np.nan)).all()


def test_min_variance_pdf_handles_both_scale_endpoints():
    pdf = ma.MinVariancePDF()

    assert pdf.pmf(1) == [1, 0, 0, 0, 0]
    assert pdf.pmf(5) == [0, 0, 0, 0, 1]


def test_binovotes_rejects_values_outside_its_sample_space():
    pdf = ma.BinoVotes(
        v_L=1,
        v_H=5,
        n_s=5,
        n_v=2,
        quality_pdf=ma.UniformPDF(a=1, b=5),
    )

    with pytest.raises(ValueError, match="not in sample space"):
        pdf.pmf(1.05)


def test_binovotes_pmf_normalizes_over_its_sample_space():
    pdf = ma.BinoVotes(
        v_L=1,
        v_H=5,
        n_s=5,
        n_v=2,
        quality_pdf=ma.UniformPDF(a=1, b=5),
    )
    sample_space = np.linspace(1, 5, pdf.len + 1)

    probabilities = [pdf.pmf(value) for value in sample_space]

    assert np.all(np.asarray(probabilities) >= 0)
    assert np.isclose(sum(probabilities), 1)
