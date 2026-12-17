import numpy as np
import pytest

import mos_agreement as ma


def test_binovotes_at_quality_endpoints_are_deterministic():
    votes = ma.binovotes(quality=[1, 5], n_v=20, seed=7)

    np.testing.assert_array_equal(votes[:, 0], np.ones(20))
    np.testing.assert_array_equal(votes[:, 1], np.full(20, 5))


def test_sim_setup_without_seed_still_normalizes_scalar_quality():
    rng, quality = ma.sim_setup(3.5, seed=None)

    assert isinstance(rng, np.random.Generator)
    np.testing.assert_array_equal(quality, [3.5])


def test_adjacent_two_choice_votes_use_only_neighboring_ratings():
    quality = np.array([1.25, 2.5, 4.75])

    votes = ma.adjacent_two_choice(quality=quality, n_v=100, seed=17)

    for column, mean in enumerate(quality):
        assert set(np.unique(votes[:, column])).issubset(
            {np.floor(mean), np.ceil(mean)}
        )
        assert np.isclose(votes[:, column].mean(), mean, atol=0.2)


def test_standalone_atc_and_mvu_generators_repeat_with_seed():
    """Both public model generators should be repeatable for the same seed."""
    quality = np.array([1.5, 3.25, 4.5])

    atc_first = ma.adjacent_two_choice(quality=quality, n_v=20, seed=13)
    atc_second = ma.adjacent_two_choice(quality=quality, n_v=20, seed=13)
    mvu_first = ma.maximum_variance_unimodal(quality=quality, n_v=20, seed=13)
    mvu_second = ma.maximum_variance_unimodal(quality=quality, n_v=20, seed=13)

    np.testing.assert_array_equal(atc_first, atc_second)
    np.testing.assert_array_equal(mvu_first, mvu_second)


def test_mixed_behavior_votes_are_reproducible_with_seed():
    args = {
        "quality": [2.4, 3.6],
        "vars": [0.35, 0.45],
        "n_v": 25,
        "seed": 23,
    }

    first = ma.mixed_behavior_votes(**args)
    second = ma.mixed_behavior_votes(**args)

    np.testing.assert_array_equal(first, second)


def test_mixed_behavior_votes_supports_variance_above_binovotes():
    """Integer quality inputs retain fractional mixing probabilities."""
    votes = ma.mixed_behavior_votes(
        quality=[3],
        vars=[1.5],
        n_v=20_000,
        seed=31,
    )

    assert votes.shape == (20_000, 1)
    assert np.all((votes >= 1) & (votes <= 5))
    assert np.isclose(votes.mean(), 3, atol=0.03)
    assert np.isclose(votes.var(), 1.5, atol=0.04)


def test_mixed_behavior_votes_preserve_target_means_and_variances():
    """The ATC and MVU branches should realize their requested moments."""
    quality = np.array([2.5, 3.0])
    target_variance = np.array([0.5, 1.5])
    votes = ma.mixed_behavior_votes(
        quality=quality,
        vars=target_variance,
        n_v=40_000,
        seed=37,
    )

    np.testing.assert_allclose(votes.mean(axis=0), quality, atol=0.025)
    np.testing.assert_allclose(votes.var(axis=0), target_variance, atol=0.025)


def test_maximum_variance_unimodal_sampling_preserves_moments():
    """Batched MVU sampling should preserve each item's mean and variance."""
    quality = np.array([1.5, 3.25, 4.0])
    expected_variance = ma.maximum_unimodal_vote_variance(quality)

    votes = ma.maximum_variance_unimodal(
        quality=quality,
        n_v=25_000,
        seed=41,
    )

    np.testing.assert_allclose(votes.mean(axis=0), quality, atol=0.03)
    np.testing.assert_allclose(votes.var(axis=0), expected_variance, atol=0.04)


def test_custom_scale_mvu_pmf_and_variance():
    votes = ma.maximum_variance_unimodal(
        quality=[0.75, 1.25], n_v=60_000, seed=7, s_L=0, s_H=2, step=0.5
    )
    expected = np.array([0.4, 0.15, 0.15, 0.15, 0.15])
    scale = np.linspace(0, 2, 5)
    for column, probabilities in enumerate((expected, expected[::-1])):
        observed = np.array([(votes[:, column] == rating).mean() for rating in scale])
        np.testing.assert_allclose(observed, probabilities, atol=0.008)
    np.testing.assert_allclose(
        ma.maximum_unimodal_vote_variance([0.75, 1.25], s_L=0, s_H=2, step=0.5),
        [0.5625, 0.5625],
    )
    assert np.isclose(ma.maximum_unimodal_vote_variance(0.75, 0, 2, 0.5), 0.5625)


def test_mixed_behavior_fractional_scale_preserves_target_moments():
    quality = np.array([0.75, 0.75])
    target_variance = np.array([0.15, 0.4])
    kwargs = dict(
        quality=quality, vars=target_variance, n_v=60_000,
        s_L=0, s_H=2, step=0.5, seed=29,
    )
    votes = ma.mixed_behavior_votes(**kwargs)

    assert np.issubdtype(votes.dtype, np.floating)
    assert np.isin(votes, np.linspace(0, 2, 5)).all()
    np.testing.assert_allclose(votes.mean(axis=0), quality, atol=0.015)
    np.testing.assert_allclose(votes.var(axis=0), target_variance, atol=0.015)
    np.testing.assert_array_equal(votes, ma.mixed_behavior_votes(**kwargs))


def test_two_category_mixed_behavior_and_endpoints():
    quality = np.array([0.5, 1.0, 1.5])
    votes = ma.mixed_behavior_votes(
        quality=quality, vars=[0, 0.25, 0], n_v=30_000,
        s_L=0.5, s_H=1.5, step=1, seed=11,
    )
    assert np.isin(votes, [0.5, 1.5]).all()
    np.testing.assert_allclose(votes.mean(axis=0), quality, atol=0.01)
    np.testing.assert_allclose(votes.var(axis=0), [0, 0.25, 0], atol=0.01)


def test_decimal_scale_uses_only_exact_scale_values():
    scale = np.linspace(0.1, 0.5, 5)
    kwargs = dict(s_L=0.1, s_H=0.5, step=0.1)
    standalone = ma.maximum_variance_unimodal([0.25], 10_000, seed=13, **kwargs)
    mixed = ma.mixed_behavior_votes(
        [0.25, 0.25], [0.003, 0.012], 10_000, seed=13, **kwargs
    )
    assert np.isin(standalone, scale).all()
    assert np.isin(mixed, scale).all()


@pytest.mark.parametrize(
    ("s_L", "s_H", "step"),
    [(1, 1, 1), (2, 1, 1), (0, 1, 0), (0, 1, -1), (0, 1, 0.3),
     (0, np.inf, 1), (0, 1, np.nan)],
)
def test_mvu_simulation_rejects_invalid_scales(s_L, s_H, step):
    scale = dict(s_L=s_L, s_H=s_H, step=step)
    with pytest.raises(ValueError):
        ma.maximum_variance_unimodal([1], 1, **scale)
    with pytest.raises(ValueError):
        ma.mixed_behavior_votes([1], [0], 1, **scale)
    with pytest.raises(ValueError):
        ma.maximum_unimodal_vote_variance(1, **scale)
