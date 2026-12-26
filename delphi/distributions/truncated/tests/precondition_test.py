# Author: pstefanou12@
"""Test the joint gradient transform without fitting an estimator."""

from types import SimpleNamespace

import torch as ch

from delphi.distributions.truncated import (
    truncated_exponential_family_distributions as families,
)


def test_only_the_backward_pass_changes_and_the_hook_does_not_accumulate():
    theta = ch.tensor([1.0, 2.0], requires_grad=True)
    transform = ch.tensor([[2.0, 1.0], [1.0, 3.0]])
    model = SimpleNamespace(theta=theta, _preconditioner=transform)
    forward = families.TruncatedExponentialFamilyDistribution.forward
    for _ in range(2):
        result = forward(model, None)
        ch.testing.assert_close(result, theta)
        result.sum().backward()
        ch.testing.assert_close(theta.grad, ch.tensor([3.0, 4.0]))
        theta.grad = None
    with ch.no_grad():
        assert forward(model, None) is theta
    model._preconditioner = None
    assert forward(model, None) is theta


def test_transform_precedes_splitting_a_joint_parameter():
    left = ch.tensor([1.0], requires_grad=True)
    right = ch.tensor([2.0], requires_grad=True)
    model = SimpleNamespace(
        theta=ch.cat((left, right)), _preconditioner=ch.tensor([[2.0, 1.0], [1.0, 3.0]])
    )
    families.TruncatedExponentialFamilyDistribution.forward(model, None)[0].backward()
    ch.testing.assert_close(left.grad, ch.tensor([2.0]))
    ch.testing.assert_close(right.grad, ch.tensor([1.0]))
