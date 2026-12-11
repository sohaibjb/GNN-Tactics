"""
Geometric explanations.

For the counter-strategy model, d Q(s*) / d x_i is a 2-D vector per opponent
player: the direction in which moving that player would most *increase* our
expected payoff, i.e. the direction of the weakness we are exploiting.

For an E(2)-invariant Q, this gradient field is E(2)-*equivariant*: rotate the
scene and the arrows rotate with it. Explanations inherit the symmetry of the
model, which a coordinate-feature model cannot guarantee.
"""
from __future__ import annotations

import torch

from .graph import collate


def coordinate_attribution(model, graph, strategy: int):
    b = collate([graph])
    b.pos = b.pos.clone().requires_grad_(True)
    model.eval()
    q = model(b, torch.tensor([strategy]))
    (grad,) = torch.autograd.grad(q.sum(), b.pos)
    return q.item(), grad.detach()
