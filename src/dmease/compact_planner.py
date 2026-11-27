"""Shared candidate scorer for the molecular retrieval experiment."""
import torch
from torch import nn

from .planning_v4 import PlanningPolicy
from .research_policy import CubicSplineLayer


class CompactActor(nn.Module):
    """Learn edge functions over comparable action features, with no fixed score skip."""

    def __init__(self):
        super().__init__()
        self.splines = CubicSplineLayer(9, 1)
        nn.init.zeros_(self.splines.base)
        nn.init.zeros_(self.splines.coefficients)
        nn.init.zeros_(self.splines.bias)

    def forward(self, observation, features):
        # Four evidence deltas, two budget terms, two conflict terms and STOP.
        # Scaling separates small gains near the decision boundary on the spline grid.
        evidence = torch.tanh(8 * features[..., :4])
        inputs = torch.cat((evidence, features[..., 4:9]), dim=-1)
        return self.splines(inputs.flatten(0, 1)).reshape(features.shape[:2])


class CompactPlanner(PlanningPolicy):
    def __init__(self, observation_dim):
        nn.Module.__init__(self)
        self.temperature = .03
        self.actor = CompactActor()
        self.critic = nn.Sequential(nn.Linear(observation_dim, 64), nn.Tanh(), nn.Linear(64, 1))
