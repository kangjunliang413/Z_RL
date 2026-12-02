# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Independent, Normal, kl_divergence
from torch.nn import functional


class _RSSMTransition(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        action_dim: int,
        deter_dim: int,
        stoch_dim: int,
        hidden_dim: int,
        transition_input: nn.Module | None,
        transition: nn.Module | None,
    ) -> None:
        super().__init__()
        if min(embed_dim, deter_dim, stoch_dim, hidden_dim) <= 0 or action_dim < 0:
            raise ValueError("RSSM state, embedding and hidden widths must be positive; action_dim may be zero.")
        self.action_dim = action_dim
        self.embed_dim = embed_dim
        self.deter_dim = deter_dim
        self.stoch_dim = stoch_dim

        # if transition_input nn module is not provided, use a simple MLP as default transition input model
        if transition_input is None:
            transition_input = nn.Sequential(nn.Linear(stoch_dim + action_dim, hidden_dim), nn.SiLU())
        self.transition_input = transition_input

        # if transition nn module is not provided, use a GRUCell as default transition model
        self.transition = nn.GRUCell(hidden_dim, deter_dim) if transition is None else transition

    def _advance(self, inputs: torch.Tensor, deter: torch.Tensor) -> torch.Tensor:
        return self.transition(self.transition_input(inputs), deter)


class RSSMMemory(_RSSMTransition):
    """Update recurrent memory from one observation embedding per environment.

    Data Flow
    ---------
    Each call takes ``embed_t`` of shape ``[N, embed_dim]``. Both states start at zero.

    .. code-block:: text

        deter_t    = transition(transition_input(stoch_prev), deter_prev)
        stoch_t    = posterior_mean(concat(deter_t, embed_t))
        features_t = concat(deter_t, stoch_t).unsqueeze(0)

    Both concatenations use the feature dimension. The module caches ``deter_t`` and
    ``stoch_t`` as ``[1, N, deter_dim]`` and ``[1, N, stoch_dim]`` for the next call.
    It returns ``features_t`` with shape ``[1, N, deter_dim + stoch_dim]``.
    """

    def __init__(
        self,
        embed_dim: int,
        deter_dim: int = 128,
        stoch_dim: int = 32,
        hidden_dim: int = 128,
        *,
        transition_input: nn.Module | None = None,
        transition: nn.Module | None = None,
        posterior_mean: nn.Module | None = None,
    ) -> None:
        """Optionally supply the state projection, recurrent transition and posterior mean network."""
        super().__init__(embed_dim, 0, deter_dim, stoch_dim, hidden_dim, transition_input, transition)
        # if posterior_mean nn module is not provided, use a simple MLP as default posterior mean model
        if posterior_mean is None:
            posterior_mean = nn.Sequential(
                nn.Linear(deter_dim + embed_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, stoch_dim)
            )
        self.posterior_mean = posterior_mean

        # hidden_state is a tuple of (deter, stoch) states
        self.hidden_state: tuple[torch.Tensor, torch.Tensor] | None = None

    def forward(self, embed: torch.Tensor) -> torch.Tensor:
        """Advance one frame and return the concatenated deterministic and posterior states."""
        if self.hidden_state is None:
            deter = embed.new_zeros(embed.shape[0], self.deter_dim)
            stoch = embed.new_zeros(embed.shape[0], self.stoch_dim)
        else:
            deter, stoch = self.hidden_state
            deter, stoch = deter.squeeze(0), stoch.squeeze(0)
        deter = self._advance(stoch, deter)
        stoch = self.posterior_mean(torch.cat((deter, embed), dim=-1))
        self.hidden_state = (deter.unsqueeze(0), stoch.unsqueeze(0))
        return torch.cat(self.hidden_state, dim=-1)

    def reset(
        self, dones: torch.Tensor | None = None, hidden_state: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> None:
        """Restore a snapshot, clear all state, or reset completed environments."""
        if dones is None:
            self.hidden_state = hidden_state
        elif hidden_state is not None:
            raise ValueError("Pass either dones or hidden_state, not both.")
        elif self.hidden_state is not None:
            done = dones.reshape(1, -1, 1).bool()
            self.hidden_state = tuple(torch.where(done, 0.0, value) for value in self.hidden_state)

    def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
        """Truncate gradients for all or selected environments, preserving snapshots."""
        if self.hidden_state is not None:
            if dones is None:
                self.hidden_state = tuple(value.detach() for value in self.hidden_state)
            else:
                done = dones.reshape(1, -1, 1).bool()
                self.hidden_state = tuple(torch.where(done, value.detach(), value) for value in self.hidden_state)


class RSSM(_RSSMTransition):
    """Continuous Gaussian RSSM with caller-owned state.

    Data Flow
    ---------
    An observation step combines the current embedding with memory advanced by the previous action.

    .. code-block:: text

        deter_t = transition(transition_input(concat(stoch_prev, action_prev)), deter_prev)
        prior_mean, prior_raw_scale = split(prior_net(deter_t))
        post_mean, post_raw_scale = split(posterior_net(concat(deter_t, embed_t)))

    Each state contains ``deter``, ``stoch``, ``mean`` and ``std``. The scale is
    ``softplus(raw_scale) + min_std``. With ``sample=True``, ``stoch`` is a reparameterized
    Gaussian sample. With ``sample=False``, it is the mean. ``obs_step`` returns (posterior,
    prior). Feed its posterior into the next observation step. ``img_step`` advances with
    the prior alone. An action width of zero allows callers to omit the previous action.
    """

    def __init__(
        self,
        embed_dim: int,
        action_dim: int = 0,
        deter_dim: int = 256,
        stoch_dim: int = 32,
        hidden_dim: int = 256,
        min_std: float = 0.1,
        *,
        transition_input: nn.Module | None = None,
        transition: nn.Module | None = None,
        prior_net: nn.Module | None = None,
        posterior_net: nn.Module | None = None,
    ) -> None:
        """Build the recurrent transition and Gaussian heads. Each head emits 2 * stoch_dim features."""
        super().__init__(embed_dim, action_dim, deter_dim, stoch_dim, hidden_dim, transition_input, transition)
        if min_std <= 0:
            raise ValueError("min_std must be positive.")
        self.min_std = min_std
        if prior_net is None:
            prior_net = nn.Sequential(nn.Linear(deter_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 2 * stoch_dim))
        if posterior_net is None:
            posterior_net = nn.Sequential(
                nn.Linear(deter_dim + embed_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 2 * stoch_dim)
            )
        self.prior_net = prior_net
        self.posterior_net = posterior_net
        # Track device and dtype even for custom, parameter-free or lazy networks.
        ref = next(self.parameters(), torch.empty(0))
        self.register_buffer("_state_ref", torch.empty(0, device=ref.device, dtype=ref.dtype), persistent=False)

    def initial(self, batch_size: int) -> dict[str, torch.Tensor]:
        """Return zero memory and the statistics of a unit Gaussian."""
        return {
            "deter": self._state_ref.new_zeros(batch_size, self.deter_dim),
            "stoch": self._state_ref.new_zeros(batch_size, self.stoch_dim),
            "mean": self._state_ref.new_zeros(batch_size, self.stoch_dim),
            "std": self._state_ref.new_ones(batch_size, self.stoch_dim),
        }

    def _predict_deter(
        self, state: dict[str, torch.Tensor], prev_action: torch.Tensor | None, is_first: torch.Tensor | None = None
    ) -> torch.Tensor:
        deter, inputs = state["deter"], state["stoch"]
        if prev_action is None:
            if self.action_dim:
                raise ValueError("prev_action is required when action_dim is positive.")
        else:
            if prev_action.shape != (deter.shape[0], self.action_dim):
                raise ValueError("prev_action must have shape [N, action_dim].")
            inputs = torch.cat((inputs, prev_action), dim=-1)
        if is_first is not None:
            first = is_first.reshape(deter.shape[0], 1).bool()
            deter = torch.where(first, 0.0, deter)
            inputs = torch.where(first, 0.0, inputs)
        return self._advance(inputs, deter)

    def _state(self, deter: torch.Tensor, stats: torch.Tensor, sample: bool) -> dict[str, torch.Tensor]:
        if stats.shape != (deter.shape[0], 2 * self.stoch_dim):
            raise ValueError("Gaussian heads must output [N, 2 * stoch_dim] features.")
        mean, raw_scale = stats.chunk(2, dim=-1)
        std = functional.softplus(raw_scale) + self.min_std
        stoch = mean + std * torch.randn_like(mean) if sample else mean
        return {"deter": deter, "stoch": stoch, "mean": mean, "std": std}

    def obs_step(
        self,
        state: dict[str, torch.Tensor],
        embed: torch.Tensor,
        *,
        prev_action: torch.Tensor | None = None,
        sample: bool,
        is_first: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Return posterior and prior for one frame. Both share the same deterministic transition."""
        deter = self._predict_deter(state, prev_action, is_first)
        post = self._state(deter, self.posterior_net(torch.cat((deter, embed), dim=-1)), sample)
        prior = self._state(deter, self.prior_net(deter), sample)
        return post, prior

    def img_step(
        self, state: dict[str, torch.Tensor], prev_action: torch.Tensor | None = None, *, sample: bool
    ) -> dict[str, torch.Tensor]:
        """Advance one prior step from a posterior or a previous imagined state."""
        deter = self._predict_deter(state, prev_action)
        return self._state(deter, self.prior_net(deter), sample)

    def observe(
        self,
        embeds: torch.Tensor,
        prev_actions: torch.Tensor | None = None,
        *,
        state: dict[str, torch.Tensor] | None = None,
        sample: bool,
        is_first: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Observe a time-major [T, N, E] sequence with actions aligned to the preceding transition.

        The optional [T, N] episode-start flag resets incoming memory and action before observing the frame.
        Pass a boundary state for windows beginning mid-episode. Returned states retain temporal gradients.
        """
        if embeds.ndim != 3 or embeds.shape[0] == 0 or embeds.shape[-1] != self.embed_dim:
            raise ValueError("embeds must have shape [T, N, embed_dim] with at least one frame.")
        if prev_actions is not None and prev_actions.shape != (*embeds.shape[:2], self.action_dim):
            raise ValueError("prev_actions must have shape [T, N, action_dim].")
        if is_first is not None and is_first.shape != embeds.shape[:2]:
            raise ValueError("is_first must have shape [T, N].")
        if state is None:
            state = self.initial(embeds.shape[1])
        posts, priors = [], []
        for t, embed in enumerate(embeds):
            state, prior = self.obs_step(
                state,
                embed,
                prev_action=None if prev_actions is None else prev_actions[t],
                sample=sample,
                is_first=None if is_first is None else is_first[t],
            )
            posts.append(state)
            priors.append(prior)
        return (
            {key: torch.stack([post[key] for post in posts]) for key in state},
            {key: torch.stack([prior[key] for prior in priors]) for key in state},
        )

    @staticmethod
    def get_feat(state: dict[str, torch.Tensor]) -> torch.Tensor:
        """Concatenate deterministic and stochastic features for a task-specific head."""
        return torch.cat((state["deter"], state["stoch"]), dim=-1)

    @staticmethod
    def get_dist(state: dict[str, torch.Tensor]) -> Independent:
        """Build the diagonal Gaussian, keeping low-precision KL arithmetic in float32."""
        mean, std = state["mean"], state["std"]
        if mean.dtype in (torch.float16, torch.bfloat16):
            mean, std = mean.float(), std.float()
        return Independent(Normal(mean, std, validate_args=False), 1, validate_args=False)

    def kl_loss(
        self,
        post: dict[str, torch.Tensor],
        prior: dict[str, torch.Tensor],
        *,
        free: float = 1.0,
        dyn_scale: float = 0.5,
        rep_scale: float = 0.1,
    ) -> dict[str, torch.Tensor]:
        """Return unreduced balanced KL terms; the caller applies masks and reduction.

        ``dyn`` trains the prior towards a detached posterior; ``rep`` trains the
        posterior towards a detached prior. ``kl`` is the unclipped diagnostic.
        Prediction or supervision must accompany KL for standalone training.
        """
        post_dist, prior_dist = self.get_dist(post), self.get_dist(prior)
        detached_post = self.get_dist({key: post[key].detach() for key in ("mean", "std")})
        detached_prior = self.get_dist({key: prior[key].detach() for key in ("mean", "std")})
        dyn = kl_divergence(detached_post, prior_dist).clamp_min(free)
        raw_kl = kl_divergence(post_dist, detached_prior)
        rep = raw_kl.clamp_min(free)
        return {
            "loss": dyn_scale * dyn + rep_scale * rep,
            "kl": raw_kl.detach(),
            "dyn": dyn,
            "rep": rep,
        }
