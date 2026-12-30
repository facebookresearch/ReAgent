#!/usr/bin/env python3
# Copyright (c) Facebook, Inc. and its affiliates. All rights reserved.


import logging
import unittest
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from reagent.core import types as rlt
from reagent.evaluation.doubly_robust_estimator import DoublyRobustEstimator
from reagent.evaluation.evaluation_data_page import EvaluationDataPage
from reagent.evaluation.ope_adapter import OPEstimatorAdapter
from reagent.model_utils.seq2slate_utils import Seq2SlateMode
from reagent.ope.estimators.contextual_bandits_estimators import (
    SwitchDREstimator,
    SwitchEstimator,
)


logger = logging.getLogger(__name__)


class FakeSeq2SlateRewardNetwork(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fake_parms = nn.Linear(1, 1)

    def forward(
        self,
        state: torch.Tensor,
        src_seq: torch.Tensor,
        tgt_out_seq: torch.Tensor,
        src_src_mask: torch.Tensor,
        tgt_out_idx: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = state.shape[0]
        rewards = []
        for i in range(batch_size):
            rewards.append(self._forward(state[i], tgt_out_idx[i]))
        return torch.tensor(rewards).unsqueeze(1)

    def _forward(
        self, state: torch.Tensor, tgt_out_idx: torch.Tensor
    ) -> Optional[float]:
        if (state == torch.tensor([1.0, 0.0, 0.0])).all():
            if (tgt_out_idx == torch.tensor([2, 3])).all():
                return 1.0
            else:
                return 2.0
        elif (state == torch.tensor([0.0, 1.0, 0.0])).all():
            if (tgt_out_idx == torch.tensor([2, 3])).all():
                return 3.0
            else:
                return 4.0
        elif (state == torch.tensor([0.0, 0.0, 1.0])).all():
            if (tgt_out_idx == torch.tensor([2, 3])).all():
                return 5.0
            else:
                return 6.0


class FakeSeq2SlateTransformerNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fake_parms = nn.Linear(1, 1)

    def forward(
        self,
        input: rlt.PreprocessedRankingInput,
        mode: str,
        greedy: Optional[bool] = None,
    ) -> rlt.RankingOutput:
        # The creation of evaluation data pages only uses these specific arguments
        assert mode in (Seq2SlateMode.RANK_MODE, Seq2SlateMode.PER_SEQ_LOG_PROB_MODE)
        if mode == Seq2SlateMode.RANK_MODE:
            assert greedy
            return rlt.RankingOutput(
                ranked_tgt_out_idx=torch.tensor([[2, 3], [3, 2], [2, 3]]).long()
            )
        return rlt.RankingOutput(
            log_probs=torch.log(torch.tensor([0.4, 0.3, 0.7]).unsqueeze(1))
        )


class TestEvaluationDataPage(unittest.TestCase):
    def test_compute_values_for_mdps_discounts_each_metric(self) -> None:
        rewards = torch.tensor([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
        mdp_ids = torch.tensor([[0], [0], [1]])
        sequence_numbers = torch.tensor([[1], [3], [1]])

        values = EvaluationDataPage.compute_values_for_mdps(
            rewards, mdp_ids, sequence_numbers, gamma=0.5
        )

        torch.testing.assert_close(
            values, torch.tensor([[1.5, 15.0], [2.0, 20.0], [3.0, 30.0]])
        )

    def test_set_metric_as_reward_uses_metric_for_logged_action(self) -> None:
        # Two samples and two actions: sample 0 logged action 0 and sample 1
        # logged action 1. As in create_from_tensors_dqn, model_metrics holds
        # metric 0 for each action, then metric 1 for each action.
        model_metrics = torch.tensor(
            [[11.0, 12.0, 110.0, 120.0], [21.0, 22.0, 210.0, 220.0]]
        )
        edp = EvaluationDataPage(
            mdp_id=torch.tensor([[0], [1]]),
            sequence_number=torch.tensor([[0], [0]]),
            logged_propensities=torch.tensor([[0.5], [0.25]]),
            logged_rewards=torch.tensor([[1.0], [2.0]]),
            action_mask=torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
            model_propensities=torch.tensor([[0.6, 0.4], [0.3, 0.7]]),
            model_rewards=torch.tensor([[0.9, 0.1], [0.2, 1.8]]),
            model_rewards_for_logged_action=torch.tensor([[0.9], [1.8]]),
            model_values=torch.tensor([[5.0, 6.0], [7.0, 8.0]]),
            logged_values=torch.tensor([[1.0], [2.0]]),
            logged_metrics=torch.tensor([[10.0, 100.0], [20.0, 200.0]]),
            logged_metrics_values=torch.tensor([[10.0, 100.0], [20.0, 200.0]]),
            model_metrics=model_metrics,
            model_metrics_for_logged_action=torch.tensor(
                [[11.0, 110.0], [22.0, 220.0]]
            ),
            model_metrics_values=torch.tensor(
                [[51.0, 52.0, 510.0, 520.0], [71.0, 72.0, 710.0, 720.0]]
            ),
        )

        for i, expected in enumerate(([[11.0], [22.0]], [[110.0], [220.0]])):
            metric_edp = edp.set_metric_as_reward(i, num_actions=2)
            torch.testing.assert_close(
                metric_edp.model_rewards, model_metrics[:, 2 * i : 2 * i + 2]
            )
            torch.testing.assert_close(
                metric_edp.model_rewards_for_logged_action, torch.tensor(expected)
            )
        # The original page keeps the reward model's prediction.
        torch.testing.assert_close(
            edp.model_rewards_for_logged_action, torch.tensor([[0.9], [1.8]])
        )

        # Pages without per-metric predictions for the logged action (parametric
        # DQN does not fill them) keep model_rewards_for_logged_action as before.
        metric_edp = edp._replace(
            model_metrics_for_logged_action=None
        ).set_metric_as_reward(0, num_actions=2)
        torch.testing.assert_close(
            metric_edp.model_rewards_for_logged_action, torch.tensor([[0.9], [1.8]])
        )

    def test_seq2slate_eval_data_page(self) -> None:
        """
        Create 3 slate ranking logs and evaluate using Direct Method, Inverse
        Propensity Scores, and Doubly Robust.

        The logs are as follows:
        state: [1, 0, 0], [0, 1, 0], [0, 0, 1]
        indices in logged slates: [3, 2], [3, 2], [3, 2]
        model output indices: [2, 3], [3, 2], [2, 3]
        logged reward: 4, 5, 7
        logged propensities: 0.2, 0.5, 0.4
        predicted rewards on logged slates: 2, 4, 6
        predicted rewards on model outputted slates: 1, 4, 5
        predicted propensities: 0.4, 0.3, 0.7

        When eval_greedy=True:

        Direct Method uses the predicted rewards on model outputted slates.
        Thus the result is expected to be (1 + 4 + 5) / 3

        Inverse Propensity Scores would scale the reward by 1.0 / logged propensities
        whenever the model output slate matches with the logged slate.
        Since only the second log matches with the model output, the IPS result
        is expected to be 5 / 0.5 / 3

        Doubly Robust is the sum of the direct method result and propensity-scaled
        reward difference; the latter is defined as:
        1.0 / logged_propensities * (logged reward - predicted reward on logged slate)
         * Indicator(model slate == logged slate)
        Since only the second logged slate matches with the model outputted slate,
        the DR result is expected to be (1 + 4 + 5) / 3 + 1.0 / 0.5 * (5 - 4) / 3


        When eval_greedy=False:

        Only Inverse Propensity Scores would be accurate. Because it would be too
        expensive to compute all possible slates' propensities and predicted rewards
        for Direct Method.

        The expected IPS = (0.4 / 0.2 * 4 + 0.3 / 0.5 * 5 + 0.7 / 0.4 * 7) / 3
        """
        batch_size = 3
        state_dim = 3
        src_seq_len = 2
        tgt_seq_len = 2
        candidate_dim = 2

        reward_net = FakeSeq2SlateRewardNetwork()
        seq2slate_net = FakeSeq2SlateTransformerNet()

        src_seq = torch.eye(candidate_dim).repeat(batch_size, 1, 1)
        tgt_out_idx = torch.LongTensor([[3, 2], [3, 2], [3, 2]])
        tgt_out_seq = src_seq[
            torch.arange(batch_size).repeat_interleave(tgt_seq_len),
            tgt_out_idx.flatten() - 2,
        ].reshape(batch_size, tgt_seq_len, candidate_dim)

        ptb = rlt.PreprocessedRankingInput(
            state=rlt.FeatureData(float_features=torch.eye(state_dim)),
            src_seq=rlt.FeatureData(float_features=src_seq),
            tgt_out_seq=rlt.FeatureData(float_features=tgt_out_seq),
            src_src_mask=torch.ones(batch_size, src_seq_len, src_seq_len),
            tgt_out_idx=tgt_out_idx,
            tgt_out_probs=torch.tensor([0.2, 0.5, 0.4]),
            slate_reward=torch.tensor([4.0, 5.0, 7.0]),
            extras=rlt.ExtraData(
                sequence_number=torch.tensor([0, 0, 0]),
                # pyrefly: ignore [bad-argument-type]
                mdp_id=np.array(["0", "1", "2"]),
            ),
        )

        edp = EvaluationDataPage.create_from_tensors_seq2slate(
            # pyrefly: ignore [bad-argument-type]
            seq2slate_net,
            reward_net,
            ptb,
            eval_greedy=True,
        )
        logger.info("---------- Start evaluating eval_greedy=True -----------------")
        doubly_robust_estimator = DoublyRobustEstimator()
        (
            direct_method,
            inverse_propensity,
            doubly_robust,
        ) = doubly_robust_estimator.estimate(edp)
        switch_estimator, switch_dr_estimator = (
            OPEstimatorAdapter(SwitchEstimator()),
            OPEstimatorAdapter(SwitchDREstimator()),
        )

        # Verify that Switch with low exponent is equivalent to IPS
        switch_ips = switch_estimator.estimate(edp, exp_base=1)
        # Verify that Switch with no candidates is equivalent to DM
        switch_dm = switch_estimator.estimate(edp, candidates=0)
        # Verify that SwitchDR with low exponent is equivalent to DR
        switch_dr_dr = switch_dr_estimator.estimate(edp, exp_base=1)
        # Verify that SwitchDR with no candidates is equivalent to DM
        switch_dr_dm = switch_dr_estimator.estimate(edp, candidates=0)

        logger.info(f"{direct_method}, {inverse_propensity}, {doubly_robust}")

        avg_logged_reward = (4 + 5 + 7) / 3
        self.assertAlmostEqual(direct_method.raw, (1 + 4 + 5) / 3, delta=1e-6)
        self.assertAlmostEqual(
            direct_method.normalized, direct_method.raw / avg_logged_reward, delta=1e-6
        )
        self.assertAlmostEqual(inverse_propensity.raw, 5 / 0.5 / 3, delta=1e-6)
        self.assertAlmostEqual(
            inverse_propensity.normalized,
            inverse_propensity.raw / avg_logged_reward,
            delta=1e-6,
        )
        self.assertAlmostEqual(
            doubly_robust.raw, direct_method.raw + 1 / 0.5 * (5 - 4) / 3, delta=1e-6
        )
        self.assertAlmostEqual(
            doubly_robust.normalized, doubly_robust.raw / avg_logged_reward, delta=1e-6
        )
        self.assertAlmostEqual(switch_ips.raw, inverse_propensity.raw, delta=1e-6)
        self.assertAlmostEqual(switch_dm.raw, direct_method.raw, delta=1e-6)
        self.assertAlmostEqual(switch_dr_dr.raw, doubly_robust.raw, delta=1e-6)
        self.assertAlmostEqual(switch_dr_dm.raw, direct_method.raw, delta=1e-6)
        logger.info("---------- Finish evaluating eval_greedy=True -----------------")

        logger.info("---------- Start evaluating eval_greedy=False -----------------")
        edp = EvaluationDataPage.create_from_tensors_seq2slate(
            # pyrefly: ignore [bad-argument-type]
            seq2slate_net,
            reward_net,
            ptb,
            eval_greedy=False,
        )
        doubly_robust_estimator = DoublyRobustEstimator()
        _, inverse_propensity, _ = doubly_robust_estimator.estimate(edp)
        self.assertAlmostEqual(
            inverse_propensity.raw,
            (0.4 / 0.2 * 4 + 0.3 / 0.5 * 5 + 0.7 / 0.4 * 7) / 3,
            delta=1e-6,
        )
        self.assertAlmostEqual(
            inverse_propensity.normalized,
            inverse_propensity.raw / avg_logged_reward,
            delta=1e-6,
        )
        logger.info("---------- Finish evaluating eval_greedy=False -----------------")
