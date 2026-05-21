def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    """Return a neutral reward for pure GKD runs.

    The PPO trainer still invokes reward scoring even when
    distillation.distillation_loss.use_task_rewards=False. For pure
    distillation on datasets without a rule-based reward implementation, a
    constant zero reward keeps that path valid while the actor update uses only
    the GKD loss.
    """
    return 0.0
