"""Choose between the development-validated TCN-PINN refinements for each lead."""

import numpy as np

import photo_zero_shot_pinn_reference as reference
import photo_zero_shot_pinn_spatial as spatial


def fit(episodes, policy):
    reference_policy = reference.fit(episodes, policy)
    spatial_policy = spatial.fit(episodes, policy)
    import photo_zero_shot_pinn_trajectory as trajectory

    trajectory_policy = trajectory.fit(episodes, policy)
    candidates = {"reference": reference_policy, "spatial": spatial_policy, "trajectory": trajectory_policy}
    rules = []
    for i in range(3):
        relative_scores = {"baseline": 1.0}
        for name, candidate in candidates.items():
            lead = candidate["leads"][i]
            if lead["mae"] < lead["baseline_mae"]:
                relative_scores[name] = lead["mae"] / lead["baseline_mae"]
        rules.append(min(relative_scores, key=relative_scores.get))
    return dict(schema="photo_tcn_pinn_refinement_v1", lead_rules=rules, **candidates,
                selection="lowest accepted out-of-group development MAE ratio", external_labels_used_for_selection=False)


def predict(policy, base, histories, state, issue_ns):
    anchor = histories["weighted_history"]
    rules = np.asarray(policy["lead_rules"])
    prediction = base.copy()
    matched_history = anchor.copy()
    if (rules == "reference").any():
        use = rules == "reference"
        ref = reference.predict(policy["reference"], base, histories, state)
        matched = reference.history_only(policy["reference"], histories, state)
        prediction[:, use, 0] = ref[:, use, 0]
        matched_history[:, use, 0] = matched[:, use, 0]
    if (rules == "spatial").any():
        use = rules == "spatial"
        field = spatial.predict(policy["spatial"], base, anchor, issue_ns)
        prediction[:, use, 0] = field[:, use, 0]
    if (rules == "trajectory").any():
        import photo_zero_shot_pinn_trajectory as trajectory

        use = rules == "trajectory"
        integrated = trajectory.predict(policy["trajectory"], base, histories, state)
        matched = trajectory.history_only(policy["trajectory"], histories, state)
        prediction[:, use, 0] = integrated[:, use, 0]
        matched_history[:, use, 0] = matched[:, use, 0]
    return prediction, matched_history
