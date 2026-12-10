"""Evaluate the fixed weighted history forecast on the saved external test cohorts."""

import photo_few_shot_paper_anchors as history

DISPLAY_METRICS = ("MAE", "P95AE")

def history_forecasts_and_features(data, site, test, audit):
    prediction_inputs = {key: test[key] for key in ("ids", "origin", "scale")}
    prediction_inputs["h"] = history.requested_leads(test)
    return history.build_anchors(data, site, prediction_inputs, audit)
