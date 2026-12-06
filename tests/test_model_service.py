import pandas as pd

from services.model_service import FEATURES, load_model, predict, sample_template, validate_frame


def test_saved_pipeline_schema_matches_application_schema():
    assert list(load_model().feature_names_in_) == FEATURES


def test_prediction_returns_probabilities_and_labels():
    result = predict(sample_template().head(2))
    assert len(result) == 2
    assert set(result["Prediction"]).issubset({"Success", "Failed"})
    assert result["Failure_Probability"].between(0, 1).all()
    assert result["Success_Probability"].between(0, 1).all()


def test_validation_reports_missing_columns():
    _, errors = validate_frame(pd.DataFrame({"Backup_Type": ["Full"]}))
    assert errors
    assert "Missing required columns" in errors[0]


def test_validation_rejects_invalid_hour_and_weekend():
    frame = sample_template().head(1)
    frame.loc[:, "Backup_Hour"] = 24
    frame.loc[:, "Weekend"] = 2
    _, errors = validate_frame(frame)
    assert any("Backup_Hour" in error for error in errors)
    assert any("Weekend" in error for error in errors)
