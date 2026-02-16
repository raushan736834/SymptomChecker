try:
    # Prefer absolute import (works when running as a module or under pytest)
    from SymptomChecker.inference.predictor import full_prediction_pipeline
except Exception:
    # Fallback for running this file directly (python test_predictor.py)
    import sys, pathlib
    project_root = pathlib.Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(project_root))
    from SymptomChecker.inference.predictor import full_prediction_pipeline


def run():
    result = full_prediction_pipeline(
        symptoms_text="bruising productive cough diarrhea swelling in legs yellow skin palpitations headache confusion",
        hemoglobin=12,
        wbc=13491,
        platelets=210117
    )

    print(result)


if __name__ == "__main__":
    run()

