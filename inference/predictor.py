# predictor.py

import re
import numpy as np
from scipy.sparse import hstack

from ..inference.rule_engine import emergency_rule_engine
from ..inference.model_loader import load_model_artifacts
from ..llm.llm_client import run_llm_reasoning

# Load ML artifacts ONCE at startup (important)
model, tfidf, scaler, label_encoder = load_model_artifacts()


# --------------------------------------------------
# Text cleaning utility
# --------------------------------------------------
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-zA-Z ]", "", text)
    return text


# Core ML prediction (Top-K)
def predict_top_k(
    symptoms_text: str,
    hemoglobin: float,
    wbc: int,
    platelets: int,
    k: int = 3
):
    """
    Runs rule engine + ML model.
    Does NOT call LLM.
    """

    # Emergency rule check
    rule_result = emergency_rule_engine(
        symptoms_text, hemoglobin, wbc, platelets
    )

    if rule_result["emergency"]:
        return rule_result  # STOP pipeline here

    # ML prediction
    cleaned = clean_text(symptoms_text)

    text_vec = tfidf.transform([cleaned])
    num_vec = scaler.transform([[hemoglobin, wbc, platelets]])

    final_vec = hstack([text_vec, num_vec])

    probs = model.predict_proba(final_vec)[0]
    top_k_idx = np.argsort(probs)[-k:][::-1]

    predictions = []
    for idx in top_k_idx:
        predictions.append({
            "disease": label_encoder.inverse_transform([idx])[0],
            "confidence": round(float(probs[idx]), 3)
        })

    return {
        "emergency": False,
        "predictions": predictions
    }



# FULL PIPELINE: Rules → ML → LLM
def full_prediction_pipeline(
    symptoms_text: str,
    hemoglobin: float,
    wbc: int,
    platelets: int
):
    """
    This is the function your API should call.
    """

    # Step 1: Rule engine + ML
    ml_result = predict_top_k(
        symptoms_text,
        hemoglobin,
        wbc,
        platelets
    )

    # Emergency → return immediately (NO LLM)
    if ml_result["emergency"]:
        return ml_result

    # Step 2: LLM reasoning (safe explanation layer)
    labs = {
        "hemoglobin": hemoglobin,
        "wbc": wbc,
        "platelets": platelets
    }

    llm_reasoning = run_llm_reasoning(
        symptoms_text,
        labs,
        ml_result["predictions"]
    )

    # Final combined response
    return {
        "emergency": False,
        "ml_predictions": ml_result["predictions"],
        "llm_reasoning": llm_reasoning
    }
