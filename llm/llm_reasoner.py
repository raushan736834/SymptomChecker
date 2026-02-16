# llm_reasoner.py

def build_llm_prompt(symptoms, labs, ml_predictions):
    return f"""
You are a medical triage assistant.
Your role is to EXPLAIN and GUIDE, not diagnose.

Rules you must follow:
- Do NOT confirm any disease.
- Do NOT prescribe medication.
- Do NOT contradict emergency rules.
- Use simple, patient-friendly language.

Patient symptoms:
{symptoms}

Lab values:
- Hemoglobin: {labs['hemoglobin']}
- WBC: {labs['wbc']}
- Platelets: {labs['platelets']}

ML model suggested possible conditions (not diagnosis):
{ml_predictions}

Tasks:
1. Briefly explain what the combination of symptoms and labs may indicate.
2. Mention risk level in general terms (low / moderate / high).
3. Recommend doctor type (General Physician or Specialist).
4. Suggest urgency (immediate / within 24 hours / routine).
5. Add a safety disclaimer.

Respond in JSON with keys:
explanation, risk_level, recommended_doctor, urgency, disclaimer
"""
