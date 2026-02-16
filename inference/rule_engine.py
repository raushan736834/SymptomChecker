# rule_engine.py

def emergency_rule_engine(symptoms_text, hemoglobin, wbc, platelets):
    symptoms_text = symptoms_text.lower()
    reasons = []

    # --- Symptom-based emergency rules ---
    emergency_symptoms = [
        "chest pain",
        "shortness of breath",
        "breathing difficulty",
        "loss of consciousness",
        "seizures",
        "severe bleeding",
        "confusion",
        "slurred speech",
        "sudden weakness"
    ]

    matched = [s for s in emergency_symptoms if s in symptoms_text]

    if len(matched) >= 2:
        reasons.append(f"Multiple emergency symptoms detected: {matched}")

    # --- Lab-based emergency rules ---
    if platelets < 50000:
        reasons.append(f"Critically low platelets ({platelets})")

    if hemoglobin < 7:
        reasons.append(f"Critically low hemoglobin ({hemoglobin})")

    if wbc > 20000:
        reasons.append(f"Very high WBC count ({wbc})")

    # --- Final decision ---
    if reasons:
        return {
            "emergency": True,
            "reasons": reasons,
            "action": "Seek immediate medical attention"
        }

    return {
        "emergency": False,
        "reasons": [],
        "action": "Proceed to ML evaluation"
    }
