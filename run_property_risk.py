#!/usr/bin/env python3
"""
=============================================================
 Model : Property Investment Risk Classifier
 File  : property_risk.onnx
 Input : features  shape [1, 5]  float32
 Output: investment_risk_score  shape [1, 1]         float32
 Score < 0.5  → LOW RISK ✅
 Score ≥ 0.5  → HIGH RISK ⚠️

 Run   : python run_property_risk.py
 Needs : pip install onnxruntime numpy
=============================================================
"""

import numpy as np
import onnxruntime as rt
import os, sys

MODEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "property_risk.onnx")

FEATURES = [
    ('vacancy_rate', 'Local vacancy rate / 20%', '0.0–1.0'),
    ('price_to_rent_norm', 'Price-to-rent ratio / 30', '0.0–1.0'),
    ('structural_condition_inv', '1 − structural quality', '0.0–1.0'),
    ('flood_zone', 'High-risk flood zone 0 or 1', '0 or 1'),
    ('market_liquidity_inv', '1 − market liquidity', '0.0–1.0'),
]

LABEL_LOW  = "LOW RISK ✅"
LABEL_HIGH = "HIGH RISK ⚠️"

# ── load model ──────────────────────────────────────────────────────────────
print(f"\nLoading {MODEL_FILE} ...")
try:
    session = rt.InferenceSession(MODEL_FILE)
except Exception as e:
    print(f"  ERROR: {e}")
    sys.exit(1)
print("  Model loaded OK\n")

def predict(values: list) -> dict:
    """
    Run inference.
    Args:
        values: list of 5 floats (in order of FEATURES above)
    Returns:
        dict with keys: score, label, confidence, bar
    """
    x      = np.array([values], dtype=np.float32)
    raw    = float(session.run(None, {"features": x})[0][0][0])
    label  = LABEL_HIGH if raw >= 0.5 else LABEL_LOW
    conf   = raw if raw >= 0.5 else 1.0 - raw
    filled = int(conf * 20)
    bar    = "█" * filled + "░" * (20 - filled)
    return {"score": raw, "label": label, "confidence": conf, "bar": bar}

def show(result: dict, values: list, scenario: str = ""):
    if scenario:
        print(f"  Scenario   : {scenario}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.6f}")
    print()

# ── built-in demo ────────────────────────────────────────────────────────────
SAMPLES = [
    {"label": "Prime low-vacancy", "values": [0.05, 0.4, 0.0, 0.0, 0.1], "expected": "LOW RISK"},
    {"label": "Flood-zone dilapidated", "values": [0.3, 0.8, 0.8, 1.0, 0.8], "expected": "HIGH RISK"},
    {"label": "Average suburban", "values": [0.1, 0.6, 0.3, 0.0, 0.4], "expected": "HIGH RISK"},
]

print("=" * 60)
print(f"  Property Investment Risk Classifier — Demo")
print("=" * 60 + "\n")
for s in SAMPLES:
    show(predict(s["values"]), s["values"], s["label"])

# ── interactive prompt ───────────────────────────────────────────────────────
feature_names = [f[0] for f in FEATURES]
print("✏️  Enter {} comma-separated values (or \'quit\'): ".format(5))
print("   Features: " + ", ".join(feature_names) + "\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit", "exit", "q"):
        print("Goodbye!")
        break
    if not raw:
        continue
    try:
        vals = [float(x.strip()) for x in raw.split(",")]
        if len(vals) != 5:
            print(f"   ⚠  Need exactly 5 values.  Got {len(vals)}.\n")
            continue
        show(predict(vals), vals)
    except ValueError:
        print("   ⚠  Numbers only, please.\n")
