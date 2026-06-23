import joblib
import os

model_path = "models/xgb_model.pkl"
if os.path.exists(model_path):
    model = joblib.load(model_path)
    if hasattr(model, 'get_booster'):
        print(f"Model Feature Names: {model.get_booster().feature_names}")
    else:
        print("Model has no feature_names attribute.")
else:
    print("Model file not found.")
