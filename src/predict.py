import joblib
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "bangalore_house_price_model.pkl"

model = joblib.load(MODEL_PATH)


def predict_house_price(
    area_type, location, total_sqft, bath, balcony, bhk, is_ready_to_move
):
    input_data = pd.DataFrame(
        [
            {
                "area_type": area_type,
                "location": location,
                "total_sqft": total_sqft,
                "bath": bath,
                "balcony": balcony,
                "bhk": bhk,
                "is_ready_to_move": is_ready_to_move,
            }
        ]
    )

    predicted_price = model.predict(input_data)[0]
    return round(predicted_price, 2)


def format_prediction(price):
    return f"Predicted Price: ₹{price:.2f} lakhs"


if __name__ == "__main__":
    price = predict_house_price(
        area_type="Super built-up  Area",
        location="Whitefield",
        total_sqft=1200,
        bath=2,
        balcony=1,
        bhk=2,
        is_ready_to_move=1,
    )

    print(format_prediction(price))
