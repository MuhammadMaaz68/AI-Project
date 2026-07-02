from flask import Flask, render_template, request
from sqlalchemy import create_engine, Column, Integer, String, text
from sqlalchemy.orm import declarative_base, sessionmaker
from PIL import Image
import torch
from torchvision import models, transforms
import torch.nn as nn
import os
import json
import urllib.request

app = Flask(__name__)

# ==========================
# UPLOAD FOLDER
# ==========================
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# ==========================
# DATABASE (NEON POSTGRES)
# ==========================
engine = create_engine("postgresql DB here")
Base = declarative_base()
Session = sessionmaker(bind=engine)

class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True)
    image_name = Column(String)
    prediction = Column(String)
    category   = Column(String)
    confidence = Column(String)

class Analytics(Base):
    __tablename__ = "analytics"

    id = Column(Integer, primary_key=True)
    product_name = Column(String)
    count = Column(Integer)

Base.metadata.create_all(engine)

# ==========================
# MODEL LOAD
# ==========================

with open("classes.json", "r") as f:
    classes = json.load(f)

model = models.efficientnet_b0(weights=None)

model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    len(classes)
)

model.load_state_dict(
    torch.load(
        "fruit_veg_model.pth",
        map_location="cpu"
    )
)

model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Load labels
with open("classes.json", "r") as f:
    classes = json.load(f)

# ==========================
# ROUTES
# ==========================
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    file = request.files["image"]

    path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(path)

    img = Image.open(path).convert("RGB")

    input_tensor = transform(img)
    input_batch = input_tensor.unsqueeze(0)

    with torch.no_grad():
        output = model(input_batch)

    probabilities = torch.nn.functional.softmax(output[0], dim=0)

    confidence, index = torch.max(probabilities, 0)

    label = classes[index.item()]
    confidence = round(confidence.item() * 100, 2)

    session = Session()

    product = session.execute(
        text("SELECT category FROM products WHERE LOWER(name)=:name"),
        {"name": label.lower()}
        ).fetchone()

    category = product[0] if product else "Unknown"


    # ==========================
    # SAVE PREDICTION
    # ==========================
    session.add(Prediction(
        image_name=file.filename,
        prediction=label,
        category=category,
        confidence=f"{confidence}%",
    ))

    # ==========================
    # UPDATE ANALYTICS
    # ==========================
    analytics_row = session.query(Analytics).filter_by(
        product_name=label
    ).first()

    if analytics_row:
        analytics_row.count += 1
    else:
        session.add(Analytics(
            product_name=label,
            count=1
        ))

    session.commit()

    return render_template(
        "result.html",
        prediction=label,
        category=category,
        confidence=confidence,
    )


@app.route("/history")
def history():

    session = Session()
    records = session.query(Prediction).all()

    html = "<h2>Prediction History</h2>"

    for r in records:
        html += f"<p>{r.image_name} | {r.prediction} | {r.confidence}</p>"

    return html


if __name__ == "__main__":
    app.run(debug=True)