from flask import Flask, render_template, request, jsonify, Response
import torch
from torchvision import transforms
from PIL import Image
import io
import os
import cv2
import numpy as np
from model import get_resnet50_model  # your model factory from training scripts

app = Flask(__name__)
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0

# ---------- Config ----------
MODEL_PATH = os.path.join(
    "model", "best_resnet50_gtsrb_finetuned.pth")  # adjust if needed
NUM_CLASSES = 43
CONF_THRESHOLD = 0.60
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------- Class names ----------
classes = [
    "Speed limit (20km/h)", "Speed limit (30km/h)", "Speed limit (50km/h)",
    "Speed limit (60km/h)", "Speed limit (70km/h)", "Speed limit (80km/h)",
    "End of speed limit (80km/h)", "Speed limit (100km/h)", "Speed limit (120km/h)",
    "No passing", "No passing for vehicles over 3.5 metric tons",
    "Right-of-way at the next intersection", "Priority road", "Yield", "Stop",
    "No vehicles", "Vehicles over 3.5 metric tons prohibited", "No entry",
    "General caution", "Dangerous curve to the left", "Dangerous curve to the right",
    "Double curve", "Bumpy road", "Slippery road", "Road narrows on the right",
    "Road work", "Traffic signals", "Pedestrians", "Children crossing",
    "Bicycles crossing", "Beware of ice/snow", "Wild animals crossing",
    "End of all speed and passing limits", "Turn right ahead", "Turn left ahead",
    "Ahead only", "Go straight or right", "Go straight or left", "Keep right",
    "Keep left", "Roundabout mandatory", "End of no passing",
    "End of no passing by vehicles over 3.5 metric tons"
]

# ---------- Preprocessing ----------
IM_SIZE = 224
imagenet_mean = [0.485, 0.456, 0.406]
imagenet_std = [0.229, 0.224, 0.225]

to_tensor_and_norm = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=imagenet_mean, std=imagenet_std)
])


def preprocess_pil_image(img: Image.Image):
    img = img.convert("RGB")
    w, h = img.size
    if w == 0 or h == 0:
        raise ValueError("Invalid image")

    if w > h:
        new_w, new_h = IM_SIZE, int(h * (IM_SIZE / w))
    else:
        new_h, new_w = IM_SIZE, int(w * (IM_SIZE / h))
    img_resized = img.resize((new_w, new_h), Image.BILINEAR)

    new_img = Image.new("RGB", (IM_SIZE, IM_SIZE), (0, 0, 0))
    paste_x = (IM_SIZE - new_w) // 2
    paste_y = (IM_SIZE - new_h) // 2
    new_img.paste(img_resized, (paste_x, paste_y))

    tensor = to_tensor_and_norm(new_img)
    return tensor.unsqueeze(0)


# ---------- Load Model ----------
model = get_resnet50_model(num_classes=NUM_CLASSES,
                           pretrained=False, freeze_layers=False)
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found at {MODEL_PATH}")

state = torch.load(MODEL_PATH, map_location=DEVICE)
if isinstance(state, dict):
    try:
        model.load_state_dict(state["model_state_dict"])
    except Exception:
        model.load_state_dict(state)
else:
    model = state

model = model.to(DEVICE)
model.eval()

# ---------- Prediction ----------


def predict_image_bytes(image_bytes):
    pil_img = Image.open(io.BytesIO(image_bytes))
    input_tensor = preprocess_pil_image(pil_img).to(DEVICE)
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        conf, pred = torch.max(probs, 1)
    return int(pred.item()), float(conf.item())


def predict_frame(frame):
    # Convert OpenCV frame (BGR) -> PIL
    pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    input_tensor = preprocess_pil_image(pil_img).to(DEVICE)
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        conf, pred = torch.max(probs, 1)
    return int(pred.item()), float(conf.item())

# ---------- Flask Routes ----------


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    img_bytes = file.read()
    pred_idx, conf = predict_image_bytes(img_bytes)
    if conf < CONF_THRESHOLD:
        return jsonify({"label": "No traffic sign detected 🚫", "confidence": round(conf*100, 2)})
    return jsonify({"label": classes[pred_idx], "confidence": round(conf*100, 2)})

    # Dummy
    # return jsonify({"label": "🚦 Traffic Sign Placeholder", "confidence": 70.0})

# ---------- Live Webcam ----------


camera_active = False


def generate_frames():
    global camera_active
    cap = cv2.VideoCapture(0)
    camera_active = True
    while camera_active:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.resize(frame, (640, 480))
        pred_idx, conf = predict_frame(frame)
        label = "No traffic sign detected 🚫"
        color = (0, 0, 255)
        if conf >= CONF_THRESHOLD:
            label = f"{classes[pred_idx]} ({conf*100:.1f}%)"
            color = (0, 255, 0)

        cv2.putText(frame, label, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    cap.release()
    camera_active = False


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route("/stop_camera", methods=["POST"])
def stop_camera():
    global camera_active
    camera_active = False
    return jsonify({"status": "stopped"})


# ---------- Run ----------
if __name__ == "__main__":
    app.run(debug=True)
