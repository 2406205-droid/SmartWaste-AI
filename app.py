import gradio as gr
from ultralytics import YOLO
from PIL import Image

model = YOLO("best.pt")

def detect_waste(image):
    if image is None:
        return None, "Please upload an image."

    results = model.predict(source=image, conf=0.25, imgsz=640)
    annotated = results[0].plot()
    annotated = Image.fromarray(annotated[:, :, ::-1])

    if len(results[0].boxes) == 0:
        return annotated, "No waste detected."

    detections = []

    for box in results[0].boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0]) * 100
        name = model.names[class_id]

        detections.append(
            f"{name.capitalize()} - {confidence:.2f}% confidence"
        )

    return annotated, "\n".join(detections)


app = gr.Interface(
    fn=detect_waste,
    inputs=gr.Image(type="pil", label="Upload Waste Image"),
    outputs=[
        gr.Image(label="Detection Result"),
        gr.Textbox(label="Detected Waste", lines=6)
    ],
    title="SmartWaste AI - Waste Detection System",
    description="Upload an image to detect and classify waste.",
    submit_btn="Detect Waste"
)

if __name__ == "__main__":
    app.launch()
