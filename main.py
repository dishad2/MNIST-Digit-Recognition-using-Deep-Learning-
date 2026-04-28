import streamlit as st
from streamlit_drawable_canvas import st_canvas
import torch
import torch.nn as nn
from PIL import Image
import numpy as np

# Model Architecture
class ModernDigitModel(nn.Module):
    def __init__(self):
        super(ModernDigitModel, self).__init__()
        self.network = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 10)
        )

    def forward(self, x): 
        return self.network(x)

st.title("Handwritten Digit Recognition")

# Loading Model
@st.cache_resource
def load_my_model():
    model = ModernDigitModel()
    try:
        model.load_state_dict(torch.load("digit_model.pth", map_location=torch.device('cpu')))
        model.eval()
        return model
    except Exception as e:
        st.error(f"Could not load model: {e}")
        return None

model = load_my_model()

# Canvas Setup
st.write("Draw a digit (0-9) inside the box:")
canvas_result = st_canvas(
    fill_color="rgba(0, 0, 0, 0)", 
    stroke_width=20, 
    stroke_color="#FFFFFF",
    background_color="#000000", 
    height=280, 
    width=280, 
    drawing_mode="freedraw", 
    key="canvas",
)

# Prediction Logic
if canvas_result.json_data is not None and len(canvas_result.json_data["objects"]) > 0:
    
    # Process image
    img = Image.fromarray(canvas_result.image_data.astype('uint8')).convert('L')
    img = img.resize((28, 28))
    
    # Normalization (0.0 to 1.0)
    img_array = np.array(img).astype('float32') / 255.0
    img_tensor = torch.FloatTensor(img_array).unsqueeze(0).unsqueeze(0)

    if model:
        with torch.no_grad():
            logits = model(img_tensor)
            probs = torch.nn.functional.softmax(logits, dim=1)
            conf_score, prediction = torch.max(probs, 1)

        c1, c2 = st.columns(2)
        c1.metric("Predicted Digit", prediction.item())
        c2.metric("Confidence", f"{conf_score.item()*100:.1f}%")
        st.progress(conf_score.item())
else:
    st.info("Waiting for you to draw something...")
    st.write("---")
    st.write("Tip: If accuracy is low, draw clearly and centered.")
