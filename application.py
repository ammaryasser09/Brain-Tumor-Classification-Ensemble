import streamlit as st
import numpy as np
import onnxruntime as ort

@st.cache_resource
def load_models():
    dt_model = ort.InferenceSession(r"C:\Users\User\final_project\decisiontree.onnx")
    knn_model = ort.InferenceSession(r"C:\Users\User\final_project\knn(2).onnx")  
    lg_model = ort.InferenceSession(r"C:\Users\User\final_project\logreg.onnx")
    rf_model = ort.InferenceSession(r"C:\Users\User\final_project\randomforest.onnx")
    return dt_model, knn_model, lg_model, rf_model

dt_model, knn_model, lg_model, rf_model = load_models()

st.title("🧠 Brain Tumor Classification API")

st.write("This API predicts brain tumor presence from extracted image features.")

# Link to feature extractor Streamlit app
st.markdown(
    "[Extract Features from Image](https://brain-tumor-app-5ptwd8qqpjjmurwhbpxiyw.streamlit.app/)"
)

st.subheader("Enter Extracted Features:")

mean = st.number_input("Mean")
variance = st.number_input("Variance")
std = st.number_input("Standard Deviation")
entropy = st.number_input("Entropy")
skewness = st.number_input("Skewness")
kurtosis = st.number_input("Kurtosis")
contrast = st.number_input("Contrast")
energy = st.number_input("Energy")
asm = st.number_input("ASM")
homogeneity = st.number_input("Homogeneity")
dissimilarity = st.number_input("Dissimilarity")
correlation = st.number_input("Correlation")
coarseness = st.number_input("Coarseness")

if st.button("🔍 Predict"):
    features = np.array([[mean, variance, std, entropy, skewness, kurtosis,
                          contrast, energy, asm, homogeneity, dissimilarity,
                          correlation, coarseness]], dtype=np.float32)

    def predict(model, features):
        input_name = model.get_inputs()[0].name
        output_name = model.get_outputs()[0].name
        pred = model.run([output_name], {input_name: features})[0]

       
        if len(pred.shape) == 2 and pred.shape[1] > 1:
            return int(np.argmax(pred, axis=1)[0])
        else:
            return int(pred[0] > 0.5)

    dt_class = predict(dt_model, features)
    knn_class = predict(knn_model, features)
    lg_class = predict(lg_model, features)
    rf_class = predict(rf_model, features)

    st.write("### Predictions:")
    st.write(f"Decision Tree: {'✅ Brain Tumor Detected' if dt_class == 1 else '❌ No Brain Tumor'}")
    st.write(f"KNN: {'✅ Brain Tumor Detected' if knn_class == 1 else '❌ No Brain Tumor'}")
    st.write(f"Logistic Regression: {'✅ Brain Tumor Detected' if lg_class == 1 else '❌ No Brain Tumor'}")
    st.write(f"Random Forest: {'✅ Brain Tumor Detected' if rf_class == 1 else '❌ No Brain Tumor'}")
