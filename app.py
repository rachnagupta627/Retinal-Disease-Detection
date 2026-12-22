
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import torch.nn.functional as F
import torch
import torch.nn as nn
import pandas as pd
import plotly.express as px

from torchvision import models, transforms
from PIL import Image, ImageOps
from pathlib import Path
from huggingface_hub import hf_hub_download


# Page configuration
st.set_page_config(
    page_title="Retinal Disease Detection",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Model configuration
BASE_DIR = Path(__file__).resolve().parent

HF_REPO_ID = "GuptaRachna/Retinal-Disease-Detection"
MODEL_FILENAME = "densenet121_optimized_best.pth"

MODEL_PATH = (
    BASE_DIR / "models" /
    MODEL_FILENAME
)

CLASS_NAMES = ["CNV", "DME", "DRUSEN", "NORMAL"]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)


# Ensure checkpoint exists locally (download from Hugging Face if missing)
def get_model_path():
    if MODEL_PATH.exists():
        return MODEL_PATH

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    downloaded_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=MODEL_FILENAME,
        local_dir=str(MODEL_PATH.parent)
    )
    return Path(downloaded_path)


# Load trained model
@st.cache_resource
def load_model():

    checkpoint_path = get_model_path()

    model = models.densenet121(weights=None)

    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(1024, 4)
    )

    model.load_state_dict(
        torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )
    )

    model = model.to(DEVICE)
    model.eval()

    return model


# Image preprocessing
def preprocess_image(image):

    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),

        transforms.Lambda(
            lambda img: ImageOps.pad(
                img, (224, 224), color=0
            )
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return transform(image).unsqueeze(0).to(DEVICE)


# Disease prediction
def predict_image(model, image):

    image_tensor = preprocess_image(image)

    with torch.inference_mode():

        outputs = model(image_tensor)

        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted = torch.max(
            probabilities, dim=1
        )

    return (
        CLASS_NAMES[predicted.item()],
        confidence.item() * 100,
        probabilities[0].cpu().numpy() * 100
    )


# Sidebar navigation
st.sidebar.title("👁️ Retinal AI")

st.sidebar.caption("Deep Learning on OCT Images")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Disease Prediction",
        "Model Performance",
        "Explainable AI",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "AI-powered retinal OCT analysis "
    "for research and educational purposes. "
    "Not intended for clinical diagnosis."
)


# Home Page
if page == "Home":

    st.title("Retinal Disease Detection")
    st.subheader("Using Deep Learning on OCT Images")

    st.write(
        "An interactive deep learning application "
        "for retinal OCT image classification."
    )

    st.divider()

    st.subheader("Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Original Training Dataset", "108,309")
    col2.metric("Test Images", "1,000")
    col3.metric("Classification Categories", "4")
    col4.metric("Model Configurations", "7")

    st.divider()

    st.subheader("Dataset Split")

    col1, col2, col3 = st.columns(3)

    col1.metric("Training Images", "85,447")
    col2.metric("Validation Images", "22,862")
    col3.metric("Test Images", "1,000")

    st.divider()

    st.subheader("Disease Categories")

    col1, col2 = st.columns(2)

    with col1:
        st.info("CNV — Choroidal Neovascularization")
        st.info("DME — Diabetic Macular Edema")

    with col2:
        st.info("DRUSEN — Retinal Deposits")
        st.info("NORMAL — Normal Retina")

    st.divider()

    st.subheader("Selected Deployment Model")

    st.write("Optimized DenseNet121")

    col1, col2 = st.columns(2)

    col1.metric("Validation Accuracy", "91.95%")
    col2.metric("Test Accuracy", "63.70%")

    st.warning(
        "The validation-test accuracy gap indicates "
        "limited model generalization."
    )


# Disease Prediction Page
elif page == "Disease Prediction":

    st.title("OCT Disease Prediction")

    try:
        model = load_model()

        st.success("Trained model loaded successfully.")

        st.caption(f"Processing Device: {DEVICE}")

    except Exception as e:

        st.error(f"Model loading failed: {e}")
        st.stop()

    uploaded_file = st.file_uploader(
        "Upload Retinal OCT Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        try:
            image = Image.open(uploaded_file).convert("L")

        except Exception:

            st.error("Invalid or corrupted image.")
            st.stop()

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Uploaded OCT Image")

            st.image(
                image,
                caption="Original OCT Image",
                width=400
            )

        with col2:

            st.subheader("Prediction")

            if st.button(
                "Predict Disease",
                type="primary"
            ):

                try:

                    with st.spinner("Analyzing OCT image..."):

                        disease, confidence, probabilities = (
                            predict_image(model, image)
                        )

                    st.metric(
                        "Predicted Category",
                        disease
                    )

                    st.metric(
                        "Model Confidence",
                        f"{confidence:.2f}%"
                    )

                    probability_df = pd.DataFrame({
                        "Disease": CLASS_NAMES,
                        "Probability (%)": probabilities
                    })

                    fig = px.bar(
                        probability_df,
                        x="Disease",
                        y="Probability (%)",
                        color="Disease",
                        title="Class-wise Prediction Scores",
                        text_auto=".2f"
                    )

                    fig.update_yaxes(range=[0, 100])

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                except Exception as e:

                    st.error(f"Prediction failed: {e}")

        st.warning(
            "Model confidence does not guarantee "
            "prediction correctness. "
            "For educational purposes only."
        )


# Model Performance Page

# Model Performance Page
elif page == "Model Performance":

    st.title("Model Performance Analysis")

    st.write(
        "Interactive comparison of trained "
        "deep learning models on unseen test data."
    )

    results_path = (
        BASE_DIR / "results" /
        "test_evaluation_results.csv"
    )

    if not results_path.exists():
        st.error("Evaluation results file not found.")
        st.stop()

    df = pd.read_csv(results_path)

    st.divider()

    # Evaluation metric selection
    metric = st.selectbox(
        "Select Evaluation Metric",
        [
            "Accuracy (%)",
            "Precision (%)",
            "Recall (%)",
            "F1-Score (%)"
        ]
    )

    # Model selection
    selected_models = st.multiselect(
        "Select Models for Comparison",
        options=df["Model"].tolist(),
        default=df["Model"].tolist()
    )

    filtered_df = df[
        df["Model"].isin(selected_models)
    ].copy()

    if filtered_df.empty:
        st.warning("Please select at least one model.")
        st.stop()

    filtered_df = filtered_df.sort_values(
        metric,
        ascending=False
    )

    # Performance summary
    best_model = filtered_df.iloc[0]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Selected Models",
        len(filtered_df)
    )

    col2.metric(
        "Best Model for Selected Metric",
        best_model["Model"]
    )

    col3.metric(
        f"Highest {metric}",
        f"{best_model[metric]:.2f}%"
    )

    st.divider()

    # Interactive comparison chart
    st.subheader("Model Performance Comparison")

    fig = px.bar(
        filtered_df,
        x=metric,
        y="Model",
        color="Model",
        orientation="h",
        text_auto=".2f",
        title=f"Model Comparison — {metric}"
    )

    fig.update_xaxes(range=[0, 100])

    fig.update_yaxes(
        autorange="reversed"
    )

    fig.update_layout(
        showlegend=False,
        height=500
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # All evaluation metrics
    st.subheader("Overall Evaluation Metrics")

    metrics = [
        "Accuracy (%)",
        "Precision (%)",
        "Recall (%)",
        "F1-Score (%)"
    ]

    comparison_df = filtered_df.melt(
        id_vars="Model",
        value_vars=metrics,
        var_name="Metric",
        value_name="Score"
    )

    fig2 = px.bar(
        comparison_df,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        title="Overall Model Performance"
    )

    fig2.update_yaxes(range=[0, 100])

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    st.divider()

    # Evaluation results table
    st.subheader("Detailed Evaluation Results")

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

    # Download results
    st.download_button(
        label="Download Evaluation Results",
        data=filtered_df.to_csv(index=False),
        file_name="model_evaluation_results.csv",
        mime="text/csv"
    )

    st.divider()

    # Confusion matrices
    st.subheader("Confusion Matrix Analysis")

    confusion_path = (
        BASE_DIR / "results" /
        "confusion_matrices.png"
    )

    if confusion_path.exists():

        st.image(
            str(confusion_path),
            caption="Confusion matrices of trained models",
            use_container_width=True
        )

    else:
        st.info("Confusion matrix image not found.")

    st.divider()

    # Deployment model performance
    st.subheader("Selected Deployment Model")

    st.write("Optimized DenseNet121")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Validation Accuracy",
        "91.95%"
    )

    col2.metric(
        "Test Accuracy",
        "63.70%"
    )

    col3.metric(
        "Generalization Gap",
        "28.25 pp"
    )

    st.info(
        "Optimized DenseNet121 was selected based "
        "on validation performance."
    )

    st.warning(
        "MobileNetV2 achieved the highest test accuracy. "
        "The selected deployment model shows limited "
        "generalization on unseen test data."
    )



# Explainable AI Page

# Explainable AI Page
elif page == "Explainable AI":

    st.title("Model Explainability — Grad-CAM")

    st.write(
        "Visualize the retinal image regions "
        "that influence model predictions."
    )

    # Load trained model
    try:
        model = load_model()

        st.success("Trained model loaded successfully.")

    except Exception as e:
        st.error(f"Model loading failed: {e}")
        st.stop()

    # Grad-CAM function
    def generate_gradcam(model, image_tensor):

        activations = {}
        gradients = {}

        target_layer = model.features.norm5

        def forward_hook(module, inputs, output):

            activations["value"] = output

            def save_gradient(grad):
                gradients["value"] = grad

            output.register_hook(save_gradient)

        handle = target_layer.register_forward_hook(
            forward_hook
        )

        try:

            with torch.enable_grad():

                image_tensor = (
                    image_tensor.detach()
                    .requires_grad_(True)
                )

                model.zero_grad(set_to_none=True)

                outputs = model(image_tensor)

                probabilities = torch.softmax(
                    outputs, dim=1
                )

                predicted_class = (
                    outputs.argmax(dim=1).item()
                )

                confidence = (
                    probabilities[0, predicted_class]
                    .item() * 100
                )

                outputs[0, predicted_class].backward()

                activation = activations["value"].detach()

                gradient = gradients["value"].detach()

                weights = gradient.mean(
                    dim=(2, 3),
                    keepdim=True
                )

                cam = (weights * activation).sum(
                    dim=1,
                    keepdim=True
                )

                cam = F.relu(cam)

                cam = F.interpolate(
                    cam,
                    size=(224, 224),
                    mode="bilinear",
                    align_corners=False
                )

                cam = cam.squeeze().cpu().numpy()

                cam = (
                    (cam - cam.min()) /
                    (cam.max() - cam.min() + 1e-8)
                )

                return (
                    cam,
                    CLASS_NAMES[predicted_class],
                    confidence
                )

        finally:
            handle.remove()
            model.zero_grad(set_to_none=True)

    # Image upload
    uploaded_file = st.file_uploader(
        "Upload OCT Image for Grad-CAM",
        type=["jpg", "jpeg", "png"],
        key="gradcam_upload"
    )

    if uploaded_file is not None:

        try:
            image = Image.open(
                uploaded_file
            ).convert("L")

        except Exception:
            st.error("Invalid or corrupted image.")
            st.stop()

        original_image = ImageOps.pad(
            image,
            (224, 224),
            color=0
        )

        st.image(
            original_image,
            caption="Uploaded OCT Image",
            width=300
        )

        # Identify the current uploaded image
        image_id = uploaded_file.getvalue()

        if st.session_state.get("gradcam_image_id") != image_id:

            st.session_state.pop("gradcam_result", None)

            st.session_state["gradcam_image_id"] = image_id

        # Generate Grad-CAM
        if st.button(
            "Generate Grad-CAM",
            type="primary"
        ):

            try:

                with st.spinner("Generating Grad-CAM..."):

                    image_tensor = preprocess_image(image)

                    result = generate_gradcam(
                        model,
                        image_tensor
                    )

                    st.session_state["gradcam_result"] = result

            except Exception as e:

                st.session_state.pop("gradcam_result", None)

                st.error(f"Grad-CAM failed: {e}")

        # Display saved Grad-CAM result
        if "gradcam_result" in st.session_state:

            heatmap, predicted_class, confidence = (
                st.session_state["gradcam_result"]
            )

            st.divider()

            col1, col2 = st.columns(2)

            col1.metric(
                "Predicted Category",
                predicted_class
            )

            col2.metric(
                "Model Confidence",
                f"{confidence:.2f}%"
            )

            st.subheader("Interactive Visualization")

            # Heatmap transparency control
            alpha = st.slider(
                "Heatmap Opacity",
                min_value=0.0,
                max_value=1.0,
                value=0.4,
                step=0.05
            )

            # Convert heatmap into RGB
            heatmap_rgb = plt.get_cmap("jet")(
                heatmap
            )[:, :, :3]

            original_rgb = (
                np.array(
                    original_image.convert("RGB")
                ).astype(np.float32) / 255.0
            )

            # Create overlay
            overlay = np.clip(
                (1 - alpha) * original_rgb +
                alpha * heatmap_rgb,
                0,
                1
            )

            col1, col2, col3 = st.columns(3)

            with col1:

                st.subheader("Original Image")

                st.image(
                    original_image,
                    use_container_width=True
                )

            with col2:

                st.subheader("Grad-CAM Heatmap")

                st.image(
                    (heatmap_rgb * 255).astype(np.uint8),
                    use_container_width=True
                )

            with col3:

                st.subheader("Grad-CAM Overlay")

                st.image(
                    (overlay * 255).astype(np.uint8),
                    use_container_width=True
                )

            st.divider()

            st.subheader("Heatmap Interpretation")

            st.markdown("""
            - **Red and Yellow:** Higher relative activation.
            - **Green:** Moderate relative activation.
            - **Blue:** Lower relative activation.
            """)

            if np.max(heatmap) <= 1e-8:
                st.info(
                    "No positive Grad-CAM activation "
                    "was detected for this prediction."
                )

            st.warning(
                "Grad-CAM highlights regions influencing "
                "the model prediction. It does not provide "
                "precise disease localization or clinical "
                "confirmation."
            )




# About Project Page

# About Project Page
elif page == "About Project":

    st.title("About the Project")

    st.subheader(
        "Retinal Disease Detection Using "
        "Deep Learning on OCT Images"
    )

    st.divider()

    # Project Objective
    st.header("1. Project Objective")

    st.write("""
    The objective of this project is to develop
    a deep learning system that classifies retinal
    OCT images into four categories: CNV, DME,
    DRUSEN, and NORMAL.

    The project explores custom CNN architectures,
    transfer learning, model optimization,
    evaluation, and explainable AI.
    """)

    st.divider()

    # Business Use Cases
    st.header("2. Potential Business Use Cases")

    with st.expander("Healthcare Decision Support"):
        st.write("""
        Explore AI-assisted retinal image analysis
        as a potential decision-support system
        after appropriate clinical validation.
        """)

    with st.expander("Retinal Screening Research"):
        st.write("""
        Investigate automated classification of
        retinal OCT images for screening research.
        """)

    with st.expander("Medical Education"):
        st.write("""
        Help students understand retinal OCT
        classification and deep learning predictions.
        """)

    with st.expander("Explainable AI Research"):
        st.write("""
        Study model behavior using Grad-CAM
        visualizations and identify prediction errors.
        """)

    st.divider()

    # Dataset Information
    st.header("3. Dataset Information")

    st.write("Dataset: Kermany2017-OCT")
    st.write("Source: Hugging Face")
    st.write("Image Type: Retinal OCT Images")
    st.write("Input Image Size: 224 × 224")

    col1, col2, col3 = st.columns(3)

    col1.metric("Training Images", "85,447")
    col2.metric("Validation Images", "22,862")
    col3.metric("Test Images", "1,000")

    st.write("""
    A patient-level split was used to prevent
    patient overlap between training, validation,
    and test datasets.
    """)

    st.divider()

    # Project Workflow
    st.header("4. Project Workflow")

    workflow = [
        "Dataset Collection and Understanding",
        "Image Exploration and Preprocessing",
        "Neural Network Fundamentals",
        "Custom CNN Model Development",
        "Pretrained Model Development",
        "Model Optimization and Regularization",
        "Model Evaluation",
        "Model Explainability using Grad-CAM",
        "Streamlit Dashboard Development",
        "Final Documentation and Deployment"
    ]

    for i, step in enumerate(workflow, start=1):
        st.write(f"{i}. {step}")

    st.divider()

    # Model Architectures
    st.header("5. Model Architectures")

    model_data = pd.DataFrame({
        "Model Configuration": [
            "Custom CNN",
            "ResNet18",
            "VGG16",
            "MobileNetV2",
            "DenseNet121 Baseline",
            "DenseNet121 Fine-Tuned",
            "DenseNet121 Optimized"
        ],
        "Approach": [
            "Training from Scratch",
            "Transfer Learning",
            "Transfer Learning",
            "Transfer Learning",
            "Feature Extraction",
            "Fine-Tuning",
            "Optimization and Regularization"
        ]
    })

    st.dataframe(
        model_data,
        hide_index=True,
        use_container_width=True
    )

    st.divider()

    # Selected Model
    st.header("6. Selected Deployment Model")

    st.subheader("Optimized DenseNet121")

    col1, col2, col3 = st.columns(3)

    col1.metric("Validation Accuracy", "91.95%")
    col2.metric("Test Accuracy", "63.70%")
    col3.metric("Generalization Gap", "28.25 pp")

    st.write("""
    Optimized DenseNet121 was selected based on
    its validation performance.

    MobileNetV2 achieved the highest observed
    test accuracy of 71.00%.
    """)

    st.markdown(
        "**Trained Model Checkpoints (Hugging Face):** "
        "[GuptaRachna/Retinal-Disease-Detection]"
        "(https://huggingface.co/GuptaRachna/Retinal-Disease-Detection)"
    )

    st.divider()

    # Technologies Used
    st.header("7. Technologies Used")

    technology_data = pd.DataFrame({
        "Technology": [
            "Python",
            "NumPy",
            "Pandas",
            "PyTorch",
            "Torchvision",
            "Scikit-learn",
            "Matplotlib",
            "Seaborn",
            "Plotly",
            "Streamlit",
            "Hugging Face",
            "Visual Studio Code"
        ],
        "Purpose": [
            "Programming",
            "Numerical Operations",
            "Data Analysis",
            "Deep Learning",
            "Image Processing and Pretrained Models",
            "Model Evaluation",
            "Visualization",
            "Statistical Visualization",
            "Interactive Charts",
            "Application Development",
            "Dataset Collection",
            "Development Environment"
        ]
    })

    st.dataframe(
        technology_data,
        hide_index=True,
        use_container_width=True
    )

    st.divider()

    # Model Limitations
    st.header("8. Model Limitations")

    st.markdown("""
    - Limited generalization on unseen test images.
    - Large validation-test accuracy gap.
    - Frequent misclassification of DME and DRUSEN as CNV.
    - High confidence does not guarantee correctness.
    - Grad-CAM does not provide precise disease localization.
    - The model has not undergone clinical validation.
    """)

    st.divider()

    # Future Improvements
    st.header("9. Future Improvements")

    st.markdown("""
    - Improve generalization using diverse datasets.
    - Explore improved class balancing techniques.
    - Perform additional hyperparameter optimization.
    - Evaluate model confidence calibration.
    - Validate performance on independent OCT datasets.
    - Improve image quality and input validation.
    - Explore deployment after appropriate validation.
    """)

    st.divider()

    # Conclusion
    st.header("10. Conclusion")

    st.write("""
    This project demonstrates an end-to-end deep
    learning workflow for retinal OCT classification,
    including model development, optimization,
    evaluation, explainability, and interactive
    application development.
    """)

    st.warning("""
    Medical Disclaimer:

    This application is developed for educational
    and research purposes only.

    It must not be used for clinical diagnosis
    or as a replacement for medical professionals.
    """)
