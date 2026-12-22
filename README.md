# Retinal Disease Detection Using Deep Learning on OCT Images

## 1. Project Overview

This project implements a deep learning-based retinal
OCT image classification system using PyTorch.

The system classifies retinal OCT images into four categories:

- CNV - Choroidal Neovascularization
- DME - Diabetic Macular Edema
- DRUSEN - Drusen
- NORMAL - Normal Retinal Images

An interactive Streamlit dashboard provides image
classification, confidence scores, model performance
comparison, and Grad-CAM visualization.

## 2. Project Objectives

- Understand and explore retinal OCT images.
- Perform image preprocessing and augmentation.
- Develop a custom CNN using PyTorch.
- Implement transfer learning architectures.
- Optimize model performance using regularization.
- Evaluate models using classification metrics.
- Implement Grad-CAM for model explainability.
- Develop an interactive Streamlit application.

## 3. Dataset Information

Dataset: Kermany2017-OCT

Source:
https://huggingface.co/datasets/zacharielegault/Kermany2017-OCT

| Dataset | Number of Images |
|---|---:|
| Original Training Dataset | 108309 |
| Training Split | 85447 |
| Validation Split | 22862 |
| Test Dataset | 1000 |
| Total Images | 109309 |
| Number of Classes | 4 |

Patient-level splitting was implemented to prevent
patient overlap between training, validation, and
test datasets.

## 4. Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Pillow
- Hugging Face Datasets
- Streamlit
- Plotly
- Visual Studio Code
- Jupyter Notebook

## 5. Project Workflow

1. Dataset Collection and Understanding
2. Image Exploration and Preprocessing
3. Neural Network Fundamentals
4. Custom CNN Model Development
5. Pretrained Model Development
6. Model Optimization and Regularization
7. Model Evaluation
8. Model Explainability
9. Streamlit Application Development
10. Final Documentation and Deployment

## 6. Image Preprocessing

- Image dimension and quality analysis
- Image resizing to 224 x 224 pixels
- Aspect ratio preservation using padding
- Grayscale processing
- Three-channel conversion for pretrained models
- Image normalization
- Tensor conversion
- Training image augmentation

## 7. Model Architectures

- Custom CNN
- ResNet18
- VGG16
- MobileNetV2
- DenseNet121 Baseline
- DenseNet121 Fine-Tuned
- DenseNet121 Optimized

## 8. Model Optimization

The following techniques were explored:

- Transfer Learning
- Fine-Tuning
- Weighted Cross-Entropy Loss
- Adam Optimizer
- Dropout Regularization
- L2 Regularization
- Batch Normalization
- Hyperparameter Tuning
- Early Stopping

## 9. Model Performance

| Model | Validation Accuracy | Test Accuracy |
|---|---:|---:|
| Custom CNN | 72.00% | 37.50% |
| ResNet18 | 81.82% | 62.30% |
| VGG16 | 85.23% | 65.60% |
| MobileNetV2 | 84.71% | 71.00% |
| DenseNet121 Baseline | 86.95% | 65.50% |
| DenseNet121 Fine-Tuned | 88.87% | 70.90% |
| DenseNet121 Optimized | 91.95% | 63.70% |

Validation accuracy represents the highest recorded
validation accuracy during training.

The Custom CNN checkpoint was saved after the final
epoch rather than the highest-validation-accuracy epoch.

## 10. Selected Deployment Model

DenseNet121 Optimized was selected for deployment
based on its highest validation accuracy.

- Validation Accuracy: 91.95%
- Test Accuracy: 63.70%
- Macro Precision: 74.99%
- Macro Recall: 63.70%
- Macro F1-Score: 62.96%

MobileNetV2 achieved the highest observed test
accuracy of 71.00%.

The difference between validation and test performance
indicates a generalization limitation.

## 11. Model Explainability

Grad-CAM was implemented to visualize image regions
that influence model predictions.

The application displays:

- Original OCT Image
- Grad-CAM Heatmap
- Heatmap Overlay
- Predicted Category
- Model Confidence

Grad-CAM highlights model attention but does not
establish clinical correctness.

## 12. Streamlit Dashboard

The interactive dashboard includes five pages:

1. Home
2. Disease Prediction
3. Model Performance
4. Explainable AI
5. About Project

Dashboard Features:

- OCT image upload
- Disease classification
- Confidence score visualization
- Interactive model comparison
- Confusion matrix visualization
- Evaluation results download
- Grad-CAM visualization
- Adjustable heatmap opacity

## 13. Project Structure

- 01-08: Project implementation notebooks
- models/: Trained model checkpoints
- results/: Evaluation reports and visualizations
- app.py: Streamlit application
- dataset_utils.py: Reusable data preparation
- OCT_dataset.ipynb: Dataset loading notebook
- README.md: Project documentation
- requirements.txt: Project dependencies

## 14. Installation and Execution

Create a virtual environment:

```bash
python3 -m venv .venv
```

Activate the environment on macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Ensure the trained model checkpoint is available at:

models/densenet121_optimized_best.pth

Run the Streamlit application:

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal.

## 15. Potential Business Use Cases

- Retinal screening research
- Medical image classification research
- Medical education
- Explainable AI research
- Healthcare decision-support research

Clinical use would require further validation.

## 16. Project Limitations

- Limited generalization on unseen test images
- Class imbalance in training data
- Misclassification of retinal disease categories
- No independent external clinical validation
- Model confidence is not clinical certainty

## 17. Future Improvements

- Improve model generalization
- Explore advanced CNN architectures
- Improve minority-class classification
- Perform external dataset validation
- Evaluate probability calibration
- Improve model explainability

## 18. Conclusion

This project demonstrates an end-to-end deep learning
workflow for retinal OCT image classification,
including preprocessing, CNN development, transfer
learning, optimization, evaluation, explainability,
and interactive application development.

## 19. Medical Disclaimer

This project is developed for educational and research
purposes only. It is not intended for clinical diagnosis
or as a replacement for qualified medical professionals.