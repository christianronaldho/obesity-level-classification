# Obesity Level Classification

A machine learning coursework project comparing Random Forest and XGBoost on labeled obesity-level data. The Streamlit interface loads the XGBoost pipeline for demonstration.

## Results

| Model | Test accuracy recorded in the coursework |
| --- | ---: |
| Random Forest | 89.57% |
| XGBoost | 90.44% |

The original split was stratified with a 20% test set and seed 42. See [model_info.json](model_info.json). This is an educational model for labeled dataset categories.

## Run locally

Use Python 3.11. The training script regenerates the serialized artifacts for the installed runtime.

```bash
python -m pip install -r requirements.txt
python model.py
python -m streamlit run app.py
```

## Files

- `model.py` preprocesses categorical and numeric inputs, trains both models and exports the XGBoost pipeline.
- `app.py` serves the Streamlit workflow.
- `obesity_level.csv` is the original coursework dataset used by this project.

Developed as a team project. The reported figures are from the coursework run.
