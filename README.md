# Titanic Survival Predictor (Streamlit)

An interactive web app that predicts the chance a Titanic passenger survived, based on ticket class, sex, age and fare.

- **Model:** Decision tree (max_depth=4), about 80% accuracy on unseen test data (baseline 59%).
- **Data:** Titanic dataset from seaborn (714 passengers with known age).
- **Built with:** Python, scikit-learn, joblib, Streamlit.

## Run locally
```
pip install -r requirements.txt
python train_model.py   # only needed to recreate model.joblib (also needs: pip install seaborn)
streamlit run app.py
```

## Files
- `app.py` - Streamlit interface
- `train_model.py` - trains and saves the model
- `model.joblib` - saved model
- `requirements.txt` - pinned packages

*An educational project about a historical dataset. Not advice. No personal data is collected.*
