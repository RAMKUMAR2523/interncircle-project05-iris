# InternCircle Project 05 — Iris Flower Classification Web App

An interactive Streamlit application that uses a trained Logistic Regression model to classify Iris flowers as setosa, versicolor or virginica from four measurements.

## Files
- `app.py` — Streamlit interface and prediction code.
- `train_model.py` — trains and evaluates the model, then saves `iris_model.joblib`.
- `iris_model.joblib` — saved model pipeline and feature/class names.
- `requirements.txt` — pinned Python package versions.
- `project05_iris_training.ipynb` — Google Colab training notebook.

## A. Train the model in Google Colab
1. Open https://colab.research.google.com/
2. Upload `project05_iris_training.ipynb`.
3. Select **Runtime → Run all**.
4. The notebook evaluates the model and downloads `iris_model.joblib` to your computer.
5. Keep this file for the GitHub upload.

The Iris dataset is built into scikit-learn, so no separate CSV file is required.

## B. Test locally on Windows (optional)
1. Extract this project folder.
2. Open Command Prompt in the extracted folder.
3. Run:
   ```bash
   py -m venv .venv
   .venv\Scripts\activate
   py -m pip install -r requirements.txt
   py train_model.py
   streamlit run app.py
   ```
4. Open the local address printed in the terminal, usually `http://localhost:8501`.

## C. Deploy free using Streamlit Community Cloud
1. Sign in to GitHub and create a public repository, for example `interncircle-project05-iris`.
2. Upload `app.py`, `iris_model.joblib`, and `requirements.txt` to the repository root. Include `train_model.py`, `README.md` and the notebook if desired.
3. Open https://share.streamlit.io/ and sign in with GitHub.
4. Choose **Create app**, select the repository and branch, and set the main file path to `app.py`.
5. Click **Deploy** and wait for the app to build.
6. Open the public app URL. Change the sliders and click **Classify flower**.
7. Take a screenshot showing the inputs and prediction.

## D. Submit to InternCircle
Submit all three items required by the learner guide:
1. Deployed Streamlit app URL.
2. GitHub repository URL.
3. Screenshot of a real prediction.

## Notes
The model is a learning example trained on scikit-learn's classic Iris dataset. The four inputs are sepal length, sepal width, petal length and petal width, measured in centimetres. The saved Pipeline includes scaling, so the app applies the same preprocessing used during training.
