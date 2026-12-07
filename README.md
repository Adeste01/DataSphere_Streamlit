# NusaInsight

**NusaInsight** is an interactive **AI & Data Science** web application built with Streamlit for the Final Semester Project (TAS) in *Artificial Intelligence*, Master of Data Science, Universitas Kristen Satya Wacana (UKSW).

## Core Features

1. **Home — Location-Based Real-Time Dashboard & Automatic System Status**
   - Opt-in **Browser Geolocation API** detection (Streamlit Custom Component v2) with explicit user permission — never assumes the Streamlit server location.
   - Single consistent primary location reference (**City / Regency**, paired with **Province / Region** and **Country**) covering 33 Indonesian locations plus global search via **Open-Meteo Geocoding API**.
   - Live weather and air-quality observations (**PM2.5, PM10, O₃, NO₂, CO, US AQI**) from **Open-Meteo Public APIs**, with 48-hour historical vs. forecast trends, multi-city regional comparison, 7-day forecast, and manual **Refresh Data**.
   - **Automatic System Status** checks (cached) for MongoDB Atlas, Open-Meteo Public API, Groq AI (via lightweight `models.list`), and Streamlit Runtime — no manual connection test button required.
2. **Dataset Explorer & Custom CSV Upload**
   - 8 built-in datasets (4 scikit-learn + 4 UCI Machine Learning Repository) plus user-uploaded CSV datasets stored in MongoDB Atlas.
   - Automated data quality audits: missing values (including `?` placeholders), complete records, duplicate rows, and **1.5 × IQR** outlier detection.
   - Feature distributions, Pearson correlation heatmaps, CSV download, and validated CSV uploads (up to 20 MB, 50,000 rows, 100 columns).
3. **Machine Learning & Deep Learning Lab**
   - **Regression:** Linear, Ridge, Lasso, Decision Tree, Random Forest (`MAE`, `MSE`, `RMSE`, `R²`).
   - **Classification:** Logistic Regression, Decision Tree, Random Forest (`Accuracy`, Weighted `Precision`/`Recall`/`F1-score`, Confusion Matrix, Classification Report).
   - **Clustering:** K-Means with **2D PCA** (`Inertia`, `Silhouette Score`, PCA Explained Variance).
   - **Deep Learning (ANN):** Lightweight feedforward Artificial Neural Networks (`MLPClassifier` / `MLPRegressor`) restricted to suitable datasets (Breast Cancer, California Housing, Wine Quality, Bank Marketing, and compatible custom CSVs ≥500 rows) with genuine per-epoch training & validation loss/accuracy/R² curves.
   - **MongoDB & Retraining:** Retraining pipelines saved as compressed `.joblib` artifacts in MongoDB GridFS (`model_artifacts`) with run logs in `training_logs`.
4. **Community Hub with Verified Comment Deletion**
   - Public comments, replies, likes/dislikes, search, sorting, XSS-safe HTML escaping, and rule-based sentiment analysis.
   - **Permanent MongoDB Atlas comment deletion** (`_id` / `ObjectId`) with confirmation modal for authenticated **Administrators** (via Streamlit Secrets) and verified **Comment Authors** (via browser cookie `owner_id`, safely preserved across refreshes).
5. **AI Assistant (Groq LLM)**
   - Interactive Data Science and Machine Learning tutor powered by Groq Chat Completions API (`openai/gpt-oss-120b` default).
6. **About & Methodology**
   - Source-verified documentation of datasets, analytical methods, Mermaid system architecture, limitations, future development, and team acknowledgements.

## Active Project Structure

| File | Responsibility |
|---|---|
| `app.py` | Main entrypoint, sidebar navigation, Dataset Explorer, ML/DL Lab, Community Hub, About & Methodology |
| `home_dashboard.py` | Home dashboard (dynamic KPIs, location-based real-time monitor, automatic System Status, recent MongoDB activity) |
| `realtime_data.py` | Browser Geolocation CCv2 component, Indonesian location catalog, Open-Meteo Weather/AQI/Geocoding & reverse geocoding |
| `deep_learning_lab.py` | Lightweight feedforward ANN (`MLPClassifier` / `MLPRegressor`), dataset suitability audit, epoch curves, and test evaluation |
| `data_utils.py` | Shared MongoDB client, UTC/UTC+7 timestamps, data validation & IQR outliers, leakage-free pipelines, sentiment, and admin auth |
| `custom_dataset_manager.py` | CSV delimiter detection, validation, and MongoDB Atlas persistence for custom user datasets |
| `mongodb_retraining.py` | MongoDB & Retraining workspace (read/write tests, collection inspector, GridFS model persistence) |
| `ai_assistant.py` | Groq LLM conversational Data Science tutor |
| `.streamlit/config.toml` | Unified NusaInsight Navy–Teal theme, typography, sidebar, and dataframe styling |
| `.streamlit/secrets.example.toml` | Template for MongoDB, Groq, and Community Administrator Secrets |

## Running Locally

```bash
python -m venv .venv
```

Activate the virtual environment (Windows: `.venv\Scripts\activate`, macOS/Linux: `source .venv/bin/activate`), then run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Secrets Configuration (`.streamlit/secrets.toml` & Streamlit Cloud)

Copy `.streamlit/secrets.example.toml` to `.streamlit/secrets.toml` (or add to **Streamlit Community Cloud → Settings → Secrets**):

```toml
mongo_uri = "mongodb+srv://USERNAME:PASSWORD@CLUSTER.mongodb.net/?retryWrites=true&w=majority"
mongo_database = "datasphere"

GROQ_API_KEY = "gsk_your_groq_api_key_here"
GROQ_MODEL = "openai/gpt-oss-120b"

# Community Hub Administrator Moderation (SHA-256 hash recommended)
ADMIN_USERNAME = "admin"
ADMIN_PASSWORD_HASH = "your_sha256_hex_digest"
```

Generate a SHA-256 hash for your admin password:

```bash
python -c "import hashlib; print(hashlib.sha256(b'YourStrongPassword').hexdigest())"
```

## Contributors
- [Adeste01](https://github.com/Adeste01)
- [octavianaayu](https://github.com/octavianaayu) (Octaviana Ayu Harini)
