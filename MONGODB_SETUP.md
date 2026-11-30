# MongoDB Atlas Setup Guide for NusaInsight

## 1. Atlas Configuration

1. Sign in or register at https://www.mongodb.com/atlas.
2. Create a project and deploy a cluster (Free tier works for development and academic evaluation).
3. Open **Security → Network Access → Add IP Address** and allow your local machine IP or hosting outbound IP. Avoid leaving `0.0.0.0/0` open permanently in production.
4. Open **Security → Database Access → Add New Database User**. Create an application Database User with the `readWrite` role on database `datasphere`.
5. On your cluster page, click **Connect → Drivers → Python** and copy the `mongodb+srv://...` connection string, replacing `<username>` and `<password>`. URL-encode special characters in passwords (such as `@`, `:`, `/`, `#`, `%`).

## 2. Store Credentials in Streamlit Secrets

Create `.streamlit/secrets.toml` next to `app.py` (or paste into **Streamlit Community Cloud → Settings → Secrets**):

```toml
mongo_uri = "mongodb+srv://USERNAME:PASSWORD@CLUSTER.mongodb.net/?retryWrites=true&w=majority"
mongo_database = "datasphere"

# Optional: enable Administrator comment moderation in Community Hub
ADMIN_USERNAME = "admin"
ADMIN_PASSWORD_HASH = "your_sha256_password_hash"
```

`.gitignore` excludes `.streamlit/secrets.toml` so credentials are never committed to Git.

## 3. Collections & Artifact Storage

- `community_posts`: Public comments, replies, reactions, and verified owner/admin deletions.
- `custom_datasets` & `custom_data_<slug>_<id>`: Validated custom CSV datasets uploaded via **Dataset Explorer**.
- `training_logs`: Model retraining history, parameters, metrics, and GridFS artifact references.
- `model_artifacts.files` & `model_artifacts.chunks`: Versioned `.joblib` pipelines stored in GridFS (unique timestamped filenames prevent unintended overwrites).
- `dataset_uploads`: Audit metadata for uploaded CSV files.
- `connection_checks`: Temporary documents inserted and immediately removed during permission tests.

## 4. Troubleshooting

| Issue | Check |
|---|---|
| Authentication failed | Use an Atlas Database User (not your Atlas console login) and verify password encoding. |
| DNS / SRV error | Confirm the URI starts with `mongodb+srv://` and `pymongo[srv]` is installed. |
| IP not allowed | Add the active server IP in MongoDB Atlas → Network Access. |
| Secrets not detected | Ensure `.streamlit/secrets.toml` sits in the project folder and restart Streamlit. |
| Read/write check denied | Verify the Database User holds `readWrite` permission on `datasphere`. |

> **Security note:** `.joblib` artifacts should only be loaded from trusted databases because pickle/joblib deserialization can execute code.
