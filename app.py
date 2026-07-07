import os
import sqlite3
import logging
from datetime import datetime

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from flask import Flask, flash, redirect, render_template, request, send_file, session, url_for
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle, Image
from werkzeug.utils import secure_filename

from model.clustering import calculate_wcss, recommend_clusters, train_kmeans
from model.preprocessing import preprocess_dataset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
UPLOAD_DIR = os.path.join(STATIC_DIR, "uploads")
IMAGE_DIR = os.path.join(STATIC_DIR, "images")
DB_PATH = os.path.join(BASE_DIR, "database", "database.db")
MODEL_PATH = os.path.join(BASE_DIR, "model", "model.pkl")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(IMAGE_DIR, exist_ok=True)

app = Flask(__name__)
app.secret_key = "customer-segmentation-secret"
app.config["UPLOAD_FOLDER"] = UPLOAD_DIR
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

logging.basicConfig(filename=os.path.join(BASE_DIR, "app.log"), level=logging.INFO)


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS uploads (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            path TEXT NOT NULL,
            rows INTEGER NOT NULL,
            cols INTEGER NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS contact_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL,
            message TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


init_db()


def ensure_admin_user():
    conn = get_db()
    user = conn.execute("SELECT username FROM users WHERE username = ?", ("admin",)).fetchone()
    if not user:
        conn.execute("INSERT INTO users (username, password) VALUES (?, ?)", ("admin", "admin123"))
        conn.commit()
    conn.close()


ensure_admin_user()


def save_chart(fig, filename):
    path = os.path.join(IMAGE_DIR, filename)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return url_for("static", filename=f"images/{filename}")


def get_uploaded_dataframe():
    uploaded_path = session.get("uploaded_path")
    if not uploaded_path or not os.path.exists(uploaded_path):
        return None
    return pd.read_csv(uploaded_path)


def get_processed_dataframe():
    processed_path = session.get("processed_path")
    if not processed_path or not os.path.exists(processed_path):
        return None
    return pd.read_csv(processed_path)


def build_cluster_result_frame():
    original_df = get_uploaded_dataframe()
    cluster_path = os.path.join(UPLOAD_DIR, "cluster_results.csv")
    if not os.path.exists(cluster_path):
        return None
    cluster_df = pd.read_csv(cluster_path)
    if original_df is not None and "CustomerID" in original_df.columns and "CustomerID" in cluster_df.columns:
        return cluster_df
    return cluster_df


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/contact", methods=["GET", "POST"])
def contact():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip()
        message = request.form.get("message", "").strip()
        if not name or not email or not message:
            flash("Please fill in all fields to send your message.", "error")
        else:
            conn = get_db()
            conn.execute(
                "INSERT INTO contact_messages (name, email, message, created_at) VALUES (?, ?, ?, ?)",
                (name, email, message, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            )
            conn.commit()
            conn.close()
            flash("Your message has been recorded successfully. Thank you!", "success")
            return redirect(url_for("contact"))
    return render_template("contact.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        conn = get_db()
        user = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
        conn.close()
        if user and user["password"] == password:
            session["admin"] = True
            session["username"] = username
            flash("Login successful. You can now manage the segmentation workflow.", "success")
            return redirect(url_for("upload"))
        flash("Invalid admin credentials.", "error")
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.pop("admin", None)
    session.pop("username", None)
    flash("You have been logged out.", "success")
    return redirect(url_for("index"))


@app.route("/upload", methods=["GET", "POST"])
def upload():
    if not session.get("admin"):
        flash("Please log in as an administrator first.", "error")
        return redirect(url_for("login"))

    if request.method == "POST":
        uploaded_files = request.files.getlist("files")
        if not uploaded_files or all(file.filename == "" for file in uploaded_files):
            flash("Please select at least one CSV file.", "error")
            return redirect(url_for("upload"))

        saved_files = []
        for file in uploaded_files:
            if file.filename == "":
                continue
            if not file.filename.lower().endswith(".csv"):
                flash("Only CSV files are supported.", "error")
                return redirect(url_for("upload"))
            filename = secure_filename(file.filename)
            path = os.path.join(UPLOAD_DIR, filename)
            file.save(path)
            saved_files.append(path)

        if not saved_files:
            flash("No valid files were uploaded.", "error")
            return redirect(url_for("upload"))

        selected_path = saved_files[0]
        df = pd.read_csv(selected_path)
        session["uploaded_file"] = os.path.basename(selected_path)
        session["uploaded_path"] = selected_path
        session["uploaded_rows"] = len(df)
        session["uploaded_cols"] = len(df.columns)
        session["uploaded_preview"] = df.head(10).to_dict(orient="records")

        conn = get_db()
        conn.execute(
            "INSERT INTO uploads (filename, path, rows, cols, created_at) VALUES (?, ?, ?, ?, ?)",
            (os.path.basename(selected_path), selected_path, len(df), len(df.columns), datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )
        conn.commit()
        conn.close()

        flash(f"Dataset uploaded successfully with {len(df)} rows and {len(df.columns)} columns.", "success")
        return redirect(url_for("preprocess"))

    preview = session.get("uploaded_preview") or []
    return render_template("upload.html", preview=preview, rows=session.get("uploaded_rows"), cols=session.get("uploaded_cols"))


@app.route("/preprocess", methods=["GET", "POST"])
def preprocess():
    if not session.get("admin"):
        flash("Please log in as an administrator first.", "error")
        return redirect(url_for("login"))
    uploaded_path = session.get("uploaded_path")
    if not uploaded_path:
        flash("Upload a dataset first.", "error")
        return redirect(url_for("upload"))

    df = pd.read_csv(uploaded_path)
    if request.method == "POST":
        processed_df, scaler, feature_columns = preprocess_dataset(df)
        processed_path = os.path.join(UPLOAD_DIR, f"processed_{os.path.basename(uploaded_path)}")
        processed_df.to_csv(processed_path, index=False)
        session["processed_path"] = processed_path
        session["feature_columns"] = feature_columns
        flash("Preprocessing completed and stored successfully.", "success")
        return redirect(url_for("eda"))

    preview = df.head(10).to_dict(orient="records")
    return render_template(
        "preprocess.html",
        preview=preview,
        rows=len(df),
        cols=len(df.columns),
        columns=list(df.columns),
    )


@app.route("/eda")
def eda():
    if not session.get("admin"):
        flash("Please log in as an administrator first.", "error")
        return redirect(url_for("login"))
    processed_df = get_processed_dataframe()
    if processed_df is None:
        flash("Preprocess the dataset first.", "error")
        return redirect(url_for("preprocess"))

    sns.set_theme(style="whitegrid")
    numeric_cols = [col for col in processed_df.select_dtypes(include=["number"]).columns if col != "Cluster"]
    if len(numeric_cols) < 2:
        numeric_cols = [col for col in processed_df.columns if col != "Cluster"][:3]

    plot_files = []
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(processed_df.iloc[:, 0] if len(processed_df.columns) else pd.Series([0]), kde=True, ax=ax)
    ax.set_title("Sample Distribution")
    plot_files.append(save_chart(fig, "eda_histogram.png"))

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.boxplot(y=processed_df.iloc[:, 0] if len(processed_df.columns) else pd.Series([0]), ax=ax)
    ax.set_title("Feature Spread")
    plot_files.append(save_chart(fig, "eda_boxplot.png"))

    fig, ax = plt.subplots(figsize=(7, 6))
    corr = processed_df[numeric_cols].corr()
    sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax)
    ax.set_title("Correlation Heatmap")
    plot_files.append(save_chart(fig, "eda_heatmap.png"))

    fig = plt.figure(figsize=(8, 6))
    pair_cols = numeric_cols[:3]
    if len(pair_cols) >= 2:
        sns.pairplot(processed_df[pair_cols].head(60), corner=True)
        fig = plt.gcf()
        plot_files.append(save_chart(fig, "eda_pairplot.png"))
    else:
        plt.close(fig)

    return render_template("eda.html", plot_files=plot_files, columns=list(processed_df.columns))


@app.route("/elbow", methods=["GET", "POST"])
def elbow():
    if not session.get("admin"):
        flash("Please log in as an administrator first.", "error")
        return redirect(url_for("login"))
    processed_df = get_processed_dataframe()
    if processed_df is None:
        flash("Preprocess the dataset first.", "error")
        return redirect(url_for("preprocess"))

    feature_columns = session.get("feature_columns") or [col for col in processed_df.columns if col != "Cluster"]
    features = processed_df[feature_columns]
    wcss = calculate_wcss(features)
    recommended_k = recommend_clusters(wcss)
    session["recommended_k"] = recommended_k

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(wcss) + 1), wcss, marker="o", linewidth=2, color="#4f46e5")
    ax.set_title("Elbow Method for Optimal K")
    ax.set_xlabel("Number of Clusters")
    ax.set_ylabel("WCSS")
    ax.grid(True, alpha=0.3)
    plot_path = save_chart(fig, "elbow_curve.png")
    return render_template("elbow.html", wcss=wcss, recommended_k=recommended_k, plot_path=plot_path)


@app.route("/train", methods=["GET", "POST"])
def train():
    if not session.get("admin"):
        flash("Please log in as an administrator first.", "error")
        return redirect(url_for("login"))
    processed_df = get_processed_dataframe()
    if processed_df is None:
        flash("Preprocess the dataset first.", "error")
        return redirect(url_for("preprocess"))

    if request.method == "POST":
        feature_columns = session.get("feature_columns") or [col for col in processed_df.columns if col != "Cluster"]
        n_clusters = int(request.form.get("clusters", session.get("recommended_k", 3)))
        features = processed_df[feature_columns]
        model, labels = train_kmeans(features, n_clusters=n_clusters)

        original_df = get_uploaded_dataframe()
        if original_df is not None:
            cluster_df = original_df.copy()
            cluster_df["Cluster"] = labels
            cluster_df.to_csv(os.path.join(UPLOAD_DIR, "cluster_results.csv"), index=False)
        else:
            cluster_df = processed_df.copy()
            cluster_df["Cluster"] = labels
            cluster_df.to_csv(os.path.join(UPLOAD_DIR, "cluster_results.csv"), index=False)

        payload = {
            "model": model,
            "feature_columns": feature_columns,
            "n_clusters": n_clusters,
            "labels": labels,
        }
        joblib.dump(payload, MODEL_PATH)
        session["cluster_count"] = n_clusters
        flash(f"K-Means model trained successfully with {n_clusters} clusters.", "success")
        return redirect(url_for("visualization"))

    recommended_k = session.get("recommended_k", 3)
    return render_template("train.html", recommended_k=recommended_k)


@app.route("/visualization")
def visualization():
    if not session.get("admin"):
        flash("Please log in as an administrator first.", "error")
        return redirect(url_for("login"))
    cluster_df = build_cluster_result_frame()
    if cluster_df is None:
        flash("Train a model first to generate cluster plots.", "error")
        return redirect(url_for("train"))

    fig, ax = plt.subplots(figsize=(7, 5))
    scatter_cols = ["Annual Income (k$)", "Spending Score (1-100)"]
    if all(col in cluster_df.columns for col in scatter_cols):
        for cluster in sorted(cluster_df["Cluster"].unique()):
            subset = cluster_df[cluster_df["Cluster"] == cluster]
            ax.scatter(subset[scatter_cols[0]], subset[scatter_cols[1]], label=f"Cluster {cluster}", s=60, alpha=0.75)
        ax.set_xlabel("Annual Income (k$)")
        ax.set_ylabel("Spending Score (1-100)")
    else:
        ax.scatter(range(len(cluster_df)), cluster_df.get("Cluster", [0] * len(cluster_df)), c=cluster_df.get("Cluster", [0] * len(cluster_df)))
        ax.set_xlabel("Customer Index")
        ax.set_ylabel("Cluster")
    ax.set_title("Customer Clusters")
    ax.legend()
    plot_path = save_chart(fig, "cluster_plot.png")
    return render_template("visualization.html", plot_path=plot_path, cluster_df=cluster_df.head(15).to_dict(orient="records"))


@app.route("/dashboard")
def dashboard():
    if not session.get("admin"):
        flash("Please log in as an administrator first.", "error")
        return redirect(url_for("login"))
    cluster_df = build_cluster_result_frame()
    if cluster_df is None:
        flash("Train a model first to view the dashboard.", "error")
        return redirect(url_for("train"))

    total_customers = len(cluster_df)
    cluster_count = len(cluster_df["Cluster"].unique())
    cluster_counts = cluster_df["Cluster"].value_counts().to_dict()
    cluster_labels = [f"Cluster {k}" for k in cluster_counts.keys()]
    cluster_sizes = list(cluster_counts.values())

    if "Annual Income (k$)" in cluster_df.columns and "Spending Score (1-100)" in cluster_df.columns:
        avg_income = round(cluster_df["Annual Income (k$)"].mean(), 2)
        avg_spending = round(cluster_df["Spending Score (1-100)"].mean(), 2)
    else:
        avg_income = 0
        avg_spending = 0

    return render_template(
        "dashboard.html",
        total_customers=total_customers,
        cluster_count=cluster_count,
        cluster_counts=cluster_counts,
        cluster_labels=cluster_labels,
        cluster_sizes=cluster_sizes,
        avg_income=avg_income,
        avg_spending=avg_spending,
        customers=cluster_df.head(30).to_dict(orient="records"),
    )


@app.route("/insights")
def insights():
    if not session.get("admin"):
        flash("Please log in as an administrator first.", "error")
        return redirect(url_for("login"))
    cluster_df = build_cluster_result_frame()
    if cluster_df is None:
        flash("Train a model first to view insights.", "error")
        return redirect(url_for("train"))

    if "Annual Income (k$)" in cluster_df.columns and "Spending Score (1-100)" in cluster_df.columns:
        cluster_insights = []
        for cluster in sorted(cluster_df["Cluster"].unique()):
            subset = cluster_df[cluster_df["Cluster"] == cluster]
            avg_income = round(subset["Annual Income (k$)"].mean(), 2)
            avg_spending = round(subset["Spending Score (1-100)"].mean(), 2)
            if avg_spending > 70 and avg_income > 70:
                customer_type = "High-value premium customers"
                strategy = "Offer loyalty rewards and premium experiences."
            elif avg_spending > 50:
                customer_type = "Engaged spenders"
                strategy = "Run targeted offers and cross-sell campaigns."
            else:
                customer_type = "Budget-focused segment"
                strategy = "Promote value bundles and festive deals."
            cluster_insights.append({
                "cluster": cluster,
                "customer_type": customer_type,
                "avg_income": avg_income,
                "avg_spending": avg_spending,
                "strategy": strategy,
            })
    else:
        cluster_insights = []

    return render_template("insights.html", cluster_insights=cluster_insights)


@app.route("/download-processed")
def download_processed():
    processed_path = session.get("processed_path")
    if not processed_path:
        flash("No processed dataset is available yet.", "error")
        return redirect(url_for("preprocess"))
    return send_file(processed_path, as_attachment=True, download_name="processed_dataset.csv")


@app.route("/report")
def report():
    if not session.get("admin"):
        flash("Please log in as an administrator first.", "error")
        return redirect(url_for("login"))
    cluster_df = build_cluster_result_frame()
    if cluster_df is None:
        flash("Train a model first to generate a report.", "error")
        return redirect(url_for("train"))

    report_path = os.path.join(UPLOAD_DIR, "customer_segmentation_report.pdf")
    doc = SimpleDocTemplate(report_path, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []
    story.append(Paragraph("Customer Segmentation Report", styles["Title"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph("This report summarizes the customer segmentation workflow, cluster observations, and business recommendations.", styles["BodyText"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph(f"Total Customers: {len(cluster_df)}", styles["Heading2"]))
    story.append(Paragraph(f"Clusters Identified: {len(cluster_df['Cluster'].unique())}", styles["Heading2"]))

    table_data = [["Cluster", "Customers", "Avg Income", "Avg Spending"]]
    for cluster in sorted(cluster_df["Cluster"].unique()):
        subset = cluster_df[cluster_df["Cluster"] == cluster]
        avg_income = round(subset["Annual Income (k$)"].mean(), 2) if "Annual Income (k$)" in subset.columns else "-"
        avg_spending = round(subset["Spending Score (1-100)"].mean(), 2) if "Spending Score (1-100)" in subset.columns else "-"
        table_data.append([str(cluster), len(subset), avg_income, avg_spending])

    table = Table(table_data, repeatRows=1)
    table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4f46e5")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
        ])
    )
    story.append(table)
    story.append(Spacer(1, 12))
    story.append(Paragraph("Conclusion: The clustering model reveals meaningful customer groups that can guide marketing and retention strategies.", styles["BodyText"]))
    doc.build(story)
    return send_file(report_path, as_attachment=True, download_name="customer_segmentation_report.pdf")


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
