# Customer Segmentation Web App

A complete Flask-based dashboard for customer segmentation using K-Means clustering. The app supports uploading customer datasets, preprocessing data, training clustering models, visualizing clusters, and exporting reports.

## Features
- Responsive landing page and dashboard experience
- Admin login with session management
- CSV dataset upload and validation
- Data preprocessing pipeline
- Exploratory data analysis visualizations
- Elbow method for optimal cluster selection
- K-Means training and cluster visualization
- Business insights and PDF report generation
- SQLite-backed storage for uploads and contact messages

## Project Structure
- app.py — main Flask application
- requirements.txt — Python dependencies
- static/ — CSS, JavaScript, images, and uploads
- templates/ — HTML pages
- model/ — preprocessing, clustering, and model training modules
- dataset/ — sample Mall Customers dataset
- database/ — SQLite database
- screenshots/ — example output images

## Setup
1. Create and activate a virtual environment
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Generate the sample dataset:
   ```bash
   python dataset/generate_dataset.py
   ```
4. Train the initial clustering model:
   ```bash
   python model/train_model.py
   ```
5. Run the application:
   ```bash
   python app.py
   ```
6. Open http://127.0.0.1:5000/

## Default Admin Credentials
- Username: admin
- Password: admin123

## Deployment Notes
- Use a production WSGI server such as Gunicorn for deployment.
- Store the Flask secret key in environment variables for security.
- Configure a real web server and reverse proxy if hosting online.

## Screenshots
Expected output images are stored in the screenshots folder.
