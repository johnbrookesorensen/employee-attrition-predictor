# Base Python image
FROM python:3.11-slim

# Create working directory
WORKDIR /app

# Copy dependency list and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code and saved model
COPY app.py attrition_model.pkl ./

# Expose port Flask will use
EXPOSE 5000

# Start the Flask app
CMD ["python", "app.py"]
