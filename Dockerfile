FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FLASK_APP=app.py \
    FLASK_ENV=production

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY app.py .
COPY static/ ./static/
COPY templates/ ./templates/
COPY DTI_Model/ ./DTI_Model/

# Create necessary directories
RUN mkdir -p /app/result /app/runs

# Create startup script
RUN echo '#!/bin/bash\n\
echo ""\n\
echo "===================================="\n\
echo "Drug-Target Interaction API"\n\
echo "===================================="\n\
echo ""\n\
echo "Application URL: http://localhost:5000"\n\
echo ""\n\
echo "Starting Gunicorn server..."\n\
echo ""\n\
exec gunicorn --bind 0.0.0.0:5000 --workers 2 --timeout 120 app:app' > /app/start.sh && \
    chmod +x /app/start.sh

# Expose port
EXPOSE 5000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:5000/')" || exit 1

# Run the startup script
CMD ["/app/start.sh"]