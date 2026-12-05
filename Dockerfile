FROM python:3.11-slim
WORKDIR /app
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 FINANCIAL_KPI_DEMO_DB=/tmp/kpi-demo.db
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py .
COPY data ./data
COPY database ./database
COPY models ./models
EXPOSE 10000
CMD ["sh", "-c", "exec python -m streamlit run app.py --server.headless=true --server.address=0.0.0.0 --server.port=${PORT:-10000} --browser.gatherUsageStats=false"]
