# PatrolIQ - Complete Pipeline Execution Script
# Run this script to execute the entire analysis pipeline

Write-Host "================================" -ForegroundColor Cyan
Write-Host "PatrolIQ - Pipeline Execution" -ForegroundColor Cyan
Write-Host "================================" -ForegroundColor Cyan
Write-Host ""

# Check if data file exists
$dataFile = "data\raw\Crimes_-_2001_to_Present_20251205.csv"
if (-not (Test-Path $dataFile)) {
    Write-Host "ERROR: Crime data file not found at $dataFile" -ForegroundColor Red
    Write-Host "Please download the dataset and place it in the data/raw/ directory" -ForegroundColor Yellow
    exit 1
}

Write-Host "Data file found" -ForegroundColor Green
Write-Host ""

# Step 1: Data Preprocessing
Write-Host "[1/7] Running Data Preprocessing..." -ForegroundColor Yellow
python src/data_preprocessing.py
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Data preprocessing failed!" -ForegroundColor Red
    exit 1
}
Write-Host "Data preprocessing complete" -ForegroundColor Green
Write-Host ""

# Step 2: Feature Engineering
Write-Host "[2/7] Running Feature Engineering..." -ForegroundColor Yellow
python src/feature_engineering.py
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Feature engineering failed!" -ForegroundColor Red
    exit 1
}
Write-Host "Feature engineering complete" -ForegroundColor Green
Write-Host ""

# Step 3: Geographic Clustering
Write-Host "[3/7] Running Geographic Clustering..." -ForegroundColor Yellow
python src/clustering/geographic_clustering.py
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Geographic clustering failed!" -ForegroundColor Red
    exit 1
}
Write-Host "Geographic clustering complete" -ForegroundColor Green
Write-Host ""

# Step 4: Temporal Clustering
Write-Host "[4/7] Running Temporal Clustering..." -ForegroundColor Yellow
python src/clustering/temporal_clustering.py
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Temporal clustering failed!" -ForegroundColor Red
    exit 1
}
Write-Host "Temporal clustering complete" -ForegroundColor Green
Write-Host ""

# Step 5: PCA Analysis
Write-Host "[5/7] Running PCA Analysis..." -ForegroundColor Yellow
python src/dimensionality_reduction/pca_analysis.py
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: PCA analysis failed!" -ForegroundColor Red
    exit 1
}
Write-Host "PCA analysis complete" -ForegroundColor Green
Write-Host ""

# Step 6: t-SNE Analysis
Write-Host "[6/7] Running t-SNE Analysis (this may take a while)..." -ForegroundColor Yellow
python src/dimensionality_reduction/tsne_analysis.py
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: t-SNE analysis failed!" -ForegroundColor Red
    exit 1
}
Write-Host "t-SNE analysis complete" -ForegroundColor Green
Write-Host ""

# Step 7: MLflow Tracking
Write-Host "[7/7] Running MLflow Tracking..." -ForegroundColor Yellow
python src/mlflow_tracking.py
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: MLflow tracking failed!" -ForegroundColor Red
    exit 1
}
Write-Host "MLflow tracking complete" -ForegroundColor Green
Write-Host ""

Write-Host "================================" -ForegroundColor Cyan
Write-Host "Pipeline Complete!" -ForegroundColor Green
Write-Host "================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Next steps:" -ForegroundColor Yellow
Write-Host "1. View MLflow experiments: mlflow ui" -ForegroundColor White
Write-Host "2. Launch Streamlit app: streamlit run app/main.py" -ForegroundColor White
Write-Host ""
