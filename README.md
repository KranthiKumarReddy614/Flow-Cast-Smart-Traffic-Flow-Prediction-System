# Flow-Cast-Smart-Traffic-Flow-Prediction-System
Flow Cast Smart Traffic Flow Prediction System Project is an end-to-end urban traffic forecasting and decision support system built for Northline Corridor. It is a 25-segment arterial road network which is monitored by inductive loop radar detectors at 30-minute aggregation. Designed to move corridor operations from reactive monitoring to proactive planning, the system ingests sensor telemetry, weather station observations, and calendar/event schedules to forecast next-window traffic volume, travel time, four-class congestion severity, and binary accident risk. This project is consisting of seven modules which are very essential for this system and each of these modules are playing an important role for this project they are Data Ingestion, Cleaning, Feature Extraction, Classical ML Model Training, Deep Learning Model Training, Evaluation and Metrics and finally Dashboard Design
The Prediction System can be able to repair the real-world sensor defects across various raw traffic records, and it can engineer the leakage-safe predictive features across various analysis-ready observations, implemented batch gradient-descent linear regression from first principles in NumPy and benchmarking the classical machine-learning models like scikit-learn and XGBoost and trained a two-layer recurrent LSTM sequence model from scratch in PyTorch.

## Setup & Execution
1. Place raw files in `data/raw/`:
   - `traffic_sensor_log.csv`
   - `weather_observations.csv`
   - `calendar_events.csv`
2. Create a virtual environment and install dependencies:
   python -m venv .venv
   #Windows PowerShell: .venv\Scripts\Activate.ps1
   #macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt

3. For Executing the modules use the command python -m folder.programname use this for all modules
   ex - python -m src.ingest
   
   Run the end-to-end data, feature, classical ML, and scratch-LSTM pipeline:
   python -m src.evaluate
   
   Launch the interactive dashboard using this command - streamlit run dashboard/app.py

   Run the tests using this command - pytest -v
   
