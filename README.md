# Dynamic Cloud — Intelligent Load Balancing Using Machine Learning

A local academic demonstration of predictive workload routing. It compares a Random Forest-based scheduler with Round Robin using two isolated simulated server pools that receive the same number of generated requests.

## Features
- Flask web dashboard with dark/pink styling
- Three simulated servers per strategy
- Random Forest regression predicts an estimated near-future workload score
- ML scheduler selects the online server with the lowest predicted score
- Round Robin baseline
- Comparative response-time and CPU-utilization charts
- Reset and run/pause controls

## Requirements
- Python 3.10 or newer
- Internet connection on first dashboard load for Chart.js and Google Fonts CDN assets (the backend itself runs locally)

## Windows setup
Open PowerShell in this folder:

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python generate_data.py
python train_model.py
python app.py
```

Open https://dynamic-cloud-intelligent-load-bala.vercel.app/ in your browser.

## Notes and limitations
- Dataset and server telemetry are synthetic. Results are for demonstration and must not be presented as production cloud benchmarks.
- The response-time value is a transparent simulation formula, not a real network measurement.
- Both schedulers receive the same request count per simulation tick, but their server pools are independent.
- This is a local simulator; it does not provision AWS, Azure, or Google Cloud resources.
- For a real cloud deployment, replace the simulator telemetry and request dispatch layer with measured metrics and actual service endpoints.
