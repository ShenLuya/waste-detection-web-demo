# Smart Waste Detection Web Demo

Public Streamlit demonstration for the AIT202 group project. The application
uses the team's YOLOv8s model with an SPPF-CBAM attention block to detect six
waste classes: biodegradable, cardboard, glass, metal, paper and plastic.

## Run locally

Use Python 3.10, install the dependencies, and start the application:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

The deployed web demonstration is intended for inference only. Training data
and experiment outputs are intentionally excluded from this repository.
