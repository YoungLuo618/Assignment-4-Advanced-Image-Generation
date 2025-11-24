Overview：
This assignment extends the API by integrating two models: an Energy-Based Model and a Diffusion Model. 
Both models follow the same modular helper_lib structure (data → model → trainer → generator) and can be fully trained and tested through API endpoints. 
Once the FastAPI server is launched, the models can be accessed in the Swagger UI.

__

Installation Reminder

Before running the API, make sure the required packages are installed. 


Run:
pip install fastapi uvicorn torch torchvision tqdm

_

After installation, start the API with:

uvicorn api.main:app --reload --port 8000

_

Then open http://127.0.0.1:8000/docs to train and test the models.
