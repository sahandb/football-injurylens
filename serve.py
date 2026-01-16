"""
Serve script - alias for predict.py to match ML Zoomcamp conventions.
This file simply imports and runs the FastAPI app from predict.py.
"""

from predict import app
import uvicorn

if __name__ == '__main__':
    uvicorn.run(app, host='0.0.0.0', port=9696)
