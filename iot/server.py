
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

latest_data = {}

class SensorData(BaseModel):
    temperature: float
    humidity: float

@app.post("/sensor")
def receive_data(data: SensorData):

    latest_data["temperature"] = data.temperature
    latest_data["humidity"] = data.humidity

    return {
        "status": "success",
        "data": latest_data
    }

@app.get("/sensor")
def get_data():

    return latest_data
