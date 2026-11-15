from fastapi import FastAPI, status, HTTPException
from pydantic import BaseModel, Field
from predict import predict_data


app = FastAPI()

# Decoder card: translates the model's class number into the flower's real name
SPECIES_NAMES = {0: "setosa", 1: "versicolor", 2: "virginica"}


class IrisData(BaseModel):
    """
    Pydantic BaseModel representing iris flower measurements.

    Every measurement must be greater than 0 and at most 30 cm.
    Impossible values (negative, zero, or unrealistically large) are
    rejected automatically with a 422 Validation Error.

    Attributes:
        petal_length (float): The length of the iris flower's petal in centimeters.
        sepal_length (float): The length of the iris flower's sepal in centimeters.
        petal_width (float): The width of the iris flower's petal in centimeters.
        sepal_width (float): The width of the iris flower's sepal in centimeters.
    """
    petal_length: float = Field(gt=0, le=30, description="Petal length in cm (must be > 0 and <= 30)")
    sepal_length: float = Field(gt=0, le=30, description="Sepal length in cm (must be > 0 and <= 30)")
    petal_width: float = Field(gt=0, le=30, description="Petal width in cm (must be > 0 and <= 30)")
    sepal_width: float = Field(gt=0, le=30, description="Sepal width in cm (must be > 0 and <= 30)")


class IrisResponse(BaseModel):
    response: int
    species: str


"""Modern web apps use a technique named routing. This helps the user remember the URLs. 
For instance, instead of having /booking.php they see /booking/. Instead of /account.asp?id=1234/ 
they'd see /account/1234/."""

@app.get("/", status_code=status.HTTP_200_OK)
async def health_ping():
    """Concurrent (multiple tasks can run simultaneously)"""
    return {"status": "healthy"}

@app.post("/predict", response_model=IrisResponse)
async def predict_iris(iris_features: IrisData):
    """
    Predict the iris flower species based on provided features.
    This endpoint accepts iris flower measurements and returns the predicted species class and name.
    Args:
        iris_features (IrisData): An IrisData object containing:
            - sepal_length (float): Length of the sepal in cm
            - sepal_width (float): Width of the sepal in cm
            - petal_length (float): Length of the petal in cm
            - petal_width (float): Width of the petal in cm
    Returns:
        IrisResponse: A response object containing:
            - response (int): The predicted iris species class (0, 1, or 2)
            - species (str): The species name (setosa, versicolor, or virginica)
    Raises:
        422 Validation Error: If any measurement is not greater than 0 and at most 30 cm.
        HTTPException: Returns a 500 status code with error details if prediction fails.
    Example:
        POST /predict
        {
            "sepal_length": 5.1,
            "sepal_width": 3.5,
            "petal_length": 1.4,
            "petal_width": 0.2
        }
        Response:
        {
            "response": 0,
            "species": "setosa"
        }
    """
    try:
        features = [[iris_features.sepal_length, iris_features.sepal_width,
                    iris_features.petal_length, iris_features.petal_width]]

        prediction = predict_data(features)
        class_id = int(prediction[0])
        return IrisResponse(response=class_id, species=SPECIES_NAMES[class_id])
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))