from fastapi import FastAPI

app = FastAPI()

@app.get("/")
async def check():
    return {"message": "ml churn service is running"}