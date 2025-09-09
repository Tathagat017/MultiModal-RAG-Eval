from fastapi import FastAPI
from contextlib import asynccontextmanager
import uvicorn
from app.database.db import init_db
from app.routes.rag_routes import rag_router

@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    yield
    print("Shutting down...")
    
app = FastAPI(title="RAG Server",lifespan=lifespan,description="RAG Server",version="0.0.1")

@app.get("/health")
async def root():
    return {"message": "Server OK"}



app.include_router(rag_router)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)