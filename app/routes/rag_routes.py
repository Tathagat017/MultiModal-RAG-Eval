from fastapi import APIRouter, Depends, File
from sqlmodel.ext.asyncio.session import AsyncSession
from app.services.rag_service import RAG_Service
from app.database.db import get_db

rag_router = APIRouter(prefix="/documents",tags=["RAG"])


#upload document from the api call and save in data folder
@rag_router.post("/upload")
async def upload_document(file: bytes = File(), db: AsyncSession = Depends(get_db)):
    await RAG_Service(db).upload_document(file)
    return {"message": "File uploaded successfully"}

#get all uploaded documents 
@rag_router.get("/")
async def get_all_documents(db: AsyncSession = Depends(get_db)):
    return await RAG_Service(db).get_all_documents()

#query RAG 
@rag_router.post("/query")
async def query(query: str, db: AsyncSession = Depends(get_db)):
    return await RAG_Service(db).query(query)
