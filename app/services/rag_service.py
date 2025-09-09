import os
import base64
from sqlmodel.ext.asyncio.session import AsyncSession
from sqlmodel import Session
from app.models.models import Document, Chunk, DocumentImage
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
from langchain_unstructured import UnstructuredLoader
from app.config import settings
from langchain.chat_models import init_chat_model
from langchain.prompts.chat import ChatPromptTemplate

from sqlmodel import select
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
load_dotenv()


class RAG_Service():
    '''
    This class is the main service class for the RAG application. 
    It will be used to upload documents, query the documents and get all uploaded documents.
    This class have methods 
    upload_document: that will take a file as input and save it in folder "data". 
    
    extract_content: that will take the file and extract the text, image and table parts. Each part will be processed and saved in database. The text will be saved in vector database (chromaDB - lanchain vector store). The image and table will be saved in "data" folder with name as "document_name_imageid.jpg" and "document_name_tableid.jpg" respectively. The image and table path will be saved in database with chunk id. The image will be summarised via vision model and saved in vector database.
    
    process_image: that will take the image and pass it to vision model to summarise and save the summary in vector database. The image will be saved in "data" folder with name as "document_name_imageid.jpg". The image path will be saved in database with chunk id.
    
    process_table: that will take the table and pass it to a model to summarise and save the summary in vector database. The table will be saved in "data" folder with name as "document_name_tableid.jpg". The table path will be saved in database with chunk id.
    
    process_text: that will take the text and save it in vector database. The text will be saved in vector database (chromaDB - lanchain vector store).
    
    
    get_all_documents: that will return all uploaded documents
    query: that will take a query as input and return the answer
    '''
    
    embeddings = OpenAIEmbeddings(model="text-embedding-3-large",api_key=settings.OPENAI_API_KEY)
    
    vector_store = Chroma(
    collection_name="example_collection",
    embedding_function=embeddings,
    persist_directory="./chroma_langchain_db",
)



    
    def __init__(self,DbSesison:AsyncSession):
        self.DbSesison = DbSesison
        pass
    
    #save file in data folder
    async def upload_document(self,file:bytes):
        with open(f"./data/{file.filename}", "wb") as f:
            f.write(file.file.read())
        await self.extract_content(file.filename)
        statement = select(Document).add(Document(name=file.filename,path=f"./data/{file.filename}"))
        result = await self.DbSesison.execute(statement)
        await self.DbSesison.commit()
        await self.DbSesison.refresh(result)
        return {"message": "File uploaded successfully"}
    

    async def extract_content(self,file_path:str):
        loader = UnstructuredLoader(file_path=file_path)
        docs = await loader.aload()
        for doc in docs:
            if doc.metadata["category"] == "Image":
                await self.process_image(doc.page_content)
            elif doc.metadata["category"] == "Table":
                await self.process_table(doc.page_content)
            else:
                await self.process_text(doc.page_content)
    

    async def process_image(self,image_path:str):
        image_base64 = await self.convert_image_to_base64(image_path)
        image_summary = await self.summarise_image(image_base64)
        image_id = await self.save_image_to_folder(image_base64,image_summary)
        met = {"image_id": image_id,"image_path": image_path,"image_summary": image_summary}
        await self.save_to_vector_db(image_summary,met)
        return {"message": "Image processed successfully"}
    
    #convert image to base64
    async def convert_image_to_base64(self,image_path:str):
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode("utf-8")
        
    #summarise image via vision model
    async def summarise_image(self,image_base64:str):
        llm = init_chat_model(model="gpt-4.1-mini",output_version="responses/v1",api_key=settings.OPENAI_API_KEY)
        image_data = base64.b64encode(image_base64).decode("utf-8")
        message = [
                    {"type": "text", "text": "summarise the content of the image in detail"},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_data}"},
                    },
                ]
        response = await llm.ainvoke(message)
        return response
        
    async def save_to_vector_db(self,text:str,metadata:dict=None):
        await self.vector_store.add_documents(text,metadatas=metadata)
    
    #save image,summary and path in database and return image id and save image in folder
    async def save_image_to_folder(self,image_base64:str,image_summary:str):
        with open(image_base64, "wb") as image_file:
            image_file.write(base64.b64decode(image_base64))
            image_file.close()
        image_name = image_base64.split("/")[-1]
        image_path = f"./data/{image_name}"
        os.rename(image_path,image_path)
        image_id = await self.save_image_to_db(image_path,image_summary)
        return image_id
    
    async def save_image_to_db(self,image_path:str,image_summary:str):
        document_image = DocumentImage(path=image_path,summary=image_summary)
        image_id = await self.save_document_image(document_image)
        return image_id
    
        
    #embed table as whole in vector db
    async def process_table(self,table_path:str):
        await self.save_to_vector_db(table_path)
        
        
    
    #save text in vector database
    async def process_text(self,text:str):
        #chunk text recursively and save
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        for chunk in text_splitter.split_text(text):
            await self.save_to_vector_db(chunk)
    
    #save document image in database using sessions
    async def save_document_image(self,document_image:DocumentImage):
        statement = select(DocumentImage).add(document_image)
        await self.DbSesison.execute(statement)
        await self.DbSesison.commit()
        await self.DbSesison.refresh(document_image)
        return document_image.id
 
    async def get_all_documents(self):
        statement = select(Document)
        result = await self.DbSesison.execute(statement)
        return result.scalars().all()
    
    #we will use langchain retriever with chatmodel and structured output parser to return answer
    async def query(self,question:str):
        retriever = self.vector_store.as_retriever(search_type="mmr", search_kwargs={"k": 1, "fetch_k": 5})
        context = await retriever.aget_relevant_documents(question)
        prompt = PromptTemplate.from_template("Use the following pieces of context to answer the question at the end. If you don't know the answer, just say that you don't know, don't try to make up an answer. {context} Question: {question} Helpful Answer:")
        llm = init_chat_model(
            temperature=0,
            model="gpt-4.1-mini",output_version="responses/v1",api_key=settings.OPENAI_API_KEY)
        chain = retriever | prompt | llm 
        response =  await chain.ainvoke(question,context)
        return response.content
