from sqlmodel import SQLModel, Field

#We would be summarising and saving the document image in the vector database but the image path and name will be saved in the database with chunk Id

class Document(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    name: str
    path: str

class Chunk(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    document_id: int = Field(foreign_key="document.id")
    text: str
    met_data: str

class Query(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    query: str
    answer: str

class QueryHistory(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    query_id: int = Field(foreign_key="query.id")
    timestamp: str

class DocumentImage(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    chunk_id: int = Field(foreign_key="chunk.id")
    path: str
