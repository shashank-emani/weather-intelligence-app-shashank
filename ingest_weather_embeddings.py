import hashlib, logging, os
from datetime import datetime, timezone
from sentence_transformers import SentenceTransformer
import lakebase

logging.basicConfig(level=logging.INFO)
log=logging.getLogger("weather-embeddings")
SCHEMA=os.getenv("WEATHER_SCHEMA","weather")
DOCS=os.getenv("WEATHER_DOCUMENTS_TABLE","weather_documents")
EMBEDS=os.getenv("WEATHER_EMBEDDINGS_TABLE","weather_embeddings")
MODEL=os.getenv("EMBEDDING_MODEL","sentence-transformers/all-MiniLM-L6-v2")
CHUNK_SIZE=int(os.getenv("CHUNK_SIZE","800"))
CHUNK_OVERLAP=int(os.getenv("CHUNK_OVERLAP","100"))

def chunks(text):
    text=" ".join((text or "").split())
    if not text: return []
    if CHUNK_SIZE<=CHUNK_OVERLAP: raise ValueError("CHUNK_SIZE must be greater than CHUNK_OVERLAP")
    out=[]; start=0
    while start<len(text):
        end=min(len(text),start+CHUNK_SIZE); out.append(text[start:end])
        if end>=len(text): break
        start=end-CHUNK_OVERLAP
    return out

def main():
    model=SentenceTransformer(MODEL)
    docs=lakebase.run_query(f'SELECT id,narrative_text FROM "{SCHEMA}"."{DOCS}"')
    rows=[]
    for d in docs:
        parts=chunks(d["narrative_text"])
        if not parts: continue
        vectors=model.encode(parts,normalize_embeddings=True,show_progress_bar=False)
        for i,(text,vec) in enumerate(zip(parts,vectors)):
            rid=hashlib.sha256(f'{d["id"]}:{i}'.encode()).hexdigest()
            rows.append({"id":rid,"document_id":d["id"],"chunk_index":i,
                         "chunk_text":text,"embedding":vec.tolist(),"model_name":MODEL,
                         "created_at":datetime.now(timezone.utc)})
    n=lakebase.upsert_embeddings(rows,SCHEMA,EMBEDS)
    log.info("Upserted %d embedding rows",n)

if __name__=="__main__": main()
