from config import HTML_DATA_DIR
from ingest.fedlex import QUERY_STRING, download_html, queryT


def ingest_vdb():
    print("Starting ingestion process...---------------------------")
    #ok = run_checks(QUERY_STRING, query_fn=query, store="F")
    #print(ok)
    
    print("Downloading HTML files from fedlex...---------------------------")
    df = queryT(QUERY_STRING, "F")
    print(f"Found {len(df)} documents to download. ----------------------------")
    
    log = download_html(df, out_dir=HTML_DATA_DIR)
    print(log)
    
    print("Ingesting downloaded HTML files into Qdrant...---------------------------")
    from ingest.parse import ingest_directory
    ingest_directory()
    print("Ingestion completed. ---------------------------")
    
    
if __name__ == "__main__":
    ingest_vdb()

