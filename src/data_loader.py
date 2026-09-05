from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader, Docx2txtLoader, JSONLoader
# from langchain_community.document_loaders.excel import UnstructuredExcelLoader

class UnsupportedFileType(Exception):
    pass

loaders = {
    ".pdf" : PyPDFLoader,
    ".txt" : TextLoader,
    ".csv" : CSVLoader,
    ".docx" : Docx2txtLoader,
}

def load_documents(data_directory : str) -> tuple[list,list]:

    folder_dir = Path(data_directory).resolve()
    all_documents, failed = [], []
    
    for format, loader_cls in loaders.items():
        for path in folder_dir.glob(f'**/*{format}'):
            try:
                docs = loader_cls(str(path)).load()
            except Exception as e:
                failed.append((path.name, e))
                continue
        
            docs = [d for d in docs if d.page_content.count('\n') < len(d.page_content) / 12]

            for doc in docs:
                doc.metadata = {
                    'source_file' : path.name,
                    'file_type' : format.lstrip('.'),
                    'page' :doc.metadata.get('page'),
                }
                doc.metadata = {k: v for k, v in doc.metadata.items() if v is not None}

            all_documents.extend(docs)
    return all_documents, failed

def load_single_file(path: Path) -> list:
    loader_cls = loaders.get(path.suffix)
    if loader_cls is None:
        raise UnsupportedFileType(f"{path.suffix.lstrip('.')} format is not supported")
    
    docs = loader_cls(str(path)).load()
    docs = [d for d in docs if d.page_content.count('\n') < len(d.page_content) / 12]

    for doc in docs:
        meta = {
            'source_file': path.name,
            'file_type': path.suffix.lstrip('.'),
            'page': doc.metadata.get('page')
        }

        doc.metadata = {key:value for key, value in meta.items() if value is not None}

    return docs

        