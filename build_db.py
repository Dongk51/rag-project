import os
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

DOCS_DIR = "./docs"
DB_DIR = "./chroma_db"

def load_documents():
    documents = []
    for filename in os.listdir(DOCS_DIR):
        filepath = os.path.join(DOCS_DIR, filename)
        ext = filename.lower().split(".")[-1]

        try:
            if ext == "pdf":
                loader = PyPDFLoader(filepath)
            elif ext == "docx":
                loader = Docx2txtLoader(filepath)
            elif ext in ("txt", "md"):
                loader = TextLoader(filepath, encoding="utf-8")
            else:
                print(f"[건너뜀] 지원하지 않는 형식: {filename}")
                continue

            docs = loader.load()
            documents.extend(docs)
            print(f"[로드 완료] {filename} ({len(docs)} 페이지/조각)")

        except Exception as e:
            print(f"[에러] {filename} 처리 중 오류: {e}")

    return documents


def main():
    print("1. 문서 로딩 중...")
    documents = load_documents()
    print(f"총 {len(documents)}개 문서 로드됨\n")

    print("2. 문서를 청크로 분할 중...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    chunks = splitter.split_documents(documents)
    print(f"총 {len(chunks)}개 청크로 분할됨\n")

    print("3. 임베딩 모델 로드 중...")
    embeddings = OllamaEmbeddings(model="bge-m3")

    print("4. ChromaDB에 저장 중... (시간 걸릴 수 있음)")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_DIR,
    )

    print(f"\n완료! {DB_DIR} 폴더에 벡터DB 저장됨")


if __name__ == "__main__":
    main()