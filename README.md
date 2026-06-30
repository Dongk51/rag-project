# Local RAG System

Ollama + ChromaDB + LangChain 기반 로컬 RAG(Retrieval-Augmented Generation) 시스템입니다.  
외부 API 없이 로컬 환경에서 문서를 기반으로 질의응답을 수행합니다.

## 기술 스택

- **LLM**: [Ollama](https://ollama.com/) (로컬 모델 실행)
- **Vector DB**: [ChromaDB](https://www.trychroma.com/) (문서 임베딩 저장)
- **Framework**: [LangChain](https://www.langchain.com/) (RAG 파이프라인 구성)

## 구조

```
rag-project/
├── build_db.py   # 문서를 읽어 ChromaDB에 임베딩 저장
├── query.py      # 질문을 입력받아 관련 문서 검색 후 LLM에 전달
├── docs/         # 소스 문서 (gitignore)
└── chroma_db/    # 벡터 DB 데이터 (gitignore)
```

## 사용 방법

1. 의존성 설치

```bash
pip install langchain langchain-community chromadb ollama
```

2. `docs/` 폴더에 문서 파일 추가

3. 벡터 DB 구축

```bash
python build_db.py
```

4. 질의응답 실행

```bash
python query.py
```

## 요구 사항

- Python 3.10+
- Ollama 설치 및 모델 실행 중
