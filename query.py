from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma

DB_DIR = "./chroma_db"

def main():
    embeddings = OllamaEmbeddings(model="bge-m3")
    vectorstore = Chroma(
        persist_directory=DB_DIR,
        embedding_function=embeddings,
    )

    llm = ChatOllama(model="qwen2.5:7b")

    print("RAG 질의응답 시스템 (종료: exit 입력)\n")

    while True:
        question = input("질문: ")
        if question.lower() == "exit":
            break

        # 1. 관련 문서 검색 (점수 포함)
        results = vectorstore.similarity_search_with_score(question, k=3)

        # 2. 검색된 청크를 화면에 그대로 출력 (디버깅용)
        print("\n" + "=" * 60)
        print("[검색된 청크 목록] - LLM에게 실제로 전달되는 내용")
        print("=" * 60)
        for i, (doc, score) in enumerate(results, 1):
            source = doc.metadata.get("source", "알수없음")
            page = doc.metadata.get("page", "?")
            print(f"\n--- 청크 {i} (유사도 거리: {score:.4f}, 출처: {source}, 페이지: {page}) ---")
            print(doc.page_content)
        print("\n" + "=" * 60 + "\n")

        # 3. 검색된 문서들을 합쳐서 컨텍스트로 만들기
        context = "\n\n".join([doc.page_content for doc, score in results])

        # 4. 프롬프트 구성
        prompt = f"""다음 문서 내용을 참고하여 질문에 답하세요.
문서 내용에 없는 정보는 절대 만들어내지 말고, 모른다고 답하세요.
문서에 있는 내용만 빠짐없이 사용해서 답변하세요.

[문서 내용]
{context}

[질문]
{question}

[답변]"""

        # 5. LLM에게 질문
        response = llm.invoke(prompt)
        print(f"답변: {response.content}\n")
        print("-" * 50)


if __name__ == "__main__":
    main()