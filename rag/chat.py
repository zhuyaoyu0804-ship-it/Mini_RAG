# chat.py
from vector_store import VectorStore
from embedder import LocalEmbedder      # 你的本地 4060 向量模型
from retriever import VectorRetriever   # 你的打擂台检索器
from generator import RAGGenerator      # 你的大模型生成器
import os

def main():
    print("⚡ 启动 RAG 在线问答引擎...")

    # ==========================================
    # 1. 解冻记忆 (Load)
    # ==========================================
    my_store = VectorStore(save_path="vector_DB/vector_db.pkl")
    # 你的任务：调用 load 方法，把元组解包给 chunks 和 vectors 这两个变量
    # 代码写在这里...
    # chunks, vectors = ...
    chunks,vectors=my_store.load()
    print(f"✅ 成功从硬盘唤醒 {len(chunks)} 条记忆快照！")


    # ==========================================
    # 2. 组装检索引擎 (Retrieve)
    # ==========================================
    # 你的任务：把刚才唤醒的 chunks 和 vectors 喂给检索器
    # 代码写在这里...
    # my_retriever = VectorRetriever(???, ???)
    my_retriever=VectorRetriever(chunks,vectors)



    # ==========================================
    # 3. 接收提问并向量化 (Embed Query)
    # ==========================================
    user_query = "基于深度学习的参数反演方法有什么优势？"
    print(f"\n👤 提问: {user_query}")
    
    my_embedder = LocalEmbedder()
    # 你的任务：把 user_query 变成向量 (注意 embed_documents 接收的是列表，返回的也是列表，我们要取 [0])
    # 代码写在这里...
    # query_vec = my_embedder.embed_documents([user_query])[0]
    query_vector = my_embedder.embed_documents([user_query])[0]


    # ==========================================
    # 4. 数学空间测距 (Search)
    # ==========================================
    # 你的任务：调用 retriever 的 search 方法，拿到最高分的文本块 (best_match)
    # 代码写在这里...
    # best_match, match_id = ...
    best_match,match_id=my_retriever.search(query_vector)


    # ==========================================
    # 5. 大脑生成最终回答 (Generate)
    # ==========================================
    # 这里用 os.getenv 安全读取你的智谱 Key
    api_key = os.getenv("ZHIPU_API_KEY") 
    my_generator = RAGGenerator() # 如果你的 __init__ 需要传 api_key，别忘了传进去！
    
    # 你的任务：组装超级提示词，并调用大模型生成答案
    # 代码写在这里...
    # final_prompt = ...
    # final_answer = ...
    final_prompt=my_generator.build_prompt(user_query,best_match)
    final_answer=my_generator.generate(final_prompt)
    print("\n🎉 【RAG 系统最终回答】")
    print("=" * 60)
    print(final_answer) # 打印你的最终结果
    print("=" * 60)

if __name__ == "__main__":
    main()