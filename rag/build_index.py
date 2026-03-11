# build_index.py
from loader import TextLoader
from chunker import TextChunker
from embedder import LocalEmbedder
from vector_store import VectorStore  # 👈 导入你刚刚写好的金库

def main():
    print("🚀 启动离线知识库构建流水线...")

    # 1. 加载文件
    my_loader=TextLoader("data/test.txt")
    text=my_loader.load_text()

    # 2. 切分文本
    my_chunker=TextChunker(chunk_size=500,overlap=50)
    chunks=my_chunker.split_text(text)
    # 3. 向量化 (这里假定你的 Xinference 还在后台运行着)
    my_embedder=LocalEmbedder()
    print("🧠 正在调用本地 4060 计算向量，请稍候...")
    vectors=my_embedder.embed_documents(chunks)

    # 4. 保存到本地金库！
    # 你的任务：实例化 VectorStore，然后调用 save 方法把 chunks 和 vectors 存进去！
    # 代码写在这里...
    my_vector_store=VectorStore(save_path="vector_DB/vector_db.pkl")
    my_vector_store.save(chunks,vectors)
    # -> 请在这里调用 my_store.save(...) 
    print("✅ 向量库构建完成，已保存至 vector_db.pkl")

if __name__ == "__main__":
    main()