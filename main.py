from rag.loader import TextLoader
from rag.chunker import TextChunker
from rag.embedder import LocalEmbedder
from rag.retriever import VectorRetriever
from rag.generator import RAGGenerator

if __name__ == "__main__":
    print("🚀 系统启动，开始测试...")
    
    # 1. 实例化加载器，读取文件
    my_loader = TextLoader("data/test.txt")
    raw_text = my_loader.load_text()
    
    print("\n====== 1. 数据加载 ======")
    print(f"读取成功！清理后的文本总长度: {len(raw_text)} 字")
    
    # 2. 实例化切分器，执行切分
    my_chunker = TextChunker(chunk_size=500, overlap=50)
    chunks = my_chunker.split_text(raw_text)
    
    print("\n====== 2. 数据切分 ======")
    print(f"总共切分了: {len(chunks)} 块")
    
    # 3. 检查切分效果，特别是最后一块的“孤儿块合并”
    if len(chunks) > 0:
        print("\n====== 3. 检查最后一块 ======")
        print(f"最后一块的实际长度是: {len(chunks[-1])}")
        print(f"最后一块内容预览:\n{chunks[-1][-100:]}")
    # 4. 实例化 Embedding 模型
    print("\n====== 4. 向量化 (Embedding) ======")
    my_embedder = LocalEmbedder()
    
    # 5. 把切好的文本块喂给大模型
    print("🧠 正在利用 RTX 4060 计算文本特征向量...")
    vectors = my_embedder.embed_documents(chunks)
    
    # 6. 见证奇迹的时刻
    print(f"成功生成了 {len(vectors)} 个向量。")
    if len(vectors) > 0:
        print(f"每个向量的维度大小是: {len(vectors[0])} 维")
        print(f"看看第一个向量的前 5 个数字长啥样:\n{vectors[0][:5]}")
    # ====== 5. 记忆存储与检索 (RAG 核心闭环) ======
    print("\n====== 5. 构建检索器并提问 ======")
    # 把文本块和它们对应的向量存入检索器
    my_retriever = VectorRetriever(chunks, vectors)
    
    # 模拟用户提问
    user_query = "传统的参数反演方法有什么缺点？"
    print(f"👤 用户提问: {user_query}")
    
    # 将用户的问题也转化为向量（必须要用同一个模型去 encode！）
    print("🧠 正在把用户提问转换为向量...")
    query_vec = my_embedder.embed_documents([user_query])[0]
    
    # 开始在大脑里搜索最匹配的记忆！
    print("🔍 正在浩瀚的向量空间中寻找答案...")
    best_match, best_chunk_id = my_retriever.search(query_vec)
    
    print("\n✅ 检索系统找到的最相关文本片段是：")
    print("-" * 40)
    print(best_match)
    print("-" * 40)
    print(f"\n💡 它的来源是：原始文本的第 {best_chunk_id + 1} 块")

# 假设你已经拿到了 best_match (检索出来的原文本块) 和 user_query (用户问题)

    # ====== 6. 提示词组装与答案生成 ======
    print("\n====== 5. 大语言模型生成 (Generation) ======")
    my_generator = RAGGenerator()

    # 将用户问题和检索到的文本块，融合锻造成超级提示词
    final_prompt = my_generator.build_prompt(query=user_query, context=best_match)
    
    # 模拟发送给大模型
    print("🚀 正在向大模型发送组装好的提示词...\n")
    response = my_generator.generate(final_prompt,model_name="glm-4-flash")
    
    print("✨ 大模型最终接收到的完整内容是：")
    print("-" * 50)
    print(response)
    print("-" * 50)
    
 