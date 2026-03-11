from typing import List
from sentence_transformers import SentenceTransformer

class LocalEmbedder:
    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5", cache_dir: str = "D:/mini_rag/embedding_model"):
        print(f"🚀 正在加载 Embedding 模型: {model_name}，请稍候...")
        # 实例化 SentenceTransformer，指定 GPU 和缓存路径
        self.model = SentenceTransformer(model_name, device="cuda", cache_folder=cache_dir)
        print("✅ 模型加载完毕，显卡已就绪！")
        
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        # 1. 调用底层的编码器，将文本批量转化为向量
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        
        # 2. 【关键修复】执行 tolist() 方法，将 numpy 数组转化为原生的 Python 嵌套列表
        return embeddings.tolist()