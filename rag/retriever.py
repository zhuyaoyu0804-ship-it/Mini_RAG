# retriever.py
import numpy as np
from typing import List

class VectorRetriever:
    def __init__(self, document_chunks: List[str], document_vectors: List[List[float]]):
        """
        初始化时，把我们昨天切好的文本块，和算好的向量一起存进这个“记忆体”中。
        """
        self.chunks = document_chunks
        # 转换为 numpy 数组以便进行高效的高维矩阵运算
        self.vectors = np.array(document_vectors) 
        
    def cosine_similarity(self, vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """
        【核心任务 1】计算两个向量的余弦相似度。
        提示：
        1. 使用 np.dot() 计算点积。
        2. 使用 np.linalg.norm() 计算向量的模长。
        3. 返回 (点积 / (vec_a模长 * vec_b模长)) 的结果。
        """
        # 你的代码写在这里...
        dot_product = np.dot(vec_a,vec_b)
        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)
        similarity = dot_product / (norm_a * norm_b + 1e-10)
        return float(similarity)
        
    def search(self, query_vector: List[float], top_k: int = 1) -> tuple[str,int]:
        """
        【核心任务 2】找出与 query_vector 最相似的文本块。
        流程：
        1. 遍历 self.vectors 中的每一个文档向量。
        2. 计算它与 query_vector 的 cosine_similarity。
        3. 找出得分最高（最接近1）的那一个。
        4. 返回对应的 self.chunks 里的原始文本。
        """
        q_vec = np.array(query_vector)
        best_score = -1.0
        best_chunk = ""
        best_chunk_id = -1
        
        # 你的代码写在这里... (遍历并打擂台寻找最高分)
        for i, doc_vec in enumerate(self.vectors):
            score = self.cosine_similarity(q_vec, doc_vec)
            if score > best_score:
                best_score = score
                best_chunk = self.chunks[i]
                best_chunk_id = i
        return best_chunk, best_chunk_id