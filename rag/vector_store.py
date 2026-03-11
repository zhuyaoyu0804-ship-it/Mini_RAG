# vector_store.py
import numpy as np
import pickle
import os
from typing import List, Tuple

class VectorStore:
    def __init__(self, save_path: str = "vector_db.pkl"):
        """
        初始化时指定数据保存在哪个文件里。
        """
        self.save_path = save_path
        self.chunks = []
        self.vectors = None

    def save(self, chunks: List[str], vectors: List[List[float]]):
        """
        【你需要完成的核心任务 1】
        把 chunks 和 vectors 保存到本地。
        提示：可以用 pickle.dump() 将一个包含 (chunks, vectors) 的字典或元组存入文件。
        """
        # 你的代码写在这里...
        with open(self.save_path,'wb') as f:
            pickle.dump((chunks,vectors),f)
        print(f"✅ 成功将 {len(chunks)} 条数据持久化保存至 {self.save_path}")

    def load(self) -> Tuple[List[str], np.ndarray]:
        """
        【你需要完成的核心任务 2】
        从本地文件读取 chunks 和 vectors。
        如果没有找到文件，要优雅地抛出异常或返回空。
        """
        if not os.path.exists(self.save_path):
            raise FileNotFoundError("未找到本地向量库，请先运行 build_index.py 进行构建！")
        
        with open(self.save_path,'rb') as f:
            chunks,vectors=pickle.load(f)    
        # 你的代码写在这里...
        # 返回值要是：(文本块列表, Numpy向量矩阵)
        return chunks,vectors