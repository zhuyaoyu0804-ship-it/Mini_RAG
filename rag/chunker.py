from typing import List

class TextChunker:
    def __init__(self, chunk_size: int = 500, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap
        
    def split_text(self, text: str) -> List[str]:
        """
        要求：
        1. 根据 chunk_size 和 overlap 对字符串进行滑动窗口切片
        2. 【核心】如果最后一块剩余的字符数小于等于 overlap（或者你自己定一个阈值），
           请不要让它单独成为一个 chunk，而是将它拼接到上一个 chunk 的尾部！
        3. 返回切分后的字符串列表
        """
        # 你的代码写在这里...
        chunks = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            if end > len(text):
                end = len(text)
            if end - start <= self.overlap:
                if len(chunks) == 0:
                    chunk = text[start:]
                    chunks.append(chunk)
                else:
                    chunk = text[start:]
                    chunks[-1] += chunk
                break
            else:
                chunk = text[start:end]
                chunks.append(chunk)
                start += self.chunk_size - self.overlap
        return chunks