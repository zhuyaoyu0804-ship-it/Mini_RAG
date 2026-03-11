
class TextLoader:
    def __init__(self, file_path: str):
        self.file_path = file_path
        
    def load_text(self) -> str:
        """
        要求：
        1. 读取 txt 文件内容
        2. 清除文本中连续的多个空行，替换为单行
        3. 返回清洗后的纯文本字符串
        """
        # 你的代码写在这里...
        with open(self.file_path, 'r', encoding='utf-8') as file:
            raw_text = file.read()
        while '\n\n\n' in raw_text:
            raw_text = raw_text.replace('\n\n\n', '\n\n')
        cleaned_text = raw_text
        return cleaned_text

     