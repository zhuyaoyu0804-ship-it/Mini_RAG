# generator.py
# 导入通用的 openai 库
from openai import OpenAI
import os

api_key = os.getenv("ZHIPU_API_KEY")


class RAGGenerator:
    def __init__(self):
        """
        初始化时传入你的智谱 API Key。
        【核心魔法】：通过修改 base_url，让 OpenAI 的请求发往智谱的机房。
        """
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://open.bigmodel.cn/api/paas/v4/"  # 👈 智谱的 OpenAI 兼容网关
        )

    def build_prompt(self, query: str, context: str) -> str:
        prompt_template = f"""
你是一个严谨的天体物理学专家。请你严格基于以下【参考资料】来回答【用户问题】。
【重要警告】：如果参考资料中没有包含能够回答该问题的相关信息，请直接回答“根据提供的资料，我无法回答该问题”，严禁你自己胡编乱造！

【参考资料】：
{context}

【用户问题】：
{query}
"""
        return prompt_template.strip()

    def generate(self, prompt: str, model_name: str = "glm-4-flash") -> str:
        """
        调用 API 生成回答。代码写法和原生的 ChatGPT 一模一样！
        """
        print(f"☁️ 正在通过标准 OpenAI 协议呼叫智谱大脑 ({model_name})，请稍候...")
        
        response = self.client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "user", "content": prompt}
            ],
            # 温度设为 0.1，防幻觉，让它做个严谨的读稿机器
            temperature=0.1, 
        )
        
        return response.choices[0].message.content