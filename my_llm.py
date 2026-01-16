from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from zhipuai import ZhipuAI

from utils.env_utils import ALIBABA_API_KEY, ALIBABA_BASE_URL, K2_API_KEY, K2_BASE_URL, OPENAI_API_KEY, \
    OPENAI_BASE_URL, ZHIPU_API_KEY

import os

# 从环境变量获取API密钥，如果没有则从env_utils获取
DASHSCOPE_API_KEY = os.getenv('DASHSCOPE_API_KEY') or ALIBABA_API_KEY
if DASHSCOPE_API_KEY:
    os.environ['DASHSCOPE_API_KEY'] = DASHSCOPE_API_KEY
else:
    # 如果都没有设置，给出警告但不阻止运行（某些功能可能不可用）
    import warnings
    warnings.warn("未设置 DASHSCOPE_API_KEY 或 ALIBABA_API_KEY，某些功能可能不可用")

# openai的大模型
# llm = ChatOpenAI(
#     # model='gpt-4o-mini',
#     model='gpt-4o',
#     temperature=0.6,
#     api_key=OPENAI_API_KEY,
#     base_url=OPENAI_BASE_URL,
# )

# embedding = OpenAIEmbeddings(
#     api_key=OPENAI_API_KEY,
#     base_url=OPENAI_BASE_URL,
#     model="text-embedding-3-small",
# )
# print(embedding.embed_query("今天，北京的天气怎么样？"))


llm = ChatOpenAI(  # openai的
    # model="qwen-plus",
    model='qwen3-max',
    api_key=DASHSCOPE_API_KEY or ALIBABA_API_KEY,
    base_url=ALIBABA_BASE_URL or "https://dashscope.aliyuncs.com/compatible-mode/v1",
    temperature=0.5,
)

multiModal_llm = ChatOpenAI(  # 多模态大模型
    model='qwen3-vl-plus',
    api_key=DASHSCOPE_API_KEY or ALIBABA_API_KEY,
    base_url=ALIBABA_BASE_URL or "https://dashscope.aliyuncs.com/compatible-mode/v1",
)

embedding = OpenAIEmbeddings(
    api_key=DASHSCOPE_API_KEY or ALIBABA_API_KEY,
    base_url=ALIBABA_BASE_URL or "https://dashscope.aliyuncs.com/compatible-mode/v1",
    model="text-embedding-v4",
    dimensions=1024,
    check_embedding_ctx_length=False  # 关键参数
)
# print(embedding.embed_query("今天，北京的天气怎么样？"))


#  claude 的大模型调用
# llm = ChatOpenAI(
#     model='claude-3-7-sonnet-20250219',
#     temperature=0.8,
#     api_key=OPENAI_API_KEY,
#     base_url=OPENAI_BASE_URL,
# )

# 官方的deepseek
# llm = ChatOpenAI(
#     # model='deepseek-reasoner',
#     model='deepseek-chat',
#     temperature=0.8,
#     api_key="sk-9161f761cde943ffbf665bb304fb0b2f",
#     base_url="https://api.deepseek.com",
#     # model_kwargs={ "response_format": { "type": "json_object" } },
# )

# 本地vllm 私有化部署的大模型: 采用--tool-call-parser == hermes
# 流式输出的时候，会有错误
# llm = ChatOpenAI(
#     model='qwen3-8b',
#     temperature=0.8,
#     api_key='xx',
#     base_url=LOCAL_BASE_URL,
#     extra_body={'chat_template_kwargs': {'enable_thinking': True}},
# )

# 本地sglang 本地私有化部署的大模型： 采用--tool-call-parser == qwen25
# llm = ChatOpenAI(
#     model='qwen3-8b',
#     temperature=0.8,
#     api_key='xx',
#     base_url='http://i-2.gpushare.com:42124/v1',
#     extra_body={'chat_template_kwargs': {'enable_thinking': True}},
# )

# llm = ChatOpenAI(
#     model='ds-qwen3-8b',
#     temperature=0.5,
#     api_key='',
#     base_url=LOCAL_BASE_URL,
#     # extra_body={'chat_template_kwargs': {'enable_thinking': True}},
# )

# multiModal_llm = ChatOpenAI(  # 多模态大模型
#     model='qwen-omni-3b',
#     api_key='xx',
#     base_url=LOCAL_BASE_URL,
# )


# llm = ChatOpenAI(
#     model='qwen3-max',
#     # model='qwen-plus',
#     # model='qwen3-235b-a22b-thinking-2507',
#     temperature=0.6,
#     api_key=ALIBABA_API_KEY,
#     base_url=ALIBABA_BASE_URL,
#     # extra_body={'enable_thinking': True},
# )

# llm = ChatOpenAI(
#     model='kimi-k2-0711-preview',
#     temperature=0.6,
#     api_key=K2_API_KEY,
#     base_url=K2_BASE_URL,
#     # extra_body={'enable_thinking': True},
# )

# print(llm.invoke(input=[{"role": "user", "content": "今天，北京的天气怎么样？"}]))

zhipuai_client = ZhipuAI(api_key=ZHIPU_API_KEY) if ZHIPU_API_KEY else None
