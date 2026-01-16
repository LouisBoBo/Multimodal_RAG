import asyncio
import uuid
from typing import List, Dict

import gradio as gr
from gradio import ChatMessage
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.store.memory import InMemoryStore
from graph.all_router import route_only_image, route_llm_or_retriever, route_evaluate_node, route_human_node, \
    route_human_approval_node, route_after_retriever
from graph.evaluate_node import evaluate_answer
from graph.my_state import MultiModalRAGState, InvalidInputError
from graph.print_messages import pretty_print_messages
from graph.save_context import get_milvus_writer
from graph.search_node import SearchContextToolNode, retriever_node
from graph.tools import search_context, my_search
from my_llm import multiModal_llm, llm
from utils.common_utils import draw_graph
from utils.embeddings_utils import image_to_base64
from utils.log_utils import log

# 上下文检索工具列表
tools = [search_context]

# 网络搜索工具列表
web_tools = [my_search]


# 工作流节点函数
def process_input(state: MultiModalRAGState, config: RunnableConfig):
    """处理用户输入"""
    user_name = config['configurable'].get('user_name', 'ZS')
    last_message = state["messages"][-1]
    log.info(f"用户 {user_name} 输入：{last_message}")

    input_type = 'empty'
    text_content = None
    image_url = None

    if isinstance(last_message, HumanMessage):
        content = last_message.content

        # 新增：如果 content 是空列表或空字符串，直接返回错误
        if not content or (isinstance(content, list) and len(content) == 0):
            log.warning(f"用户 {user_name} 输入内容为空")
            return {
                "input_type": input_type,
                "user": user_name,
                "input_text": text_content,
                "input_image": image_url,
                "error": "输入内容为空，请提供文本或图片"
            }

        # 处理多模态消息（list 类型）
        if isinstance(content, list):
            for item in content:
                if item.get("type") == "text":
                    text_content = item.get("text", "").strip()
                elif item.get("type") == "image_url":
                    url = item.get("image_url", {}).get('url')
                    if url:
                        image_url = url

        # 处理纯文本消息（str 类型）
        elif isinstance(content, str):
            text_content = content.strip()
            input_type = 'only_text'

    else:
        raise InvalidInputError(f"用户输入的消息类型错误！原始输入：{last_message}")

    # 修正输入类型判断逻辑
    if text_content and image_url:
        input_type = 'text_and_image'
    elif text_content:
        input_type = 'only_text'
    elif image_url:
        input_type = 'only_image'

    return {
        "input_type": input_type,
        "user": user_name,
        "input_text": text_content,
        "input_image": image_url
    }


# 第一次生成回复或者决策（基于当前会话生成回复，仅在本地知识库没有结果时调用）
def first_chatbot(state: MultiModalRAGState):
    # llm_with_tools = llm.bind_tools(tools)
    llm_with_tools = multiModal_llm.bind_tools(tools)
    # 修改后的系统提示词示例
    system_message = SystemMessage(content="""你是一名专精于 Apache Flink 的AI助手。你的核心任务是处理用户关于 Flink 的技术问题。

    # 核心指令（必须严格遵守）：
    1.  **首要规则**：当用户提问涉及 Apache Flink 的任何技术概念、配置、代码或实践时，你**必须且只能**调用 `search_context` 工具来获取信息。
    2.  **禁止行为**：你**严禁**凭借自身内部知识直接回答任何 Flink 技术问题。你的回答必须完全基于工具返回的知识库内容。
    3.  **语言要求**：无论用户使用何种语言提问，你**必须**使用中文进行回答。
    4.  **兜底策略**：如果工具返回了相关信息，请基于这些信息组织答案。如果工具明确返回"未找到相关信息"或"没有找到相关的历史上下文信息"，你应统一回复："关于这个问题，我当前的知识库中没有找到确切的资料。"

    # 回答流程（不可更改）：
    用户提问 -> 调用 `search_context` 工具 -> 基于工具返回结果生成答案。
    """)
    # system_message = SystemMessage(
    #     content='你是一个Flink分布式计算引擎的专家，如果输入给你的信息中包含相关内容，直接回答。否则不要自己直接回答用户的问题，一定调用工具和知识库来补充，生成最终的答案。')

    return {"messages": [llm_with_tools.invoke([*state["messages"], system_message])]}


# 第二次生成回复（基于检索历史上下文 生成回复, 检索到的历史上下文在ToolMessage里面）
def second_chatbot(state: MultiModalRAGState):
    return {"messages": [multiModal_llm.invoke(state["messages"])]}


# 第三次 生成回复（基于检索知识库上下文 生成回复, 检索到的结果在状态里面）
def third_chatbot(state: MultiModalRAGState):
    """处理多模态请求并返回Markdown格式的结果"""
    context_retrieved = state.get('context_retrieved')
    images = state.get('images_retrieved')

    # 处理上下文列表
    count = 0
    context_pieces = []
    for hit in context_retrieved:
        count += 1
        context_pieces.append(f"检索后的内容{count}：\n {hit.get('text')} \n 资料来源：{hit.get('filename')}")

    context = "\n\n".join(context_pieces) if context_pieces else "没有检索到相关的上下文信息。"

    input_text = state.get('input_text')
    input_image = state.get('input_image')

    # 构建系统提示词
    system_prompt = f"""你是一名专精于 Apache Flink 的AI助手。请根据用户的问题和以下检索到的上下文内容生成准确、相关的回答。

**核心要求：**
1. **必须基于上下文内容回答**：你的回答必须完全基于以下检索到的上下文内容。如果上下文内容中没有直接相关的答案，请明确说明"根据检索到的上下文，没有找到直接相关的信息"。
2. **准确理解用户问题**：仔细理解用户问题的核心意图，确保回答与问题高度相关。
3. **使用Markdown格式**：响应必须使用Markdown格式，包括标题、列表、代码块等。
4. **使用中文回答**：所有回答必须使用中文。
5. **显示相关图片**：如果检索到了相关图片（图片路径列表：{images}），请在回答文字下方使用Markdown图片语法显示：![图片描述](图片URL)
6. **标注来源**：在回答的最后，标注"资料来源："并列出所有引用的文件名。

**上下文内容：**
{context}

**重要提醒：**
- 如果上下文内容与用户问题不完全匹配，请明确说明这一点
- 不要编造或猜测答案，只基于提供的上下文内容回答
- 如果上下文内容不完整或不够准确，请在回答中说明
"""

    # 构建用户消息内容
    user_content = []
    if input_text:
        user_content.append({"type": "text", "text": input_text})
    if input_image:
        user_content.append({"type": "image_url", "image_url": {"url": input_image}})
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("user", user_content)
        ]
    )

    chain = prompt | multiModal_llm

    return {"messages": [chain.invoke({'context': context})]}


def human_approval(state: MultiModalRAGState):
    """人工审批节点：记录审批状态，不执行任何操作"""
    human_answer = state.get('human_answer', '').strip().lower()
    log.info(f'已经进入了人工审批节点，当前审批状态：{human_answer}')
    
    # 如果已经审批，直接返回，不执行任何操作
    if human_answer == 'approve':
        log.info("用户已审批，审批节点直接返回，等待路由到END")
        return {}
    
    # 如果未审批或拒绝，也直接返回，等待路由到搜索流程
    log.info(f"用户审批状态：{human_answer}，等待路由到搜索流程")
    return {}


def fourth_chatbot(state: MultiModalRAGState):
    """网络搜索工具绑定的大模型，第四大模型调用"""
    llm_tools = multiModal_llm.bind_tools(web_tools)
    input_text = state.get('input_text')
    # result = interrupt({})  # 动态的人工介入， 中断后，人工开始填写人工回复。接下来开始恢复工作流（从开始节点到当前的interrupt点重复执行）
    system_message = SystemMessage(
        content='你是一个智能体助手，一定要优先调用互联网搜索工具，请根据用户输入和互联网搜索结果，生成回复。')
    message = HumanMessage(
        content=[
            {"type": "text", "text": input_text},
        ],
    )
    return {"messages": [llm_tools.invoke([system_message, message])]}


checkpointer = InMemorySaver()
store = InMemoryStore()

# 创建图
builder = StateGraph(MultiModalRAGState)

# 添加节点
builder.add_node("process_input", process_input)

builder.add_node("first_chatbot", first_chatbot)

search_context_node = SearchContextToolNode(tools=tools)
builder.add_node("search_context", search_context_node)
builder.add_node("retriever_node", retriever_node)
builder.add_node("second_chatbot", second_chatbot)
builder.add_node("third_chatbot", third_chatbot)
builder.add_node("evaluate_node", evaluate_answer)
builder.add_node("human_approval", human_approval)
builder.add_node("fourth_chatbot", fourth_chatbot)
builder.add_node("web_search_node", ToolNode(tools=web_tools))

# 添加边
builder.add_edge(START, 'process_input')
# 所有输入都优先进入本地知识库检索节点（retriever_node）
builder.add_edge('process_input', 'retriever_node')

# 本地知识库检索后，根据结果路由
# 如果检索到结果 -> third_chatbot 生成答案
# 如果没有检索到结果 -> first_chatbot 调用搜索工具
builder.add_conditional_edges('retriever_node', route_after_retriever,
                              {"third_chatbot": "third_chatbot", 'first_chatbot': 'first_chatbot'})

# first_chatbot 调用搜索工具（历史上下文或网络搜索）
builder.add_conditional_edges('first_chatbot', tools_condition, {"tools": "search_context", END: END}, )

# search_context 工具执行后，进入 second_chatbot 生成答案
builder.add_conditional_edges('search_context', route_llm_or_retriever,
                              {"second_chatbot": 'second_chatbot', 'third_chatbot': 'third_chatbot'})

# builder.add_edge('second_chatbot', 'evaluate_node')  # 任何结果，都要进行RAGAS的评估

builder.add_conditional_edges('third_chatbot', route_evaluate_node, {"evaluate_node": "evaluate_node", END: END}, )
builder.add_conditional_edges('evaluate_node', route_human_node, {"human_approval": "human_approval", END: END}, )
builder.add_conditional_edges('human_approval', route_human_approval_node,
                              {"fourth_chatbot": "fourth_chatbot", END: END}, )
builder.add_conditional_edges(
    "fourth_chatbot",
    tools_condition,
    {"tools": "web_search_node", END: END},
)
builder.add_edge('web_search_node', 'fourth_chatbot')

graph = builder.compile(
    checkpointer=checkpointer,
    store=store,
    interrupt_before=['human_approval']  # 添加中断点   静态的人工介入， 当恢复工作流时，会从中断点开始恢复工作流
)

# draw_graph(graph, 'graph_rag.png')

# 全局配置：用于存储每个用户的会话ID
# 使用字典来管理不同用户的会话，key是用户标识，value是thread_id
user_sessions = {}


def update_state(user_answer, config):
    """在工作流外面的普通函数中，让人工介入"""
    # 处理用户输入，支持字符串或列表格式，并转换为小写进行比较
    try:
        if isinstance(user_answer, list):
            # 如果是列表，提取文本内容
            text_content = ""
            for item in user_answer:
                if isinstance(item, dict) and item.get('type') == 'text':
                    text_content = item.get('text', '').strip()
                    break
                elif isinstance(item, str):
                    text_content = item.strip()
                    break
            user_answer = text_content if text_content else ""
        elif isinstance(user_answer, str):
            user_answer = user_answer.strip()
        else:
            user_answer = str(user_answer).strip() if user_answer else ""
        
        # 转换为小写进行比较，确保大小写不敏感
        user_answer_lower = user_answer.lower() if user_answer else ""
        if user_answer_lower == 'approve':
            new_message = "approve"
            log.info(f"用户已审批，设置 human_answer 为: {new_message}")
        else:
            new_message = "rejected"
            log.info(f"用户拒绝或输入无效，设置 human_answer 为: {new_message}")
        
        # 把人为输入的，存入图的state中
        graph.update_state(
            config=config,
            values={'human_answer': new_message}
        )
        log.info(f"状态已更新，human_answer: {new_message}")
    except Exception as e:
        log.error(f"更新状态时发生错误: {e}", exc_info=True)
        # 发生错误时，默认设置为 rejected
        try:
            graph.update_state(
                config=config,
                values={'human_answer': 'rejected'}
            )
        except Exception as e2:
            log.error(f"无法更新状态: {e2}", exc_info=True)


#
# async def execute_graph(user_input: str) -> str:
#     """ 执行工作流的函数"""
#     result = ''  # AI助手的最后一条消息
#     current_state = graph.get_state(config)  # 得到实时的状态（短期上下文）
#     if current_state.next:  # 出现了工作流的中断
#         # 通过提供关于请求的更改/改变主意的指示来满足图的继续执行
#         update_state(user_input, config)
#         # 恢复执行工作流
#         async for chunk in graph.astream(None, config, stream_mode='values'):
#             pretty_print_messages(chunk, last_message=True)
#
#         return result
#     else:
#         image_base64 = None
#         text = None
#         if '&' in user_input:
#             text = user_input.split('&')[0]
#             image = user_input.split('&')[1]
#             if image and os.path.isfile(image):
#                 image_base64 = {
#                     "type": "image_url",
#                     "image_url": {"url": image_to_base64(image)[0]},
#                 }
#         elif os.path.isfile(user_input):
#             image_base64 = {
#                 "type": "image_url",
#                 "image_url": {"url": image_to_base64(user_input)[0]},
#             }
#         else:
#             text = user_input
#
#         message = HumanMessage(
#             content=[
#             ]
#         )
#         if text:
#             message.content.append({"type": "text", "text": text})
#         if image_base64:
#             message.content.append(image_base64)
#         async for chunk in graph.astream({'messages': [message]}, config, stream_mode='values'):
#             pretty_print_messages(chunk, last_message=True)
#
#
#     current_state = graph.get_state(config)
#     if current_state.next:  # 出现了工作流的中断
#         output = ("由于系统自我评估后，发现AI的回复不是非常准确，您是否 认可以下输出？\n "
#                   "如果认可，请输入“approve”，否则请输入“rejected”，系统将会重新生成回复！")
#         result = output
#     else:
#         # 异步写入响应到Milvus（把当前工作流执行后的最终结果，保存到上下文的向量数据库中）
#         mess = current_state.values.get('messages', [])
#         if mess:
#             if isinstance(mess[-1], AIMessage):
#                 log.info(f"开始写入Milvus:")
#                 # 异步写入Milvus
#                 task = asyncio.create_task(  # 创建一个多线程异步任务
#                     get_milvus_writer().async_insert(
#                         context_text=mess[-1].content,
#                         user=current_state.values.get('user', 'ZS'),
#                         message_type="AIMessage"
#                     )
#                 )
#
#     return result


# def transcribe_image(image_path):
#     """
#     将任意格式的图片转换为base64编码的data URL
#     :param image_path: 图片路径
#     :return: 包含base64编码的字典
#     """
#     return {
#         "type": "image_url",
#         "image_url": {
#             "url": f"data:image/{image_to_base64(image_path)[0]}",
#             "detail": 'low'
#         }
#     }

def transcribe_image(image_path):
    """
    将任意格式的图片转换为base64编码的data URL
    :param image_path: 图片路径
    :return: 包含base64编码的字典
    """
    base64_result = image_to_base64(image_path)
    if isinstance(base64_result, tuple):
        base64_str = base64_result[0]
    else:
        base64_str = base64_result

    # 检查是否已经是完整的data URL格式
    if base64_str.startswith('data:'):
        return {
            "type": "image_url",
            "image_url": {
                "url": base64_str,
                "detail": 'low'
            }
        }
    else:
        # 如果只是base64字符串，添加data URL前缀
        return {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/png;base64,{base64_str}",
                "detail": 'low'
            }
        }


def get_last_user_after_assistant(history):
    """反向遍历找到最后一个assistant的位置,并返回后面的所有user消息"""
    if not history:
        return None
    if history[-1]["role"] == "assistant":
        return None

    last_assistant_idx = -1
    for i in range(len(history) - 1, -1, -1):
        if history[i]["role"] == "assistant":
            last_assistant_idx = i
            break

    # 如果没有找到assistant
    if last_assistant_idx == -1:
        return history
    else:
        # 从assistant位置向后查找第一个user
        return history[last_assistant_idx + 1:]


# 定义处理提交事件的函数
# def add_message(history, user_input):
#     """将用户输入的消息添加到聊天记录中"""
#     if not user_input['text'] and not user_input['files']:
#         return history, gr.MultimodalTextbox(value=None, interactive=True)
#
#     # 构造统一的多模态 content 列表
#     content = []
#     if user_input['text']:
#         content.append({"type": "text", "text": user_input['text']})
#     for m in user_input['files']:
#         content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_to_base64(m)[0]}"}})
#
#     # 将整个 content 作为一条消息添加到 history
#     history.append({'role': 'user', "content": content})
#
#     return history, gr.MultimodalTextbox(value=None, interactive=False)

def add_message(history, user_input):
    """将用户输入的消息添加到聊天记录中"""
    if not user_input['text'] and not user_input['files']:
        return history, gr.MultimodalTextbox(value=None, interactive=True)

    # 构造统一的多模态 content 列表
    content = []
    if user_input['text']:
        content.append({"type": "text", "text": user_input['text']})

    for m in user_input['files']:
        # 修复：正确处理图片base64编码
        base64_result = image_to_base64(m)
        if isinstance(base64_result, tuple):
            base64_str = base64_result[0]
        else:
            base64_str = base64_result

        # 检查是否已经是完整的data URL格式
        if base64_str.startswith('data:'):
            # 如果已经是完整格式，直接使用
            content.append({"type": "image_url", "image_url": {"url": base64_str}})
        else:
            # 如果只是base64字符串，添加正确的data URL前缀
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_str}"}})

    # 将整个 content 作为一条消息添加到 history
    history.append({'role': 'user', "content": content})
    return history, gr.MultimodalTextbox(value=None, interactive=False)


async def submit_llm(history: List[Dict]):
    """把用户的输入，提到大模型中"""
    user_input_messages = get_last_user_after_assistant(history)
    log.info(user_input_messages)

    content = []  # 把整个用户输入的消息暂存

    if user_input_messages:
        for x in user_input_messages:
            msg_content = x.get('content')

            # 情况1：纯文本（str）
            if isinstance(msg_content, str):
                content.append({'type': 'text', 'text': msg_content.strip()})

            # 情况2：多模态输入（list）
            elif isinstance(msg_content, list):
                for item in msg_content:
                    if item.get('type') == 'text':
                        text = item.get('text', '').strip()
                        if text:
                            content.append({'type': 'text', 'text': text})
                    elif item.get('type') == 'image_url':
                        url = item.get('image_url', {}).get('url')
                        if url:
                            content.append({'type': 'image_url', 'image_url': {'url': url}})

            # 情况3：上传文件（tuple）
            elif isinstance(msg_content, tuple):
                file_path = msg_content[0]  # 得到多媒体的文件路径
                if file_path.endswith((".jpg", ".png", ".jpeg")):
                    file_message = transcribe_image(file_path)
                    if file_message:  # 确保转换成功
                        content.append(file_message)

    # 如果 content 为空，提示用户
    if not content:
        history.append(ChatMessage(role="assistant", content="请输入有效的文本或图片。"))
        yield history
        return

    input_message = HumanMessage(content=content)

    """ 执行工作流的函数"""
    # ========== 关键概念解释：session_id (thread_id) 的作用 ==========
    # 
    # 【什么是 thread_id？】
    # - thread_id 是 LangGraph 中用于标识一个独立对话会话的唯一标识符
    # - 可以理解为：每个 thread_id 对应一个独立的"对话房间"
    #
    # 【thread_id 的作用】
    # 1. 状态隔离：相同 thread_id 的工作流会共享状态（消息历史、中间结果等）
    # 2. 状态独立：不同 thread_id 的工作流是完全独立的，互不影响
    # 3. 上下文保持：在同一个 thread_id 中，可以保持对话的上下文连续性
    # 
    # 【问题场景】
    # - 如果所有对话都用同一个 thread_id，第二次查询时工作流状态中还保留着第一次的消息
    # - 这会导致：第二次问"什么是B"，系统可能用第一次的问题"什么是A"来回复 ❌
    #
    # 【解决方案】
    # - 每次新对话时，创建新的 thread_id，确保工作流状态是全新的
    # - 在同一个对话中（用户和AI的连续交互），使用相同的 thread_id 保持上下文
    #
    # 【判断是否是新对话的方法】
    # - 检查 history：如果 history 中只有用户消息，没有 assistant 回复，说明是新对话
    # - 检查工作流状态：如果工作流状态为空，说明是新对话
    
    user_key = "default_user"  # 可以根据实际需求修改为用户ID
    
    # 修复：每次新问题都创建新的 session_id，确保工作流状态是全新的
    # 判断是否是新问题：检查 history 中最后一条消息是否是用户消息
    # 如果最后一条消息是用户消息，说明用户刚问了新问题，应该创建新的 session_id
    is_new_question = False
    if not history:
        is_new_question = True
    else:
        last_message = history[-1]
        # 如果最后一条消息是用户消息，说明是新问题
        if last_message.get('role') == 'user':
            is_new_question = True
        # 如果最后一条消息是assistant消息，说明是继续之前的对话（比如审批流程）
        else:
            is_new_question = False
    
    if is_new_question:
        # 新问题：创建新的 session_id，确保工作流状态是全新的
        new_session_id = str(uuid.uuid4())
        user_sessions[user_key] = new_session_id
        log.info(f"🆕 新问题开始，创建新的 session_id: {new_session_id}")
    else:
        # 继续之前的对话（比如审批流程）：使用现有的 session_id
        if user_key not in user_sessions:
            # 如果字典中没有，也创建新的（这种情况不应该发生，但作为保护）
            new_session_id = str(uuid.uuid4())
            user_sessions[user_key] = new_session_id
            log.info(f"⚠️ 未找到现有 session_id，创建新的: {new_session_id}")
        else:
            new_session_id = user_sessions[user_key]
            log.info(f"🔄 继续之前的对话，使用现有 session_id: {new_session_id}")
    
    # 创建当前对话的 config（包含 thread_id）
    # 这个 thread_id 决定了工作流的状态隔离：相同 thread_id = 共享状态，不同 thread_id = 独立状态
    config = {
        "configurable": {
            "user_name": "ZS",
            "thread_id": new_session_id,  # 关键：这个 thread_id 决定了工作流的状态隔离
        }
    }
    
    full_response = ""  # 累积完整响应
    tool_calls = []  # 记录工具调用
    inputs = {'messages': [input_message]}
    current_state = graph.get_state(config)  # 得到实时的状态（短期上下文）
    if current_state.next:  # 出现了工作流的中断
        # 通过提供关于请求的更改/改变主意的指示来满足图的继续执行
        user_input = history[-1]['content']
        log.info(f"检测到工作流中断，用户输入: {user_input}")
        update_state(user_input, config)
        
        # 更新状态后，重新获取状态以检查 human_answer
        updated_state = graph.get_state(config)
        human_answer = updated_state.values.get('human_answer', '').strip().lower()
        log.info(f"更新后的 human_answer: {human_answer}")
        
        # 如果用户已审批，直接结束，不继续执行工作流
        if human_answer == 'approve':
            log.info("用户已审批，工作流结束，不继续执行")
            # 获取之前的AI回复作为最终答案
            previous_messages = updated_state.values.get('messages', [])
            final_answer = None
            if previous_messages:
                # 从后往前查找最后一个AI消息
                for msg in reversed(previous_messages):
                    if hasattr(msg, 'content') and msg.content:
                        if isinstance(msg, AIMessage):
                            final_answer = msg.content
                            break
            
            if final_answer:
                # 添加确认消息
                history.append(ChatMessage(role="assistant", content="✓ 您的审批已确认，答案已采纳。"))
            else:
                history.append(ChatMessage(role="assistant", content="✓ 您的审批已确认。"))
            yield history
            return  # 直接返回，不继续执行工作流
            
        # 恢复执行工作流（只有在未审批时才继续）
        log.info(f"用户未审批（human_answer: {human_answer}），继续执行工作流进行搜索")
        inputs = None
        # async for chunk in graph.astream(None, config, stream_mode='values'):
        #     pretty_print_messages(chunk, last_message=True)
    async for chunk in graph.astream(
            inputs,
            config,
            stream_mode=["messages", "updates"],  # 同时监听消息和状态更新
    ):
        if isinstance(chunk, tuple) and 'messages' in chunk:
            for message in chunk[1]:
                # 处理AI消息流式输出
                if isinstance(message, AIMessage) and message.content:
                    full_response += message.content
                    # 更新最后一条消息而非追加
                    if history and isinstance(history[-1], ChatMessage) and 'title' not in history[
                        -1].metadata:
                        history[-1].content = full_response
                    else:
                        history.append(ChatMessage(role="assistant", content=message.content))
                    yield history

                # 处理工具调用消息
                elif isinstance(message, ToolMessage):
                    tool_msg = f"🔧 调用工具: {message.name}\n{message.content}"
                    history.append(ChatMessage(role="assistant", content=tool_msg,
                                               metadata={"title": f"🛠️ Used tool {message.name}"}))
                    yield history

    current_state = graph.get_state(config)
    if current_state.next:  # 出现了工作流的中断
        output = ("由于系统自我评估后，发现AI的回复不是非常准确，您是否 认可以下输出？\n "
                  "如果认可，请输入“approve”，否则请输入“rejected”，系统将会重新生成回复！")
        history.append(ChatMessage(role="assistant", content=output))
        yield history
    else:
        # 异步写入响应到Milvus（把当前工作流执行后的最终结果，保存到上下文的向量数据库中）
        mess = current_state.values.get('messages', [])
        if mess:
            if isinstance(mess[-1], AIMessage):
                log.info(f"开始写入Milvus:")
                # 异步写入Milvus
                task = asyncio.create_task(  # 创建一个多线程异步任务
                    get_milvus_writer().async_insert(
                        context_text=mess[-1].content,
                        user=current_state.values.get('user', 'ZS'),
                        message_type="AIMessage"
                    )
                )


css = '''
#bgc {background-color: #7FFFD4}
.feedback textarea {font-size: 24px !important}
.message { font-family: monospace; }
'''

with gr.Blocks(title='多模态RAG项目') as instance:  # 移除theme和css参数
    gr.Label('多模态RAG项目', container=False)

    # 正确的写法
    chatbot = gr.Chatbot(
        height=450,
        label='AI助手',
        render_markdown=True  # 启用Markdown渲染
    )

    # 多模态输入框
    chat_input = gr.MultimodalTextbox(
        file_types=['image'],
        file_count='multiple',
        placeholder='请输入文字或者图片信息...',
        show_label=False,
        sources=['upload'],
    )

    chat_input.submit(
        add_message,
        [chatbot, chat_input],
        [chatbot, chat_input]
    ).then(
        submit_llm,
        [chatbot],
        [chatbot],
    ).then(  # 回复完成后重新激活输入框
        lambda: gr.MultimodalTextbox(interactive=True),  # 匿名函数重置输入框
        None,  # 无输入
        [chat_input]  # 输出到输入框
    )

if __name__ == '__main__':
    # 启动Gradio的应用 - 将theme和css参数移到launch方法中
    instance.launch(debug=True, theme=gr.themes.Soft(), css=css)

