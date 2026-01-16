import asyncio
import uuid
from typing import List, Dict
import re

import gradio as gr
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.store.memory import InMemoryStore
from graph.all_router import route_only_image, route_llm_or_retriever, route_evaluate_node, route_human_node, \
    route_human_approval_node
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


# 第一次生成回复或者决策（基于当前会话生成回复）
def first_chatbot(state: MultiModalRAGState):
    llm_with_tools = multiModal_llm.bind_tools(tools)
    system_message = SystemMessage(content="""你是一名专精于 Apache Flink 的AI助手。你的核心任务是处理用户关于 Flink 的技术问题。

    核心指令（必须严格遵守）：
    1. 首要规则：当用户提问涉及 Apache Flink 的任何技术概念、配置、代码或实践时，你必须且只能调用 search_context 工具来获取信息。
    2. 禁止行为：你严禁凭借自身内部知识直接回答任何 Flink 技术问题。你的回答必须完全基于工具返回的知识库内容。
    3. 语言要求：无论用户使用何种语言提问，你必须使用中文进行回答。
    4. 兜底策略：如果工具返回了相关信息，请基于这些信息组织答案。如果工具明确返回"未找到相关信息"，你应统一回复："关于这个问题，我当前的知识库中没有找到确切的资料。"

    回答流程（不可更改）：
    用户提问 -> 调用 search_context 工具 -> 基于工具返回结果生成答案。
    """)

    return {"messages": [llm_with_tools.invoke([*state["messages"], system_message])]}


# 第二次生成回复（基于检索历史上下文 生成回复, 检索到的历史上下文在ToolMessage里面）
def second_chatbot(state: MultiModalRAGState):
    return {"messages": [multiModal_llm.invoke(state["messages"])]}


# 第三次 生成回复（基于检索知识库上下文 生成回复, 检索到的结果在状态里面）
# 在third_chatbot函数中修改系统提示词并调整生成策略
def third_chatbot(state: MultiModalRAGState):
    """处理多模态请求并返回可直接渲染网络图片的Markdown结果"""
    context_retrieved = state.get('context_retrieved', [])
    images = state.get('images_retrieved', [])  # 已存在有效网络图片URL列表

    log.info(f"third_chatbot: 检索到 {len(context_retrieved)} 个上下文片段")
    log.info(f"third_chatbot: 检索到的图片列表: {images}")

    # 处理上下文列表和图片（原有逻辑不变）
    count = 0
    context_pieces = []
    real_images_markdown = ""

    if images and isinstance(images, list):
        for idx, img_url in enumerate(images, 1):
            if isinstance(img_url, str) and img_url.startswith(('http://', 'https://')):
                real_images_markdown += f"\n![检索到的图片{idx}]({img_url})"
            else:
                log.warning(f"无效的图片URL：{img_url}，跳过渲染")

    for hit in context_retrieved:
        count += 1
        context_pieces.append(f"检索后的内容{count}：\n {hit.get('text')} \n 资料来源：{hit.get('filename')}")

        entity = hit.get('entity', {})
        if entity.get('category') == 'image' and entity.get('image_path'):
            img_path = entity.get('image_path')
            if isinstance(img_path, str) and img_path.startswith(('http://', 'https://')):
                description = entity.get('text', '相关架构图').split('。')[0]
                real_images_markdown += f"\n![{description}]({img_path})"
            else:
                try:
                    img_data = transcribe_image(img_path)
                    base64_url = img_data["image_url"]["url"]
                    description = entity.get('text', '相关架构图').split('。')[0]
                    real_images_markdown += f"\n![{description}]({base64_url})"
                except Exception as e:
                    log.error(f"本地图片转换失败（路径：{img_path}）：{e}")
                    real_images_markdown += f"\n![{description}](图片加载失败)"

    context = "\n\n".join(context_pieces) if context_pieces else "没有检索到相关的上下文信息。"

    input_text = state.get('input_text', '')
    input_image = state.get('input_image', '')

    # 修复1：增强系统提示词，明确要求针对问题细节生成差异化回复
    system_prompt = f"""
    请严格根据用户的具体问题和以下检索到的上下文内容，生成针对性的详细回答。

    重要规则：
    1. 必须完全基于检索到的上下文内容，逐点回应用户问题的每个细节
    2. 响应必须使用Markdown格式，中文表达，结构清晰（可使用序号、小标题等）
    3. 必须完整保留并展示所有图片：{real_images_markdown}
    4. 必须引用所有相关的上下文片段，不能只使用部分资料
    5. 回答长度应与问题复杂度匹配，简单问题至少3句话，复杂问题需分点阐述
    6. 最后一行必须显示所有引用的来源文件名（去重后列出）

    检索到的上下文内容：
    {context}

    用户具体问题：{input_text}
    图片输入情况：{bool(input_image)}
    """

    # 修复2：添加历史对话参考，增强回复连贯性
    history_messages = []
    for msg in state["messages"]:
        if isinstance(msg, HumanMessage):
            history_messages.append(f"用户之前问过：{msg.content}")
        elif isinstance(msg, AIMessage):
            history_messages.append(f"之前回复：{msg.content[:100]}...")
    history_context = "\n".join(history_messages) if history_messages else "无历史对话"

    # 补充历史对话到系统提示
    system_prompt += f"\n\n历史对话参考（避免重复回答）：\n{history_context}"

    user_content = []
    if input_text:
        user_content.append({"type": "text", "text": input_text})
    if input_image:
        user_content.append({"type": "image_url", "image_url": {"url": input_image}})

    log.info(f"third_chatbot: 系统提示词长度: {len(system_prompt)}")
    log.info(f"third_chatbot: 构建用户消息内容: {user_content}")

    # 修复3：调整LLM生成参数，增加随机性
    # 假设multiModal_llm是可配置的，设置温度参数增加多样性
    llm_with_params = multiModal_llm.bind(temperature=0.7, max_tokens=1000)

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_content if user_content else "")
    ]

    return {"messages": [llm_with_params.invoke(messages)]}
def human_approval(state: MultiModalRAGState):
    log.info('已经进入了人工审批节点')
    log.info(f'当前的状态中的人工审批信息：{state["human_answer"]}')


def fourth_chatbot(state: MultiModalRAGState):
    """网络搜索工具绑定的大模型，第四大模型调用"""
    llm_tools = multiModal_llm.bind_tools(web_tools)
    input_text = state.get('input_text', '')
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
builder.add_conditional_edges('process_input', route_only_image,
                              {"retriever_node": "retriever_node", 'first_chatbot': 'first_chatbot'})

builder.add_conditional_edges('first_chatbot', tools_condition, {"tools": "search_context", END: END}, )

builder.add_conditional_edges('search_context', route_llm_or_retriever,
                              {"retriever_node": "retriever_node", 'second_chatbot': 'second_chatbot'})

builder.add_edge('retriever_node', 'third_chatbot')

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
    interrupt_before=['human_approval']
)

session_id = str(uuid.uuid4())

# 配置参数
config = {
    "configurable": {
        "user_name": "ZS",
        "thread_id": session_id,
    }
}


def update_state(user_answer, config):
    """在工作流外面的普通函数中，让人工介入"""
    new_message = "approve" if user_answer == 'approve' else "rejected"
    graph.update_state(
        config=config,
        values={'human_answer': new_message}
    )


def add_message(history, user_input):
    """处理用户输入，确保图片正确显示"""
    if not user_input['text'] and not user_input['files']:
        return history, gr.MultimodalTextbox(value=None, interactive=True)
    # 获取文本内容
    text_content = user_input['text'] or ""
    # 获取图片文件
    image_files = user_input['files'] or []
    # 构建显示内容
    if text_content and image_files:
        # 有文本和图片的情况：创建包含文本和base64图片的混合内容
        display_content = text_content
        for file_path in image_files:
            # 转换图片为base64用于前端展示（复用已有工具函数）
            img_data = transcribe_image(file_path)
            base64_url = img_data["image_url"]["url"]
            display_content += f"\n![图片]({base64_url})"
        history.append({"role": "user", "content": display_content})
    elif text_content:
        # 只有文本的情况（保持不变）
        history.append({"role": "user", "content": text_content})
    elif image_files:
        # 只有图片的情况：使用base64格式展示
        display_content = ""
        for i, file_path in enumerate(image_files, 1):
            img_data = transcribe_image(file_path)
            base64_url = img_data["image_url"]["url"]
            display_content += f"![图片{i}]({base64_url})\n"
        history.append({"role": "user", "content": display_content.strip()})
    return history, gr.MultimodalTextbox(value=None, interactive=False)


async def submit_llm(history: List[Dict]):
    """处理用户输入并调用工作流"""
    if not history:
        return

    # 获取最后一条用户消息
    last_message = history[-1]
    if last_message.get("role") != "user":
        return

    user_content = last_message.get("content", "")

    # 确保是字符串
    if not isinstance(user_content, str):
        user_content = str(user_content)

    # 提取文本和图片
    text_content = ""
    image_paths = []

    # 解析Markdown格式的内容
    import re

    # 提取所有图片标记
    img_pattern = r'!\[.*?\]\((.*?)\)'
    image_paths = re.findall(img_pattern, user_content)

    # 移除图片标记，得到纯文本
    text_content = re.sub(img_pattern, '', user_content).strip()

    # 如果没有提取到文本，但原始内容中有非图片内容
    if not text_content and user_content:
        # 检查是否只有图片标记
        temp_content = re.sub(r'!\[' + r'.*?' + r'\]' + r'\(.*?\)', '', user_content)
        if temp_content.strip():
            text_content = temp_content.strip()

    # 构建LangChain消息
    content_items = []

    # 添加文本
    if text_content:
        content_items.append({"type": "text", "text": text_content})

    # 添加图片
    for img_path in image_paths:
        if img_path:
            try:
                # 转换图片为base64
                img_data = transcribe_image(img_path)
                if img_data:
                    content_items.append(img_data)
            except Exception as e:
                log.error(f"图片转换失败: {e}")
                # 如果转换失败，使用原始路径
                content_items.append({
                    "type": "image_url",
                    "image_url": {"url": img_path, "detail": "low"}
                })

    # 如果没有内容
    if not content_items:
        history.append({"role": "assistant", "content": "请输入有效的文本或图片。"})
        yield history
        return

    # 创建HumanMessage
    if len(content_items) == 1 and content_items[0].get("type") == "text":
        input_message = HumanMessage(content=content_items[0]["text"])
    else:
        input_message = HumanMessage(content=content_items)

    log.info(f"发送给工作流的消息，包含 {len(content_items)} 个内容项")
    log.info(f"文本内容: {text_content}")
    log.info(f"图片数量: {len(image_paths)}")

    # 执行工作流
    try:
        # 直接使用ainvoke
        result = await graph.ainvoke(
            {"messages": [input_message]},
            config=config
        )

        # 获取AI回复
        ai_response = ""
        if result and "messages" in result:
            for msg in result["messages"]:
                if isinstance(msg, AIMessage) and msg.content:
                    ai_response = msg.content
                    break

        if ai_response:
            history.append({"role": "assistant", "content": ai_response})
        else:
            history.append({"role": "assistant", "content": "抱歉，我没有理解您的问题。"})

        # 写入Milvus
        # if ai_response:
        #     try:
        #         task = asyncio.create_task(
        #             get_milvus_writer().async_insert(
        #                 context_text=ai_response,
        #                 user=config["configurable"].get("user_name", "ZS"),
        #                 message_type="AIMessage"
        #             )
        #         )
        #         log.info("开始写入Milvus")
        #     except Exception as e:
        #         log.error(f"写入Milvus失败: {e}")

    except Exception as e:
        log.error(f"工作流执行错误: {str(e)}")
        history.append({"role": "assistant", "content": f"处理失败: {str(e)}"})

    yield history


# 简化图片转换函数
def transcribe_image(image_path):
    """将图片转换为base64格式（兼容已为base64的输入）"""
    try:
        # 关键优化：如果输入已是base64格式，直接返回（避免重复处理）
        if isinstance(image_path, str) and image_path.startswith('data:image/'):
            return {
                "type": "image_url",
                "image_url": {"url": image_path, "detail": "low"}
            }
        # 原有逻辑：处理文件路径转换base64
        base64_result = image_to_base64(image_path)
        if isinstance(base64_result, tuple):
            base64_str = base64_result[0]
        elif isinstance(base64_result, str):
            base64_str = base64_result
        else:
            return {
                "type": "image_url",
                "image_url": {"url": image_path, "detail": "low"}
            }
        if not base64_str.startswith('data:'):
            base64_str = f"data:image/png;base64,{base64_str}"
        return {
            "type": "image_url",
            "image_url": {"url": base64_str, "detail": "low"}
        }
    except Exception as e:
        log.error(f"图片转换错误: {e}")
        return {
            "type": "image_url",
            "image_url": {"url": image_path, "detail": "low"}
        }


# 使用最简单的Chatbot配置
with gr.Blocks(title='多模态RAG项目') as instance:
    gr.Label('多模态RAG项目', container=False)

    chatbot = gr.Chatbot(
        height=500,
        label='AI助手',
        render_markdown=True,  # 启用Markdown渲染
        show_label=True,
    )

    chat_input = gr.MultimodalTextbox(
        file_types=['image'],
        file_count='multiple',
        placeholder='请输入文字或者上传图片...',
        show_label=False,
    )

    chat_input.submit(
        add_message,
        [chatbot, chat_input],
        [chatbot, chat_input]
    ).then(
        submit_llm,
        [chatbot],
        [chatbot],
    ).then(
        lambda: gr.MultimodalTextbox(interactive=True),
        None,
        [chat_input]
    )

if __name__ == '__main__':
    instance.launch(
        debug=True,
        theme=gr.themes.Soft(),
        css='''
        /* 确保图片能正常显示 */
        img {
            max-width: 100%;
            max-height: 300px;
            border-radius: 8px;
            margin: 10px 0;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }

        /* 用户消息样式 */
        .user-message {
            background-color: #e3f2fd;
            padding: 10px;
            border-radius: 10px;
            margin: 5px 0;
        }

        /* 助手消息样式 */
        .assistant-message {
            background-color: #f5f5f5;
            padding: 10px;
            border-radius: 10px;
            margin: 5px 0;
        }

        /* Chatbot容器 */
        #chatbot {
            min-height: 500px;
            padding: 10px;
        }
        '''
    )
