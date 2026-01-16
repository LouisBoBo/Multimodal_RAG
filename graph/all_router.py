from langgraph.constants import END

from graph.my_state import MultiModalRAGState
from utils.log_utils import log


def route_only_image(state: MultiModalRAGState):
    """
    动态路由函数：所有输入（包括纯图片、文本、文本+图片）都优先进入本地知识库检索节点
    """
    # 优先使用本地知识库检索，所有输入类型都进入 retriever_node
    return "retriever_node"

def route_after_retriever(state: MultiModalRAGState):
    """
    动态路由函数：检查本地知识库检索结果
    - 如果检索到结果，进入 third_chatbot 生成答案
    - 如果没有检索到结果，进入 first_chatbot 调用搜索工具（历史上下文或网络搜索）
    """
    context_retrieved = state.get('context_retrieved', [])
    images_retrieved = state.get('images_retrieved', [])
    
    log.info(f"路由判断：context_retrieved数量={len(context_retrieved) if context_retrieved else 0}, images_retrieved数量={len(images_retrieved) if images_retrieved else 0}")
    
    # 简单判断：只要有结果就使用本地知识库
    if (context_retrieved and len(context_retrieved) > 0) or (images_retrieved and len(images_retrieved) > 0):
        log.info("✓ 本地知识库检索到结果，进入生成答案流程")
        return 'third_chatbot'
    
    # 没有检索到结果，进入搜索工具流程
    log.info("本地知识库未检索到结果，进入搜索工具流程")
    return 'first_chatbot'


def route_llm_or_retriever(state: MultiModalRAGState):
    """
    动态路由函数：如果历史上下文检索到结果，则进入LLM节点，否则进入知识库检索节点
    注意：此函数用于 search_context 工具之后的路由，保留用于向后兼容
    """
    if messages := state.get("messages", []):
        tool_message = messages[-1]
    else:
        raise ValueError("No message found in input")

    if not tool_message.content or tool_message.content == "没有找到相关的历史上下文信息。":
        # 历史上下文未找到，但本地知识库可能已经检索过了，直接进入生成答案流程
        # 或者可以再次尝试本地知识库检索（但通常不需要）
        log.info("历史上下文未找到，检查本地知识库结果")
        context_retrieved = state.get('context_retrieved', [])
        if context_retrieved and len(context_retrieved) > 0:
            return 'third_chatbot'
        # 如果本地知识库也没有结果，可以尝试再次检索或直接结束
        return 'third_chatbot'  # 即使没有结果，也生成一个提示性的答案
    return 'second_chatbot'



def route_evaluate_node(state: MultiModalRAGState):
    """
    动态路由函数，如果用户仅仅输入图片，则不进行评估（目前RAGAS还不支持多模态评估），其他情况下进入评估节点
    """

    if state.get('input_type') == 'only_image':
        return END
    return 'evaluate_node'

def route_human_node(state: MultiModalRAGState):
    """
    动态路由函数，如果评估后的分值低于0.7，则进入人工介入节点
    """

    if state.get('evaluate_score') >= 0.7:
        return END
    return 'human_approval'


def route_human_approval_node(state: MultiModalRAGState):
    """动态路由函数：处理审批逻辑，默认进入搜索流程"""
    human_answer = state.get('human_answer', '').strip().lower()
    if human_answer == 'approve':
        log.info("用户已审批，流程结束")
        return END
    # 处理空输入或其他指令，默认进入搜索
    log.info(f"用户输入非审批指令（{human_answer}），进入搜索流程")
    return 'fourth_chatbot'

