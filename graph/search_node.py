import asyncio
import os

from langchain_core.messages import ToolMessage

from graph.my_state import MultiModalRAGState
from milvus_db.collections_operator import COLLECTION_NAME, client
from milvus_db.db_retriever import MilvusRetriever
from utils.embeddings_utils import call_dashscope_once
from utils.log_utils import log

# 初始化检索器，使用更大的top_k以提高召回率
m_re = MilvusRetriever(COLLECTION_NAME, client, top_k=5)

#  自定义是为了替代：由LangGraph框架自带的ToolNode（有大模型动态传参 来调用工具）
class SearchContextToolNode:
    """自定义类，来执行搜索上下文工具"""

    def __init__(self, tools: list) -> None:
        self.tools_by_name = {tool.name: tool for tool in tools}

    # def __call__(self, inputs: dict):
    #     if messages := inputs.get("messages", []):
    #         message = messages[-1]
    #     else:
    #         raise ValueError("No message found in input")
    #     outputs = []
    #     for tool_call in message.tool_calls:
    #         if tool_call["args"] and 'query' in tool_call["args"]:
    #             query = tool_call["args"]["query"]
    #             log.info(f"开始从上下文中检索：{query}")
    #         else:
    #             query = inputs.get('input_text')
    #         tool_result = self.tools_by_name[tool_call["name"]].invoke(
    #             {'query': query}
    #             # {'query': query, 'user_name': inputs.get('user')}
    #         )
    #         outputs.append(
    #             ToolMessage(
    #                 content=tool_result,
    #                 name=tool_call["name"],
    #                 tool_call_id=tool_call["id"],
    #             )
    #         )
    #     return {"messages": outputs}

    ''' 修改的代码 开始'''

    # 10月18日的代码基础上，修改了一下 因为Tool为异步的，所以调用也必须是异步。

    async def __call__(self, inputs: dict):
        if messages := inputs.get("messages", []):
            message = messages[-1]
        else:
            raise ValueError("No message found in input")

        outputs = []

        # 并行执行所有工具调用
        tasks = []
        for tool_call in message.tool_calls:
            if tool_call.get("args") and 'query' in tool_call["args"]:
                query = tool_call["args"]["query"]
                log.info(f"开始从上下文中检索：{query}")
            else:
                query = inputs.get('input_text')

            # 使用异步调用
            task = self.tools_by_name[tool_call["name"]].ainvoke(
                {'query': query, 'user_name': inputs.get('user')}
            )
            tasks.append((tool_call, task))

        # 等待所有异步调用完成
        tool_results = await asyncio.gather(*[task for _, task in tasks], return_exceptions=True)

        for (tool_call, _), tool_result in zip(tasks, tool_results):
            if isinstance(tool_result, Exception):
                # 错误处理
                tool_result = f"工具执行错误: {str(tool_result)}"

            outputs.append(
                ToolMessage(
                    content=str(tool_result),
                    name=tool_call["name"],
                    tool_call_id=tool_call["id"],
                )
            )

        return {"messages": outputs}


def retriever_node(state: MultiModalRAGState):
    """检索知识库并返回，使用改进的检索策略提高准确性"""
    try:
        input_text = state.get('input_text')
        input_image = state.get('input_image')
        input_type = state.get('input_type')
        
        # 使用改进的retrieve方法，它会自动处理查询预处理、相似度过滤和去重
        if input_type == 'only_image':
            log.info(f"开始从知识库中检索图片：{input_image}")
            # 使用图片路径进行检索
            query = input_image
        elif input_type == 'text_and_image':
            # 对于文本+图片，优先使用文本检索（更准确）
            log.info(f"开始从知识库中检索（文本+图片）：{input_text}")
            query = input_text
        else:
            # 纯文本检索
            log.info(f"开始从知识库中检索文本：{input_text}")
            query = input_text
        
        if not query:
            log.warning("查询内容为空，无法检索")
            return {'context_retrieved': [], 'images_retrieved': []}
        
        # 调用检索方法
        try:
            docs = m_re.retrieve(query, min_score=0.3)  # 降低阈值以提高召回率
        except Exception as e:
            log.error(f"检索失败: {e}", exc_info=True)
            return {'context_retrieved': [], 'images_retrieved': []}
        
        log.info(f"从知识库中检索到 {len(docs)} 条结果")
        
        if len(docs) == 0:
            log.warning(f"检索器返回空结果，查询: {query[:50] if query else 'N/A'}...")
            return {'context_retrieved': [], 'images_retrieved': []}
        
        # 返回文档内容
        images = []  # 图片路径列表
        context_docs = []
        
        for doc in docs:
            try:
                # 提取图片路径
                # 检查是否为图片：category='image' 或 有image_path字段
                category = doc.get('category', '').strip() if doc.get('category') else ''
                image_path = doc.get('image_path', '').strip() if doc.get('image_path') else ''
                
                # 如果是图片或包含图片路径，处理图片
                if category == 'image' or image_path:
                    if not image_path:
                        log.warning(f"检测到图片类别但image_path为空，category: {category}, doc: {doc.get('filename', 'N/A')}")
                    else:
                        log.info(f"处理图片: category={category}, image_path={image_path[:50]}..., filename={doc.get('filename', 'N/A')}")
                        
                        try:
                            # 检查 image_path 是否已经是完整的URL
                            if image_path.startswith(('http://', 'https://')):
                                # 已经是完整的URL，直接使用
                                image_url = image_path
                                log.debug(f"使用完整URL: {image_url}")
                                
                                # 验证URL是否是有效的（过滤掉测试URL如example.com）
                                if 'example.com' in image_url.lower():
                                    log.warning(f"检测到测试URL，跳过: {image_url}")
                                elif image_url and image_url not in images:
                                    images.append(image_url)
                                    log.info(f"✓ 添加图片URL: {image_url}")
                            elif image_path.startswith('/') or os.path.isabs(image_path):
                                # 绝对路径（本地文件系统路径）
                                # 如果是本地文件存在，保留原路径（Gradio可能支持本地路径）
                                if os.path.exists(image_path):
                                    image_url = image_path
                                    log.debug(f"使用本地绝对路径: {image_url}")
                                    if image_url not in images:
                                        images.append(image_url)
                                        log.info(f"✓ 添加本地图片路径: {image_url}")
                                else:
                                    log.warning(f"本地路径不存在，跳过: {image_path}")
                            else:
                                # 相对路径，拼接URL前缀
                                image_url = "https://img.yifuapp.wang/img/" + image_path
                                log.debug(f"拼接URL前缀: {image_url}")
                                if image_url not in images:
                                    images.append(image_url)
                                    log.info(f"✓ 添加图片URL: {image_url}")
                        except Exception as e:
                            log.error(f"处理图片路径时出错: {e}, image_path: {image_path}", exc_info=True)
                            continue
                
                # 构建文档信息
                context_docs.append({
                    "text": doc.get("text", "") or "",
                    "category": doc.get("category", "") or "",
                    "image_path": doc.get("image_path", "") or "",
                    "filename": doc.get("filename", "") or "",
                    "title": doc.get("title", "") or "",
                    "distance": doc.get("distance", 0.0) if doc.get("distance") is not None else 0.0
                })
                
                # 记录检索结果的相似度分数
                if doc.get("distance") is not None:
                    log.debug(f"检索结果相似度: {doc.get('distance'):.4f}, 文件: {doc.get('filename', 'N/A')}")
            except Exception as e:
                log.error(f"处理检索结果时出错: {e}, doc: {doc}", exc_info=True)
                continue
        
        if not context_docs:
            log.warning(f"未检索到相关结果，查询: {query[:50] if query else 'N/A'}...")
        else:
            log.info(f"检索完成：文本 {len(context_docs)} 条，图片 {len(images)} 条")
        
        # 返回并更改状态
        return {'context_retrieved': context_docs, 'images_retrieved': images}
    
    except Exception as e:
        log.error(f"retriever_node执行失败: {e}", exc_info=True)
        # 返回空结果，避免工作流中断
        return {'context_retrieved': [], 'images_retrieved': []}

