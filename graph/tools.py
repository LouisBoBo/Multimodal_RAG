
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from pymilvus import AnnSearchRequest, WeightedRanker

from graph.evaluate_node import rag_evaluator
from milvus_db.collections_operator import client, CONTEXT_COLLECTION_NAME

from my_llm import zhipuai_client
from utils.embeddings_utils import call_dashscope_once
from utils.log_utils import log


@tool('search_context', parse_docstring=True)
async def search_context(query: str=None, user_name: str=None) -> str:
    """
    根据用户的输入，检索与查询相关的历史上下文信息，然后给出正确的回答。

    Args:
        query: (可选)用户刚刚输入的文本内容。
        user_name: (可选)当前的用户名。

    Returns:
        从历史上下文中检索到的结果。

    """
    if not query or not query.strip():
        log.warning("查询文本为空")
        return "没有找到相关的历史上下文信息。"
    
    # 预处理查询文本
    import re
    processed_query = re.sub(r'\s+', ' ', query.strip())
    
    # 构建文本输入数据
    input_data = [{'text': processed_query}]
    # 调用API获取嵌入向量
    ok, embedding, status, retry_after = call_dashscope_once(input_data)
    
    if not ok:
        log.warning(f"嵌入向量获取失败: {status}")
        return "没有找到相关的历史上下文信息。"
    
    filter_expr = ''
    if user_name:
        filter_expr = f'user == "{user_name}"'   # 过滤搜索

    # 优化检索参数：增加nprobe和检索数量，然后过滤
    dense_search_params = {"metric_type": "IP", "params": {"nprobe": 16}}
    dense_req = AnnSearchRequest(
        [embedding], "context_dense", dense_search_params, limit=8, expr=filter_expr  # 增加limit
    )
    # 降低drop_ratio_search以保留更多重要词语
    sparse_search_params = {"metric_type": "BM25", 'params': {'drop_ratio_search': 0.1}}
    sparse_req = AnnSearchRequest(
        [processed_query], "context_sparse", sparse_search_params, limit=8, expr=filter_expr  # 增加limit
    )

    # 优化混合检索权重：提高dense权重以获得更好的语义匹配
    # 注意：Milvus WeightedRanker 要求权重在 [0, 1] 范围内
    # WeightedRanker(sparse_weight, dense_weight) 参数顺序：第一个是sparse，第二个是dense
    # 使用归一化权重：dense_weight=0.6, sparse_weight=0.4，保持 dense 权重更高的意图
    rerank = WeightedRanker(0.4, 0.6)  # sparse_weight=0.4, dense_weight=0.6
    res = client.hybrid_search(
        collection_name=CONTEXT_COLLECTION_NAME,
        reqs=[sparse_req, dense_req],
        ranker=rerank,  # 重排算法
        limit=8,  # 增加limit
        output_fields=["context_text"]
    )

    # 应用层过滤：根据相似度分数过滤结果
    min_score = 0.5  # 对于IP metric，分数>=0.5才相关
    filtered_results = []
    for hit in res[0]:
        score = getattr(hit, 'distance', None)
        if score is None:
            score = hit.get('distance', 0.0)
        
        if score >= min_score:
            filtered_results.append(hit)
        else:
            log.debug(f"过滤低相关性上下文，分数: {score:.4f} < {min_score}")
    
    log.info(f'上下文检索结果：检索到 {len(res[0])} 条，过滤后 {len(filtered_results)} 条')

    # 去重：避免返回重复的上下文
    seen_texts = set()
    context_pieces = []
    for hit in filtered_results:
        context_text = hit.get('context_text', '').strip()
        if not context_text:
            continue
        
        # 使用文本的前100个字符作为去重键
        text_key = context_text[:100] if len(context_text) > 100 else context_text
        if text_key not in seen_texts:
            seen_texts.add(text_key)
            context_pieces.append(context_text)
    
    # 调用上下文相关性指标评估（如果启用了评估）
    if context_pieces:
        try:
            score = await rag_evaluator.evaluate_context(processed_query, context_pieces)
            log.info(f"上下文检索后，评估分数为: {score}")
            # 如果评估分数太低，清空结果（可选，根据实际需求调整阈值）
            if score < 0.7:  # 调整阈值从1.0到0.7，更宽松
                log.warning(f"上下文相关性评估分数过低: {score}，但保留结果")
                # context_pieces = []  # 注释掉，保留结果
        except Exception as e:
            log.warning(f"上下文相关性评估失败: {e}，继续使用检索结果")

    return "\n".join(context_pieces) if context_pieces else "没有找到相关的历史上下文信息。"



class SearchInput(BaseModel):
    query: str = Field(description='需要搜索的内容或者关键词')


@tool('my_search', args_schema=SearchInput, description='专门搜索互联网中的公开内容')
def my_search(query: str) -> str:
    """搜索互联网上所有的公开内容"""
    try:
        response = zhipuai_client.web_search.web_search(
            search_engine="search_pro",
            search_query=query
        )
        # print(response)
        if response.search_result:
            return "\n\n".join([d.content for d in response.search_result])
        return '没有搜索到任何内容！'
    except Exception as e:
        print(e)
        return '没有搜索到任何内容！'



# ----------------- 辅助函数 -----------------
# def pretty_print_messages(update, last_message=False):
#     is_subgraph = False
#     if isinstance(update, tuple):
#         ns, update = update
#         # skip parent graph updates in the printouts
#         if len(ns) == 0:
#             return
#
#         graph_id = ns[-1].split(":")[0]
#         print(f"Update from subgraph {graph_id}:")
#         print("\n")
#         is_subgraph = True
#
#     for node_name, node_update in update.items():
#         update_label = f"Update from node {node_name}:"
#         if is_subgraph:
#             update_label = "\t" + update_label
#
#         print(update_label)
#         print("\n")
#
#         if not node_update:
#             continue
#         if 'messages' not in node_update:
#             if isinstance(node_update, Sequence) and isinstance(node_update[-1], BaseMessage):
#                 pretty_print_message(node_update[-1])
#             else:
#                 print(node_update)
#             print("--------------\n")
#             continue
#         messages = convert_to_messages(node_update["messages"])
#         if last_message:
#             messages = messages[-1:]
#
#         for m in messages:
#             pretty_print_message(m, indent=is_subgraph)
#         print("\n")
#
#
# def pretty_print_message(message, indent=False):
#     pretty_message = message.pretty_repr(html=True)
#     if not indent:
#         print(pretty_message)
#         return
#
#     indented = "\n".join("\t" + c for c in pretty_message.split("\n"))
#     print(indented)

if __name__ == '__main__':
    # search_context.invoke()
    print(search_context("有界流和无界流的定义", 'text'))