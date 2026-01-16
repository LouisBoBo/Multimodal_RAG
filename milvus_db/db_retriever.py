import os
from typing import List, Dict, Any

from pymilvus import MilvusClient, AnnSearchRequest, WeightedRanker

from milvus_db.collections_operator import client, COLLECTION_NAME
from utils.embeddings_utils import image_to_base64, call_dashscope_once
from utils.log_utils import log


# --------------------------
# Embedding + Retriever
# --------------------------
class MilvusRetriever:
    def __init__(self, collection_name: str, milvus_client: MilvusClient, top_k: int = 5):
        self.collection_name = collection_name
        self.milvus_client = milvus_client
        self.top_k = top_k
        # 相似度阈值：对于IP（内积）metric，分数越高越好，通常>0.5才相关
        self.min_similarity_score = 0.5
        # 混合检索权重：提高dense权重以获得更好的语义匹配
        # 注意：Milvus WeightedRanker 要求权重在 [0, 1] 范围内
        # 使用归一化权重：dense_weight=0.6, sparse_weight=0.4，保持 dense 权重更高的意图
        self.dense_weight = 0.6
        self.sparse_weight = 0.4

    def _filter_by_similarity(self, results: List, min_score: float = None) -> List:
        """根据相似度分数过滤结果
        
        Args:
            results: 检索结果列表
            min_score: 最小相似度分数，默认使用self.min_similarity_score
            
        Returns:
            过滤后的结果列表
        """
        if min_score is None:
            min_score = self.min_similarity_score
        
        filtered = []
        for hit in results:
            # 获取相似度分数（distance字段）
            score = getattr(hit, 'distance', None)
            if score is None:
                # 如果没有distance字段，尝试从字典中获取
                score = hit.get('distance', 0.0)
            
            # 对于IP metric，分数越高越好
            # 对图片使用更宽松的阈值（图片的相似度分数可能普遍较低）
            category = hit.get("category", "")
            if category and isinstance(category, str):
                category = category.strip()
            else:
                category = ""
            
            image_path = hit.get("image_path", "")
            if image_path and isinstance(image_path, str):
                image_path = image_path.strip()
            else:
                image_path = ""
            
            # 如果是图片，使用更低的阈值
            if category == 'image' or image_path:
                # 图片使用更低的阈值（0.3），因为图片相似度分数可能较低
                # 如果传入的min_score更低，使用更低的阈值（更宽松）
                image_min_score = 0.3 if min_score is None or min_score > 0.3 else min_score
                if score >= image_min_score:
                    filtered.append(hit)
                    log.debug(f"图片结果通过过滤，分数: {score:.4f} >= {image_min_score}, 路径: {image_path[:50] if image_path else 'N/A'}...")
                else:
                    log.debug(f"过滤低相关性图片结果，分数: {score:.4f} < {image_min_score}, 路径: {image_path[:50] if image_path else 'N/A'}...")
            else:
                # 文本使用正常阈值
                if score >= min_score:
                    filtered.append(hit)
                else:
                    log.debug(f"过滤低相关性文本结果，分数: {score:.4f} < {min_score}")
        
        return filtered

    def _deduplicate_results(self, results: List) -> List:
        """去除重复或高度相似的结果
        
        Args:
            results: 检索结果列表
            
        Returns:
            去重后的结果列表
        """
        seen_keys = set()  # 用于存储去重键（文本或图片路径）
        deduplicated = []
        
        for hit in results:
            category = hit.get("category", "")
            if category and isinstance(category, str):
                category = category.strip()
            else:
                category = ""
            
            text = hit.get("text", "")
            if text and isinstance(text, str):
                text = text.strip()
            else:
                text = ""
            
            image_path = hit.get("image_path", "")
            if image_path and isinstance(image_path, str):
                image_path = image_path.strip()
            else:
                image_path = ""
            
            # 根据类别选择去重键
            if category == 'image' and image_path:
                # 图片：使用图片路径作为去重键
                dedup_key = f"image:{image_path}"
                log.debug(f"图片去重键: {dedup_key[:50]}...")
            elif text:
                # 文本：使用文本内容作为去重键
                # 使用文本的前100个字符作为去重键（避免完全相同的文本）
                text_key = text[:100] if len(text) > 100 else text
                dedup_key = f"text:{text_key}"
            elif image_path:
                # 虽然没有category标记，但有image_path，也作为图片处理
                dedup_key = f"image:{image_path}"
                log.debug(f"图片去重键（无category）: {dedup_key[:50]}...")
            else:
                # 既没有文本也没有图片路径，跳过
                log.warning(f"结果既没有文本也没有图片路径，跳过: {hit}")
                continue
            
            # 检查是否已存在
            if dedup_key not in seen_keys:
                seen_keys.add(dedup_key)
                deduplicated.append(hit)
                log.debug(f"添加结果: {dedup_key[:50]}...")
            else:
                log.debug(f"去除重复结果: {dedup_key[:50]}...")
        
        return deduplicated

    def dense_search(self, query_dense_embedding, limit=10, min_score: float = None):
        """密集向量检索（语义检索）
        
        Args:
            query_dense_embedding: 查询的密集向量
            limit: 检索数量限制
            min_score: 最小相似度分数
            
        Returns:
            检索结果列表
        """
        # 增加nprobe以提高检索精度（搜索更多聚类中心）
        search_params = {"metric_type": "IP", "params": {"nprobe": 16}}
        res = self.milvus_client.search(
            collection_name=self.collection_name,
            data=[query_dense_embedding],
            anns_field="dense",
            limit=limit,
            output_fields=["text", 'category', 'filename', 'image_path', 'title'],
            search_params=search_params,
        )
        results = res[0]
        
        # 根据相似度分数过滤
        if min_score is None:
            min_score = self.min_similarity_score
        results = self._filter_by_similarity(results, min_score)
        
        # 去重
        results = self._deduplicate_results(results)
        
        return results

    def sparse_search(self, query_sparse_embedding, limit=10):
        """稀疏向量检索（关键词检索）"""
        # 降低drop_ratio_search以保留更多重要词语
        search_params = {"metric_type": "BM25", "params": {'drop_ratio_search': 0.1}}
        return self.milvus_client.search(
            collection_name=self.collection_name,
            data=query_sparse_embedding,
            anns_field="sparse",
            limit=limit,
            output_fields=["text", 'category', 'filename', 'image_path', 'title'],
            search_params=search_params,
        )[0]

    def hybrid_search(
            self,
            query_dense_embedding,
            query_sparse_embedding,
            sparse_weight=None,
            dense_weight=None,
            limit=10,
            min_score: float = None,
    ):
        """混合检索（结合语义和关键词检索）
        
        Args:
            query_dense_embedding: 查询的密集向量
            query_sparse_embedding: 查询的稀疏向量（文本）
            sparse_weight: 稀疏向量权重
            dense_weight: 密集向量权重
            limit: 检索数量限制
            min_score: 最小相似度分数
            
        Returns:
            检索结果列表
        """
        if sparse_weight is None:
            sparse_weight = self.sparse_weight
        if dense_weight is None:
            dense_weight = self.dense_weight
        if min_score is None:
            min_score = self.min_similarity_score
        
        filter_expr = None
        # 增加nprobe以提高检索精度
        dense_search_params = {"metric_type": "IP", "params": {"nprobe": 16}}
        dense_req = AnnSearchRequest(
            [query_dense_embedding], "dense", dense_search_params, limit=limit, expr=filter_expr
        )
        # 降低drop_ratio_search以保留更多重要词语
        sparse_search_params = {"metric_type": "BM25", 'params': {'drop_ratio_search': 0.1}}
        sparse_req = AnnSearchRequest(
            [query_sparse_embedding], "sparse", sparse_search_params, limit=limit, expr=filter_expr
        )
        
        # 使用优化的权重：提高dense权重以获得更好的语义匹配
        rerank = WeightedRanker(sparse_weight, dense_weight)
        results = self.milvus_client.hybrid_search(
            collection_name=self.collection_name,
            reqs=[sparse_req, dense_req],
            ranker=rerank,  # 重排算法
            limit=limit,
            output_fields=["text", 'category', 'filename', 'image_path', 'title'],
        )[0]
        
        # 根据相似度分数过滤
        results = self._filter_by_similarity(results, min_score)
        
        # 去重
        results = self._deduplicate_results(results)
        
        return results

    def _preprocess_query(self, query: str) -> str:
        """预处理查询文本，提高检索准确性
        
        Args:
            query: 原始查询文本
            
        Returns:
            处理后的查询文本
        """
        if not query:
            return ""
        
        # 去除首尾空格
        query = query.strip()
        
        # 去除多余的空白字符
        import re
        query = re.sub(r'\s+', ' ', query)
        
        # 如果查询太短，直接返回
        if len(query) < 2:
            return query
        
        log.debug(f"查询预处理: '{query}'")
        return query

    def retrieve(self, query: str, min_score: float = None) -> List[Dict[str, Any]]:
        """检索知识库
        
        Args:
            query: 查询文本或图片路径
            min_score: 最小相似度分数
            
        Returns:
            检索到的文档列表
        """
        if os.path.isfile(query):
            # 构建图像输入数据
            input_data = [{'image': image_to_base64(query)[0]}]
            # 调用API获取图像嵌入向量
            ok, embedding, status, retry_after = call_dashscope_once(input_data)
            if ok:
                # 对于图片，使用更大的limit然后过滤，提高召回率
                results = self.dense_search(embedding, limit=self.top_k * 2, min_score=min_score)
            else:
                log.warning(f"图片嵌入向量获取失败: {status}")
                return []
        else:
            # 预处理查询文本
            processed_query = self._preprocess_query(query)
            if not processed_query:
                log.warning("查询文本为空")
                return []
            
            # 构建文本输入数据
            input_data = [{'text': processed_query}]
            # 调用API获取嵌入向量
            ok, embedding, status, retry_after = call_dashscope_once(input_data)

            if ok:
                log.info(f'执行混合检索，查询: {processed_query[:50]}...')
                # 使用更大的limit然后过滤，提高召回率
                results = self.hybrid_search(
                    embedding, 
                    processed_query, 
                    limit=self.top_k * 2,  # 先检索更多结果
                    min_score=min_score
                )
            else:
                log.warning(f"文本嵌入向量获取失败: {status}")
                return []

        # 返回文档内容，限制最终返回数量
        docs = []
        for hit in results[:self.top_k]:  # 只返回top_k个结果
            docs.append({
                "text": hit.get("text", ""), 
                "category": hit.get("category", ""), 
                "image_path": hit.get("image_path", ""), 
                "filename": hit.get("filename", ""),
                "title": hit.get("title", ""),
                "distance": getattr(hit, 'distance', hit.get('distance', 0.0))  # 保留相似度分数
            })
        
        log.info(f"检索完成，返回 {len(docs)} 条结果（原始检索到 {len(results)} 条）")
        return docs

    def hybrid_search2(
            self,
            query_dense_embedding,
            query_sparse_embedding,
            sparse_weight=1.0,
            dense_weight=1.0,
            limit=10,
    ):
        dense_search_params = {"metric_type": "IP", "params": {"nprobe": 10}}
        dense_req = AnnSearchRequest(
            [query_dense_embedding], "dense", dense_search_params, limit=limit
        )
        sparse_search_params = {"metric_type": "BM25", 'params': {'drop_ratio_search': 0.2}}
        sparse_req = AnnSearchRequest(
            [query_sparse_embedding], "sparse", sparse_search_params, limit=limit
        )

        # search1 = [sparse_req, dense_req]
        # search2 = AnnSearchRequest(
        #     [query_dense_embedding], "dense", dense_search_params, limit=limit
        # )
        # 重排算法
        rerank = WeightedRanker(sparse_weight, dense_weight)
        return self.client.hybrid_search(
            collection_name=self.collection_name,
            reqs=[sparse_req, dense_req],
            ranker=rerank,  # 重排算法
            limit=limit,
            output_fields=["text", 'category', 'filename', 'image_path', 'title']
        )[0]



if __name__ == '__main__':
    m_re = MilvusRetriever(collection_name=COLLECTION_NAME, milvus_client=client)
    docs = m_re.retrieve("Stratosphere系统的分层架构")  # 输入的是文本 Any-To-Any
    # docs = m_re.retrieve(r"/Users/hebo/PycharmProjects/pythonProject_Multimodal_RAG/output/mdfiles/9a1f3fa806b9ef33776de6cdb9e5211f.png")
    for d in docs:
        print(d)