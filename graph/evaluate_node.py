from langchain_core.messages import AIMessage
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from evaluate.evaluate_self import RAGEvaluator
from graph.my_state import MultiModalRAGState
from my_llm import llm, embedding
from utils.log_utils import log

evaluator_llm = LangchainLLMWrapper(llm)
evaluator_embeddings = LangchainEmbeddingsWrapper(embedding)

# 创建RAG评估器
rag_evaluator = RAGEvaluator(evaluator_llm, evaluator_embeddings)

async def evaluate_answer(state: MultiModalRAGState):
    """评估大模型的响应和用户输入之间的相关性"""
    try:
        context_retrieved = state.get('context_retrieved', [])
        input_text = state.get('input_text', '')
        
        # 检查必要的数据是否存在
        if not input_text:
            log.warning("评估失败：用户输入文本为空")
            return {"evaluate_score": 0.5}  # 返回默认分数，避免工作流中断
        
        # 获取最后一条AI消息
        last_message = state["messages"][-1] if state.get("messages") else None
        if not isinstance(last_message, AIMessage):
            log.warning("评估失败：最后一条消息不是AIMessage")
            return {"evaluate_score": 0.5}  # 返回默认分数
        
        answer = last_message.content if last_message.content else ""
        if not answer:
            log.warning("评估失败：AI回答内容为空")
            return {"evaluate_score": 0.5}  # 返回默认分数
        
        # 检查上下文是否为空
        if not context_retrieved or len(context_retrieved) == 0:
            log.warning("评估失败：检索到的上下文为空")
            return {"evaluate_score": 0.5}  # 返回默认分数
        
        # 确保context_retrieved是列表格式
        if not isinstance(context_retrieved, list):
            log.warning(f"评估失败：context_retrieved类型错误，期望list，实际{type(context_retrieved)}")
            return {"evaluate_score": 0.5}
        
        # 过滤掉无效的上下文（没有text字段的）
        valid_contexts = []
        for ctx in context_retrieved:
            if isinstance(ctx, dict) and ctx.get('text'):
                valid_contexts.append(ctx)
        
        if not valid_contexts:
            log.warning("评估失败：没有有效的上下文内容")
            return {"evaluate_score": 0.5}
        
        log.info(f"开始评估：问题='{input_text[:50]}...', 上下文数量={len(valid_contexts)}, 答案长度={len(answer)}")
        
        # 执行评估
        score = await rag_evaluator.evaluate_answer(input_text, valid_contexts, answer)
        
        # 确保分数是有效的浮点数
        if score is None:
            log.warning("评估返回None，使用默认分数0.5")
            score = 0.5
        else:
            try:
                score = float(score)
                # 确保分数在合理范围内 [0, 1]
                if score < 0:
                    score = 0.0
                elif score > 1:
                    score = 1.0
            except (ValueError, TypeError):
                log.warning(f"评估分数格式错误：{score}，使用默认分数0.5")
                score = 0.5
        
        log.info(f"RAG评估完成，分数: {score:.4f}")
        return {"evaluate_score": score}
    
    except Exception as e:
        log.error(f"评估过程中发生错误: {e}", exc_info=True)
        # 返回默认分数，避免工作流中断
        return {"evaluate_score": 0.5}