# Multimodal RAG Project

多模态RAG项目，支持文本和图片的检索与生成。

## 环境配置

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

**重要：** 请创建 `.env` 文件并配置您的API密钥：

```bash
# 复制环境变量示例文件
cp .env.example .env

# 编辑 .env 文件，填入您的API密钥
```

### 3. 必需的环境变量

在 `.env` 文件中配置以下环境变量：

```env
# 阿里云DashScope API密钥（必需）
DASHSCOPE_API_KEY=your_dashscope_api_key_here
# 或者使用
ALIBABA_API_KEY=your_alibaba_api_key_here
ALIBABA_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1

# 智谱AI API密钥（可选）
ZHIPU_API_KEY=your_zhipu_api_key_here

# 其他API密钥（根据需要使用）
OPENAI_API_KEY=your_openai_api_key_here
DEEPSEEK_API_KEY=your_deepseek_api_key_here
```

### 4. 启动Milvus数据库

确保Milvus向量数据库已启动并运行。

### 5. 启动应用

```bash
python graph/workflow_gradio.py
```

访问 `http://127.0.0.1:7860` 使用Gradio界面。

## 安全说明

⚠️ **重要：** 
- 请勿将 `.env` 文件提交到Git仓库
- 所有API密钥应通过环境变量配置
- 如果密钥已泄露，请立即更换

## 项目结构

- `graph/` - LangGraph工作流定义
- `milvus_db/` - Milvus向量数据库操作
- `evaluate/` - RAGAS评估系统
- `utils/` - 工具函数
- `output/` - 输出文件（已排除在Git中）

## 功能特性

- 多模态检索（文本+图片）
- 混合搜索（密集向量+稀疏BM25）
- RAGAS自动评估
- Gradio Web界面
- 会话管理
