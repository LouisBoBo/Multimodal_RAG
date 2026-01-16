from pymilvus import MilvusClient

# 1. 连接Milvus（替换为你的实际地址）
# client = MilvusClient(uri="http://milvus-standalone:19530")
client = MilvusClient(
    uri="tcp://175.178.238.31:19530",  # gRPC 协议用 tcp:// 开头，或直接写 "175.178.238.31:19530"
    # 无需 user/password，因为你的 Milvus 未开启认证
    db_name="default"  # 可选，默认就是 default 数据库，可省略
)

# 2. 查看集合数据量（确认是否有数据）
collection_name = "t_doc_collection"
stats = client.get_collection_stats(collection_name=collection_name)
print(f"集合数据统计：{stats}")  # 重点看row_count字段，大于0说明有数据

# 3. 无条件查询（排除sparse字段）
results = client.query(
    collection_name=collection_name,
    filter="",  # 无过滤条件，查所有数据
    output_fields=["id", "text", "category", "filename", "dense"],  # 排除sparse
    limit=10  # 限制返回条数，避免数据过多
)
print(f"查询结果（排除sparse）：{results}")